// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Zen 2/3 & x86_64 AVX2 + FMA + F16C EXL3 Cold-Expert Kernels.
// Compiled ONLY on x86_64 with per-file `-mavx2 -mfma -mf16c` ISA flags and
// dispatched at runtime via __builtin_cpu_supports() from exl3_cpu_pool.cpp
// when AVX-512F/VNNI/VBMI2/BF16 is unavailable (e.g., AMD EPYC Rome/Milan).
// STRICT HYGIENE: Pure C++20 + <immintrin.h>. Zero CUDA / Torch / Python / getenv.

#include "runtime/exl3_cpu_internal.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace onecat::exl3_cpu {
namespace {

static inline uint32_t funnelshift_r_u32(uint32_t lo, uint32_t hi, uint32_t s) noexcept {
  const uint64_t comb = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
  return static_cast<uint32_t>(comb >> (s & 31u));
}

template <int WORDS>
static inline int dq_wrap_idx(int i) noexcept {
  return i >= WORDS ? i - WORDS : i;
}

template <int K2>
struct CpuTileMetaAvx2 {
  static constexpr int BITS = K2 >> 1;
  static constexpr bool HALF_K = (K2 & 1) != 0;
  static constexpr int WORDS = 4 * K2;

  alignas(32) int32_t i0[32];
  alignas(32) int32_t i1[32];
  alignas(32) int32_t i2[32];
  alignas(32) int32_t i3[32];
  alignas(32) int32_t s0[32];
  alignas(32) int32_t s1[32];

  CpuTileMetaAvx2() noexcept {
    for (int lane_id = 0; lane_id < 32; ++lane_id) {
      i0[lane_id] = 0;
      i1[lane_id] = 0;
      i2[lane_id] = 0;
      i3[lane_id] = 0;
      s0[lane_id] = 0;
      s1[lane_id] = 0;
      const int t_offset = lane_id << 3;
      if constexpr (HALF_K) {
        constexpr int bits2 = 2 * BITS + 1;
        constexpr int words = 4 * bits2;
        constexpr int gspan = 18 + 3 * BITS;
        const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
        const int e3 = e7 - 2 * bits2;
        const int hi7 = dq_wrap_idx<words>((e7 - 1) >> 5);
        s0[lane_id] = (-e7) & 31;
        if constexpr (BITS <= 2) {
          i0[lane_id] = hi7 ? (hi7 - 1) : (words - 1);
          i1[lane_id] = hi7;
        } else {
          i0[lane_id] = dq_wrap_idx<words>((e7 - gspan) >> 5);
          i1[lane_id] = hi7;
          i2[lane_id] = dq_wrap_idx<words>((e3 - gspan) >> 5);
          i3[lane_id] = dq_wrap_idx<words>((e3 - 1) >> 5);
          s1[lane_id] = (-e3) & 31;
        }
      } else if constexpr (BITS == 1) {
        const int idx1 = t_offset >> 5;
        i1[lane_id] = idx1;
        i0[lane_id] = (idx1 + 7) & 7;
        s0[lane_id] = (~t_offset) & 24;
      } else if constexpr (BITS == 2) {
        const int idx1 = t_offset >> 4;
        i1[lane_id] = idx1;
        i0[lane_id] = (idx1 + 15) & 15;
        s0[lane_id] = ((~t_offset) & 8) << 1;
      } else if constexpr (BITS == 3) {
        const int b1 = (t_offset + 257) * 3;
        const int b0 = b1 - 16;
        const int b2 = b1 + 21;
        i0[lane_id] = dq_wrap_idx<24>(b0 >> 5);
        i1[lane_id] = dq_wrap_idx<24>((b2 - 1) >> 5);
        s0[lane_id] = (-b2) & 31;
      } else if constexpr (BITS == 4) {
        i1[lane_id] = lane_id;
        i0[lane_id] = (lane_id + 31) & 31;
      } else if constexpr (BITS == 5) {
        const int idx2 = ((40 * lane_id + 1319) >> 5) - 40;
        const int idx1 = idx2 - 1;
        i2[lane_id] = idx2;
        i1[lane_id] = idx1;
        i0[lane_id] = idx1 ? (idx1 - 1) : 39;
        s0[lane_id] = (24 - (lane_id << 3)) & 31;
      } else if constexpr (BITS == 6) {
        const int idx2 = ((48 * lane_id + 1583) >> 5) - 48;
        const int idx1 = idx2 - 1;
        i2[lane_id] = idx2;
        i1[lane_id] = idx1;
        i0[lane_id] = idx1 ? (idx1 - 1) : 47;
        s0[lane_id] = (lane_id & 1) ? 0 : 16;
      }
    }
  }
};

template <int K2>
static inline const CpuTileMetaAvx2<K2>& get_meta_avx2() noexcept {
  static const CpuTileMetaAvx2<K2> tbl;
  return tbl;
}

static inline void fwht32_avx2_inplace(float* __restrict__ p) noexcept {
  __m256 v0 = _mm256_loadu_ps(p + 0);
  __m256 v1 = _mm256_loadu_ps(p + 8);
  __m256 v2 = _mm256_loadu_ps(p + 16);
  __m256 v3 = _mm256_loadu_ps(p + 24);

  auto stage_in_reg = [](__m256& v) {
    __m256 p1 = _mm256_permute_ps(v, 0xB1);
    v = _mm256_blend_ps(_mm256_add_ps(v, p1), _mm256_sub_ps(p1, v), 0xAA);
    __m256 p2 = _mm256_permute_ps(v, 0x4E);
    v = _mm256_blend_ps(_mm256_add_ps(v, p2), _mm256_sub_ps(p2, v), 0xCC);
    __m256 p4 = _mm256_permute2f128_ps(v, v, 0x01);
    v = _mm256_blend_ps(_mm256_add_ps(v, p4), _mm256_sub_ps(p4, v), 0xF0);
  };

  stage_in_reg(v0);
  stage_in_reg(v1);
  stage_in_reg(v2);
  stage_in_reg(v3);

  __m256 a0 = _mm256_add_ps(v0, v1), a1 = _mm256_sub_ps(v0, v1);
  __m256 a2 = _mm256_add_ps(v2, v3), a3 = _mm256_sub_ps(v2, v3);

  _mm256_storeu_ps(p + 0, _mm256_add_ps(a0, a2));
  _mm256_storeu_ps(p + 8, _mm256_add_ps(a1, a3));
  _mm256_storeu_ps(p + 16, _mm256_sub_ps(a0, a2));
  _mm256_storeu_ps(p + 24, _mm256_sub_ps(a1, a3));
}

static inline void fwht128_avx2_inplace(float* __restrict__ p) noexcept {
  fwht32_avx2_inplace(p + 0);
  fwht32_avx2_inplace(p + 32);
  fwht32_avx2_inplace(p + 64);
  fwht32_avx2_inplace(p + 96);

  const __m256 scale = _mm256_set1_ps(kExl3InvSqrt128);
  for (int i = 0; i < 32; i += 8) {
    __m256 b0 = _mm256_loadu_ps(p + 0 + i);
    __m256 b1 = _mm256_loadu_ps(p + 32 + i);
    __m256 b2 = _mm256_loadu_ps(p + 64 + i);
    __m256 b3 = _mm256_loadu_ps(p + 96 + i);

    __m256 c0 = _mm256_add_ps(b0, b1);
    __m256 c1 = _mm256_sub_ps(b0, b1);
    __m256 c2 = _mm256_add_ps(b2, b3);
    __m256 c3 = _mm256_sub_ps(b2, b3);

    _mm256_storeu_ps(p + 0 + i, _mm256_mul_ps(_mm256_add_ps(c0, c2), scale));
    _mm256_storeu_ps(p + 32 + i, _mm256_mul_ps(_mm256_add_ps(c1, c3), scale));
    _mm256_storeu_ps(p + 64 + i, _mm256_mul_ps(_mm256_sub_ps(c0, c2), scale));
    _mm256_storeu_ps(p + 96 + i, _mm256_mul_ps(_mm256_sub_ps(c1, c3), scale));
  }
}

static inline __m256 decode_mul1_8_bytesum_ps(__m256i w8) noexcept {
  const __m256i k_mul = _mm256_set1_epi32(static_cast<int>(0x83DCD12Du));
  const __m256i k_mask = _mm256_set1_epi32(0x00FF00FF);
  const __m256i k_one16 = _mm256_set1_epi16(1);
  const __m256i x = _mm256_mullo_epi32(w8, k_mul);
  const __m256i b02 = _mm256_and_si256(x, k_mask);
  const __m256i b13 = _mm256_and_si256(_mm256_srli_epi32(x, 8), k_mask);
  const __m256i sum = _mm256_madd_epi16(_mm256_add_epi16(b02, b13), k_one16);
  return _mm256_cvtepi32_ps(sum);
}

static inline __m256i funnelshift_r_vec_avx2(__m256i lo, __m256i hi, __m256i sh) noexcept {
  // In AVX2 VPSLLVD, shift count >= 32 (when sh == 0 => 32 - sh == 32) produces 0.
  const __m256i k32 = _mm256_set1_epi32(32);
  const __m256i r = _mm256_srlv_epi32(lo, sh);
  const __m256i l = _mm256_sllv_epi32(hi, _mm256_sub_epi32(k32, sh));
  return _mm256_or_si256(r, l);
}

template <int SHIFT>
static inline __m256i funnelshift_r_imm_avx2(__m256i lo, __m256i hi) noexcept {
  return _mm256_or_si256(_mm256_srli_epi32(lo, SHIFT), _mm256_slli_epi32(hi, 32 - SHIFT));
}

template <int WORDS>
static inline __m256i lookup_words_avx2(
    __m256i idx, __m256i r0, __m256i r1, __m256i r2, __m256i r3) noexcept {
  if constexpr (WORDS <= 8) {
    (void)r1;
    (void)r2;
    (void)r3;
    return _mm256_permutevar8x32_epi32(r0, idx);
  } else if constexpr (WORDS <= 16) {
    (void)r2;
    (void)r3;
    const __m256i p0 = _mm256_permutevar8x32_epi32(r0, idx);
    const __m256i p1 = _mm256_permutevar8x32_epi32(r1, idx);
    const __m256i m1 = _mm256_cmpgt_epi32(idx, _mm256_set1_epi32(7));
    return _mm256_blendv_epi8(p0, p1, m1);
  } else if constexpr (WORDS <= 24) {
    (void)r3;
    const __m256i p0 = _mm256_permutevar8x32_epi32(r0, idx);
    const __m256i p1 = _mm256_permutevar8x32_epi32(r1, idx);
    const __m256i p2 = _mm256_permutevar8x32_epi32(r2, idx);
    const __m256i m1 = _mm256_cmpgt_epi32(idx, _mm256_set1_epi32(7));
    const __m256i m2 = _mm256_cmpgt_epi32(idx, _mm256_set1_epi32(15));
    return _mm256_blendv_epi8(_mm256_blendv_epi8(p0, p1, m1), p2, m2);
  } else {
    const __m256i p0 = _mm256_permutevar8x32_epi32(r0, idx);
    const __m256i p1 = _mm256_permutevar8x32_epi32(r1, idx);
    const __m256i p2 = _mm256_permutevar8x32_epi32(r2, idx);
    const __m256i p3 = _mm256_permutevar8x32_epi32(r3, idx);
    const __m256i p01 = _mm256_blendv_epi8(p0, p1, _mm256_cmpgt_epi32(idx, _mm256_set1_epi32(7)));
    const __m256i p23 = _mm256_blendv_epi8(p2, p3, _mm256_cmpgt_epi32(idx, _mm256_set1_epi32(23)));
    return _mm256_blendv_epi8(p01, p23, _mm256_cmpgt_epi32(idx, _mm256_set1_epi32(15)));
  }
}

template <int K2>
static inline void load_tile_regs_avx2(
    const uint32_t* __restrict__ p,
    __m256i& r0, __m256i& r1, __m256i& r2, __m256i& r3) noexcept {
  constexpr int WORDS = 4 * K2;
  if constexpr (WORDS == 8) {
    r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
    r1 = _mm256_setzero_si256();
    r2 = _mm256_setzero_si256();
    r3 = _mm256_setzero_si256();
  } else if constexpr (WORDS == 12) {
    r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
    r1 = _mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8)));
    r2 = _mm256_setzero_si256();
    r3 = _mm256_setzero_si256();
  } else if constexpr (WORDS == 16) {
    r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
    r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
    r2 = _mm256_setzero_si256();
    r3 = _mm256_setzero_si256();
  } else if constexpr (WORDS == 20) {
    r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
    r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
    r2 = _mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)));
    r3 = _mm256_setzero_si256();
  } else if constexpr (WORDS == 24) {
    r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
    r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
    r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
    r3 = _mm256_setzero_si256();
  } else if constexpr (WORDS == 28) {
    r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
    r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
    r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
    r3 = _mm256_zextsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 24)));
  } else if constexpr (WORDS == 32) {
    r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 0));
    r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 8));
    r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
    r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 24));
  } else {
    r0 = _mm256_setzero_si256();
    r1 = _mm256_setzero_si256();
    r2 = _mm256_setzero_si256();
    r3 = _mm256_setzero_si256();
  }
}

template <int K2, int Q>
static inline void decode_quarter_tile_8x8(
    const uint32_t* __restrict__ ptr,
    const __m256i r0, const __m256i r1, const __m256i r2, const __m256i r3,
    const CpuTileMetaAvx2<K2>& tbl,
    __m256i& w0, __m256i& w1, __m256i& w2, __m256i& w3,
    __m256i& w4, __m256i& w5, __m256i& w6, __m256i& w7) noexcept {
  constexpr int off8 = Q * 8;
  constexpr int BITS = K2 >> 1;
  constexpr bool HALF_K = (K2 & 1) != 0;
  constexpr int WORDS = 4 * K2;
  const __m256i k_ffff = _mm256_set1_epi32(0xFFFF);

  if constexpr (!HALF_K && BITS == 1) {
    const __m256i va = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i0 + off8)), r0, r1, r2, r3);
    const __m256i vb = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i1 + off8)), r0, r1, r2, r3);
    const __m256i b = funnelshift_r_vec_avx2(vb, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.s0 + off8)));
    w7 = _mm256_and_si256(b, k_ffff);
    w6 = _mm256_and_si256(_mm256_srli_epi32(b, 1), k_ffff);
    w5 = _mm256_and_si256(_mm256_srli_epi32(b, 2), k_ffff);
    w4 = _mm256_and_si256(_mm256_srli_epi32(b, 3), k_ffff);
    w3 = _mm256_and_si256(_mm256_srli_epi32(b, 4), k_ffff);
    w2 = _mm256_and_si256(_mm256_srli_epi32(b, 5), k_ffff);
    w1 = _mm256_and_si256(_mm256_srli_epi32(b, 6), k_ffff);
    w0 = _mm256_and_si256(_mm256_srli_epi32(b, 7), k_ffff);
  } else if constexpr (HALF_K && BITS == 1) {
    const __m256i va = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i0 + off8)), r0, r1, r2, r3);
    const __m256i vb = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i1 + off8)), r0, r1, r2, r3);
    const __m256i vs = _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.s0 + off8));
    const __m256i t7 = funnelshift_r_vec_avx2(vb, va, vs);
    const __m256i hi = _mm256_srlv_epi32(va, vs);
    const __m256i t3 = funnelshift_r_imm_avx2<6>(t7, hi);
    w7 = _mm256_and_si256(t7, k_ffff);
    w6 = _mm256_and_si256(_mm256_srli_epi32(t7, 2), k_ffff);
    w5 = _mm256_and_si256(_mm256_srli_epi32(t7, 3), k_ffff);
    w4 = _mm256_and_si256(_mm256_srli_epi32(t7, 5), k_ffff);
    w3 = _mm256_and_si256(t3, k_ffff);
    w2 = _mm256_and_si256(_mm256_srli_epi32(t3, 2), k_ffff);
    w1 = _mm256_and_si256(_mm256_srli_epi32(t3, 3), k_ffff);
    w0 = _mm256_and_si256(_mm256_srli_epi32(t3, 5), k_ffff);
  } else if constexpr (!HALF_K && BITS == 2) {
    const __m256i va = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i0 + off8)), r0, r1, r2, r3);
    const __m256i vb = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i1 + off8)), r0, r1, r2, r3);
    const __m256i b = funnelshift_r_vec_avx2(vb, va, _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.s0 + off8)));
    w7 = _mm256_and_si256(b, k_ffff);
    w6 = _mm256_and_si256(_mm256_srli_epi32(b, 2), k_ffff);
    w5 = _mm256_and_si256(_mm256_srli_epi32(b, 4), k_ffff);
    w4 = _mm256_and_si256(_mm256_srli_epi32(b, 6), k_ffff);
    w3 = _mm256_and_si256(_mm256_srli_epi32(b, 8), k_ffff);
    w2 = _mm256_and_si256(_mm256_srli_epi32(b, 10), k_ffff);
    w1 = _mm256_and_si256(_mm256_srli_epi32(b, 12), k_ffff);
    w0 = _mm256_and_si256(_mm256_srli_epi32(b, 14), k_ffff);
  } else if constexpr (HALF_K && BITS == 2) {
    // Specialized per-quarter unpack for K2=5 (2.5 bpw, WORDS=20):
    // eliminates vpcmpgtd + vpblendvb + redundant vpermd across all 4 quarters.
    const __m256i vi0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i0 + off8));
    const __m256i vi1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i1 + off8));
    __m256i va, vb;
    if constexpr (Q == 0) {
      va = _mm256_blend_epi32(
          _mm256_permutevar8x32_epi32(r0, vi0), _mm256_permutevar8x32_epi32(r2, vi0), 0x01);
      vb = _mm256_permutevar8x32_epi32(r0, vi1);
    } else if constexpr (Q == 1) {
      va = _mm256_blend_epi32(
          _mm256_permutevar8x32_epi32(r0, vi0), _mm256_permutevar8x32_epi32(r1, vi0), 0xC0);
      vb = _mm256_blend_epi32(
          _mm256_permutevar8x32_epi32(r0, vi1), _mm256_permutevar8x32_epi32(r1, vi1), 0xF0);
    } else if constexpr (Q == 2) {
      va = _mm256_permutevar8x32_epi32(r1, vi0);
      vb = _mm256_permutevar8x32_epi32(r1, vi1);
    } else {
      va = _mm256_blend_epi32(
          _mm256_permutevar8x32_epi32(r1, vi0), _mm256_permutevar8x32_epi32(r2, vi0), 0xF8);
      vb = _mm256_blend_epi32(
          _mm256_permutevar8x32_epi32(r1, vi1), _mm256_permutevar8x32_epi32(r2, vi1), 0xFE);
    }
    const __m256i vs = _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.s0 + off8));
    const __m256i t7 = funnelshift_r_vec_avx2(vb, va, vs);
    const __m256i hi = _mm256_srlv_epi32(va, vs);
    const __m256i t3 = funnelshift_r_imm_avx2<10>(t7, hi);
    w7 = _mm256_and_si256(t7, k_ffff);
    w6 = _mm256_and_si256(_mm256_srli_epi32(t7, 3), k_ffff);
    w5 = _mm256_and_si256(_mm256_srli_epi32(t7, 5), k_ffff);
    w4 = _mm256_and_si256(_mm256_srli_epi32(t7, 8), k_ffff);
    w3 = _mm256_and_si256(t3, k_ffff);
    w2 = _mm256_and_si256(_mm256_srli_epi32(t3, 3), k_ffff);
    w1 = _mm256_and_si256(_mm256_srli_epi32(t3, 5), k_ffff);
    w0 = _mm256_and_si256(_mm256_srli_epi32(t3, 8), k_ffff);
  } else if constexpr (!HALF_K && BITS == 3) {
    // Specialized per-quarter unpack for K2=6 (3.0 bpw, WORDS=24).
    const __m256i vi0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i0 + off8));
    const __m256i vi1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i1 + off8));
    __m256i va, vb;
    if constexpr (Q == 0) {
      va = _mm256_blend_epi32(
          _mm256_permutevar8x32_epi32(r0, vi0), _mm256_permutevar8x32_epi32(r2, vi0), 0x01);
      vb = _mm256_permutevar8x32_epi32(r0, vi1);
    } else if constexpr (Q == 1) {
      va = _mm256_blend_epi32(
          _mm256_permutevar8x32_epi32(r0, vi0), _mm256_permutevar8x32_epi32(r1, vi0), 0xF0);
      vb = _mm256_blend_epi32(
          _mm256_permutevar8x32_epi32(r0, vi1), _mm256_permutevar8x32_epi32(r1, vi1), 0xFC);
    } else if constexpr (Q == 2) {
      va = _mm256_blend_epi32(
          _mm256_permutevar8x32_epi32(r1, vi0), _mm256_permutevar8x32_epi32(r2, vi0), 0xC0);
      vb = _mm256_blend_epi32(
          _mm256_permutevar8x32_epi32(r1, vi1), _mm256_permutevar8x32_epi32(r2, vi1), 0xE0);
    } else {
      va = _mm256_permutevar8x32_epi32(r2, vi0);
      vb = _mm256_permutevar8x32_epi32(r2, vi1);
    }
    const __m256i vs = _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.s0 + off8));
    const __m256i t7 = funnelshift_r_vec_avx2(vb, va, vs);
    const __m256i hi = _mm256_srlv_epi32(va, vs);
    const __m256i t3 = funnelshift_r_imm_avx2<12>(t7, hi);
    w7 = _mm256_and_si256(t7, k_ffff);
    w6 = _mm256_and_si256(_mm256_srli_epi32(t7, 3), k_ffff);
    w5 = _mm256_and_si256(_mm256_srli_epi32(t7, 6), k_ffff);
    w4 = _mm256_and_si256(_mm256_srli_epi32(t7, 9), k_ffff);
    w3 = _mm256_and_si256(t3, k_ffff);
    w2 = _mm256_and_si256(_mm256_srli_epi32(t3, 3), k_ffff);
    w1 = _mm256_and_si256(_mm256_srli_epi32(t3, 6), k_ffff);
    w0 = _mm256_and_si256(_mm256_srli_epi32(t3, 9), k_ffff);
  } else if constexpr (HALF_K && BITS == 3) {
    const __m256i a7 = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i0 + off8)), r0, r1, r2, r3);
    const __m256i b7 = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i1 + off8)), r0, r1, r2, r3);
    const __m256i t7 = funnelshift_r_vec_avx2(b7, a7, _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.s0 + off8)));
    const __m256i a3 = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i2 + off8)), r0, r1, r2, r3);
    const __m256i b3 = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i3 + off8)), r0, r1, r2, r3);
    const __m256i t3 = funnelshift_r_vec_avx2(b3, a3, _mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.s1 + off8)));
    w7 = _mm256_and_si256(t7, k_ffff);
    w6 = _mm256_and_si256(_mm256_srli_epi32(t7, 4), k_ffff);
    w5 = _mm256_and_si256(_mm256_srli_epi32(t7, 7), k_ffff);
    w4 = _mm256_and_si256(_mm256_srli_epi32(t7, 11), k_ffff);
    w3 = _mm256_and_si256(t3, k_ffff);
    w2 = _mm256_and_si256(_mm256_srli_epi32(t3, 4), k_ffff);
    w1 = _mm256_and_si256(_mm256_srli_epi32(t3, 7), k_ffff);
    w0 = _mm256_and_si256(_mm256_srli_epi32(t3, 11), k_ffff);
  } else if constexpr (!HALF_K && BITS == 4) {
    const __m256i va = lookup_words_avx2<WORDS>(_mm256_load_si256(reinterpret_cast<const __m256i*>(tbl.i0 + off8)), r0, r1, r2, r3);
    const __m256i vb = (off8 == 0) ? r0 : (off8 == 8 ? r1 : (off8 == 16 ? r2 : r3));
    const __m256i s = funnelshift_r_imm_avx2<20>(vb, va);
    w7 = _mm256_and_si256(vb, k_ffff);
    w6 = _mm256_and_si256(_mm256_srli_epi32(vb, 4), k_ffff);
    w5 = _mm256_and_si256(_mm256_srli_epi32(vb, 8), k_ffff);
    w4 = _mm256_and_si256(_mm256_srli_epi32(vb, 12), k_ffff);
    w3 = _mm256_srli_epi32(vb, 16);
    w2 = _mm256_and_si256(s, k_ffff);
    w1 = _mm256_and_si256(_mm256_srli_epi32(s, 4), k_ffff);
    w0 = _mm256_and_si256(_mm256_srli_epi32(s, 8), k_ffff);
  } else if constexpr (!HALF_K && BITS == 5) {
    alignas(32) uint32_t m0[8];
    alignas(32) uint32_t lo[8];
    for (int j = 0; j < 8; ++j) {
      const int L = off8 + j;
      const uint32_t u0 = ptr[tbl.i0[L]];
      const uint32_t u1 = ptr[tbl.i1[L]];
      const uint32_t u2 = ptr[tbl.i2[L]];
      const uint32_t sh = static_cast<uint32_t>(tbl.s0[L]);
      lo[j] = funnelshift_r_u32(u2, u1, sh);
      const uint32_t mid = funnelshift_r_u32(u1, u0, sh);
      m0[j] = funnelshift_r_u32(lo[j], mid, 20);
    }
    const __m256i vlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(lo));
    const __m256i vm0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(m0));
    w7 = _mm256_and_si256(vlo, k_ffff);
    w6 = _mm256_and_si256(_mm256_srli_epi32(vlo, 5), k_ffff);
    w5 = _mm256_and_si256(_mm256_srli_epi32(vlo, 10), k_ffff);
    w4 = _mm256_and_si256(_mm256_srli_epi32(vlo, 15), k_ffff);
    w3 = _mm256_and_si256(vm0, k_ffff);
    w2 = _mm256_and_si256(_mm256_srli_epi32(vm0, 5), k_ffff);
    w1 = _mm256_and_si256(_mm256_srli_epi32(vm0, 10), k_ffff);
    w0 = _mm256_and_si256(_mm256_srli_epi32(vm0, 15), k_ffff);
  } else if constexpr (!HALF_K && BITS == 6) {
    alignas(32) uint32_t mid[8];
    alignas(32) uint32_t m0[8];
    alignas(32) uint32_t lo[8];
    for (int j = 0; j < 8; ++j) {
      const int L = off8 + j;
      const uint32_t u0 = ptr[tbl.i0[L]];
      const uint32_t u1 = ptr[tbl.i1[L]];
      const uint32_t u2 = ptr[tbl.i2[L]];
      const uint32_t sh = static_cast<uint32_t>(tbl.s0[L]);
      lo[j] = funnelshift_r_u32(u2, u1, sh);
      mid[j] = funnelshift_r_u32(u1, u0, sh);
      m0[j] = funnelshift_r_u32(lo[j], mid[j], 18);
    }
    const __m256i vlo = _mm256_load_si256(reinterpret_cast<const __m256i*>(lo));
    const __m256i vm0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(m0));
    const __m256i vmid = _mm256_load_si256(reinterpret_cast<const __m256i*>(mid));
    w7 = _mm256_and_si256(vlo, k_ffff);
    w6 = _mm256_and_si256(_mm256_srli_epi32(vlo, 6), k_ffff);
    w5 = _mm256_and_si256(_mm256_srli_epi32(vlo, 12), k_ffff);
    w4 = _mm256_and_si256(vm0, k_ffff);
    w3 = _mm256_and_si256(_mm256_srli_epi32(vm0, 6), k_ffff);
    w2 = _mm256_and_si256(_mm256_srli_epi32(vm0, 12), k_ffff);
    w1 = _mm256_and_si256(_mm256_srli_epi32(vmid, 4), k_ffff);
    w0 = _mm256_and_si256(_mm256_srli_epi32(vmid, 10), k_ffff);
  }
}

static inline void reduce4_halves_store_avx2(
    __m256 v, float scale, float bias, float* __restrict__ dst) noexcept {
  __m256 t1 = _mm256_add_ps(v, _mm256_permute_ps(v, 0xB1));
  __m256 t2 = _mm256_add_ps(t1, _mm256_permute_ps(t1, 0x4E));
  dst[0] = _mm_cvtss_f32(_mm256_castps256_ps128(t2)) * scale + bias;
  dst[1] = _mm_cvtss_f32(_mm256_extractf128_ps(t2, 1)) * scale + bias;
}

static inline float hsum256_ps(__m256 v) noexcept {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

template <int K2>
static inline void gemv_ntile_multi_m_avx2(
    const uint32_t* __restrict__ trellis_base, int kb, int nb, int bn,
    const float* __restrict__ x_pack, const float* __restrict__ x_sum, int m,
    float* __restrict__ y_out, int y_stride, int y_col_off) {
  constexpr int WORDS = 4 * K2;
  const int64_t row_stride = static_cast<int64_t>(nb) * WORDS;
  const uint32_t* tile_ptr = trellis_base + static_cast<int64_t>(bn) * WORDS;
  const auto& tbl = get_meta_avx2<K2>();

  if (m == 1) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m256 acc4 = _mm256_setzero_ps();
    __m256 acc5 = _mm256_setzero_ps();
    __m256 acc6 = _mm256_setzero_ps();
    __m256 acc7 = _mm256_setzero_ps();

    for (int bk = 0; bk < kb; ++bk) {
      if (bk + 4 < kb) {
        _mm_prefetch(reinterpret_cast<const char*>(tile_ptr + 4 * row_stride), _MM_HINT_T0);
        if constexpr (WORDS * 4 > 64) {
          _mm_prefetch(reinterpret_cast<const char*>(tile_ptr + 4 * row_stride) + 64, _MM_HINT_T0);
        }
      }
      const float* xp = x_pack + bk * 16;
      const __m256 xv0 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp + 0));
      const __m256 xv1 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp + 4));
      const __m256 xv2 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp + 8));
      const __m256 xv3 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp + 12));

      __m256i r0, r1, r2, r3;
      load_tile_regs_avx2<K2>(tile_ptr, r0, r1, r2, r3);

      __m256i w0, w1, w2, w3, w4, w5, w6, w7;

      decode_quarter_tile_8x8<K2, 0>(tile_ptr, r0, r1, r2, r3, tbl, w0, w1, w2, w3, w4, w5, w6, w7);
      acc0 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w0), xv0, acc0);
      acc0 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w1), xv1, acc0);
      acc0 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w2), xv2, acc0);
      acc0 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w3), xv3, acc0);
      acc4 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w4), xv0, acc4);
      acc4 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w5), xv1, acc4);
      acc4 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w6), xv2, acc4);
      acc4 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w7), xv3, acc4);

      decode_quarter_tile_8x8<K2, 1>(tile_ptr, r0, r1, r2, r3, tbl, w0, w1, w2, w3, w4, w5, w6, w7);
      acc1 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w0), xv0, acc1);
      acc1 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w1), xv1, acc1);
      acc1 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w2), xv2, acc1);
      acc1 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w3), xv3, acc1);
      acc5 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w4), xv0, acc5);
      acc5 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w5), xv1, acc5);
      acc5 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w6), xv2, acc5);
      acc5 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w7), xv3, acc5);

      decode_quarter_tile_8x8<K2, 2>(tile_ptr, r0, r1, r2, r3, tbl, w0, w1, w2, w3, w4, w5, w6, w7);
      acc2 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w0), xv0, acc2);
      acc2 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w1), xv1, acc2);
      acc2 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w2), xv2, acc2);
      acc2 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w3), xv3, acc2);
      acc6 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w4), xv0, acc6);
      acc6 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w5), xv1, acc6);
      acc6 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w6), xv2, acc6);
      acc6 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w7), xv3, acc6);

      decode_quarter_tile_8x8<K2, 3>(tile_ptr, r0, r1, r2, r3, tbl, w0, w1, w2, w3, w4, w5, w6, w7);
      acc3 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w0), xv0, acc3);
      acc3 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w1), xv1, acc3);
      acc3 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w2), xv2, acc3);
      acc3 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w3), xv3, acc3);
      acc7 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w4), xv0, acc7);
      acc7 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w5), xv1, acc7);
      acc7 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w6), xv2, acc7);
      acc7 = _mm256_fmadd_ps(decode_mul1_8_bytesum_ps(w7), xv3, acc7);

      tile_ptr += row_stride;
    }

    const float bias = kExl3Mul1Bias * x_sum[0];
    float* dst = y_out + y_col_off;
    reduce4_halves_store_avx2(acc0, kExl3Mul1Scale, bias, dst + 0);
    reduce4_halves_store_avx2(acc1, kExl3Mul1Scale, bias, dst + 2);
    reduce4_halves_store_avx2(acc2, kExl3Mul1Scale, bias, dst + 4);
    reduce4_halves_store_avx2(acc3, kExl3Mul1Scale, bias, dst + 6);
    reduce4_halves_store_avx2(acc4, kExl3Mul1Scale, bias, dst + 8);
    reduce4_halves_store_avx2(acc5, kExl3Mul1Scale, bias, dst + 10);
    reduce4_halves_store_avx2(acc6, kExl3Mul1Scale, bias, dst + 12);
    reduce4_halves_store_avx2(acc7, kExl3Mul1Scale, bias, dst + 14);
    return;
  }

  const int k_dim = kb * 16;
  constexpr int kMaxMStack = 64;
  alignas(32) float acc_stack[kMaxMStack * 64];
  thread_local std::vector<float> acc_heap;
  float* acc_buf = acc_stack;
  if (m > kMaxMStack) {
    const size_t need = static_cast<size_t>(m) * 64;
    if (acc_heap.size() < need) acc_heap.resize(need);
    acc_buf = acc_heap.data();
  }
  std::memset(acc_buf, 0, static_cast<size_t>(m) * 64 * sizeof(float));

  for (int bk = 0; bk < kb; ++bk) {
    if (bk + 4 < kb) {
      _mm_prefetch(reinterpret_cast<const char*>(tile_ptr + 4 * row_stride), _MM_HINT_T0);
      if constexpr (WORDS * 4 > 64) {
        _mm_prefetch(reinterpret_cast<const char*>(tile_ptr + 4 * row_stride) + 64, _MM_HINT_T0);
      }
    }
    __m256i r0, r1, r2, r3;
    load_tile_regs_avx2<K2>(tile_ptr, r0, r1, r2, r3);

    auto run_quarter_multi_m = [&]<int Q>() {
      __m256i w0, w1, w2, w3, w4, w5, w6, w7;
      decode_quarter_tile_8x8<K2, Q>(
          tile_ptr, r0, r1, r2, r3, tbl, w0, w1, w2, w3, w4, w5, w6, w7);
      const __m256 f0 = decode_mul1_8_bytesum_ps(w0);
      const __m256 f1 = decode_mul1_8_bytesum_ps(w1);
      const __m256 f2 = decode_mul1_8_bytesum_ps(w2);
      const __m256 f3 = decode_mul1_8_bytesum_ps(w3);
      const __m256 f4 = decode_mul1_8_bytesum_ps(w4);
      const __m256 f5 = decode_mul1_8_bytesum_ps(w5);
      const __m256 f6 = decode_mul1_8_bytesum_ps(w6);
      const __m256 f7 = decode_mul1_8_bytesum_ps(w7);
      constexpr int lo_off = Q * 8;
      constexpr int hi_off = (Q + 4) * 8;
      for (int t = 0; t < m; ++t) {
        const float* xp = x_pack + static_cast<int64_t>(t) * k_dim + bk * 16;
        const __m256 xv0 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp + 0));
        const __m256 xv1 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp + 4));
        const __m256 xv2 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp + 8));
        const __m256 xv3 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(xp + 12));
        float* ab = acc_buf + t * 64;
        __m256 al = _mm256_loadu_ps(ab + lo_off);
        __m256 ah = _mm256_loadu_ps(ab + hi_off);
        al = _mm256_fmadd_ps(f0, xv0, al);
        al = _mm256_fmadd_ps(f1, xv1, al);
        al = _mm256_fmadd_ps(f2, xv2, al);
        al = _mm256_fmadd_ps(f3, xv3, al);
        ah = _mm256_fmadd_ps(f4, xv0, ah);
        ah = _mm256_fmadd_ps(f5, xv1, ah);
        ah = _mm256_fmadd_ps(f6, xv2, ah);
        ah = _mm256_fmadd_ps(f7, xv3, ah);
        _mm256_storeu_ps(ab + lo_off, al);
        _mm256_storeu_ps(ab + hi_off, ah);
      }
    };
    run_quarter_multi_m.template operator()<0>();
    run_quarter_multi_m.template operator()<1>();
    run_quarter_multi_m.template operator()<2>();
    run_quarter_multi_m.template operator()<3>();
    tile_ptr += row_stride;
  }

  for (int t = 0; t < m; ++t) {
    const float bias = kExl3Mul1Bias * x_sum[t];
    float* dst = y_out + static_cast<int64_t>(t) * y_stride + y_col_off;
    const float* ab = acc_buf + t * 64;
    reduce4_halves_store_avx2(_mm256_loadu_ps(ab + 0), kExl3Mul1Scale, bias, dst + 0);
    reduce4_halves_store_avx2(_mm256_loadu_ps(ab + 8), kExl3Mul1Scale, bias, dst + 2);
    reduce4_halves_store_avx2(_mm256_loadu_ps(ab + 16), kExl3Mul1Scale, bias, dst + 4);
    reduce4_halves_store_avx2(_mm256_loadu_ps(ab + 24), kExl3Mul1Scale, bias, dst + 6);
    reduce4_halves_store_avx2(_mm256_loadu_ps(ab + 32), kExl3Mul1Scale, bias, dst + 8);
    reduce4_halves_store_avx2(_mm256_loadu_ps(ab + 40), kExl3Mul1Scale, bias, dst + 10);
    reduce4_halves_store_avx2(_mm256_loadu_ps(ab + 48), kExl3Mul1Scale, bias, dst + 12);
    reduce4_halves_store_avx2(_mm256_loadu_ps(ab + 56), kExl3Mul1Scale, bias, dst + 14);
  }
}

static inline float pack_and_sum_fp32_avx2(
    const float* __restrict__ src_rot, float* __restrict__ out_pack, int D) noexcept {
  const __m256i idx = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
  __m256 vsum = _mm256_setzero_ps();
  for (int i = 0; i < D; i += 8) {
    __m256 v = _mm256_loadu_ps(src_rot + i);
    vsum = _mm256_add_ps(vsum, v);
    _mm256_storeu_ps(out_pack + i, _mm256_permutevar8x32_ps(v, idx));
  }
  return hsum256_ps(vsum);
}

static inline float prep_input_rot_pack_avx2(
    const uint16_t* __restrict__ x_fp16, const uint16_t* __restrict__ suh_fp16,
    float* __restrict__ tmp_rot, float* __restrict__ out_pack, int D) noexcept {
  for (int i = 0; i < D; i += 8) {
    __m256 xv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x_fp16 + i)));
    __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(suh_fp16 + i)));
    _mm256_storeu_ps(tmp_rot + i, _mm256_mul_ps(xv, sv));
  }
  for (int blk = 0; blk < D; blk += 128) {
    fwht128_avx2_inplace(tmp_rot + blk);
  }
  return pack_and_sum_fp32_avx2(tmp_rot, out_pack, D);
}

template <int K2>
static void run_w13_slice_avx2_k2(ColdMoeJob& job, int tid, int n_threads) {
  const int kb_w13 = job.hidden_size / 16;
  const int nb_w13 = job.inter_local / 16;
  const int64_t w1_words = static_cast<int64_t>(kb_w13) * nb_w13 * (4 * K2);
  const int n_groups = static_cast<int>(job.groups.size());
  const int total_tasks = job.total_w13_tasks;
  if (total_tasks <= 0 || n_groups <= 0) return;
  const int t0 = (total_tasks * tid) / n_threads;
  const int t1 = (total_tasks * (tid + 1)) / n_threads;

  int g_idx = 0;
  for (int task = t0; task < t1; ++task) {
    while (g_idx + 1 < n_groups &&
           task >= job.groups[static_cast<size_t>(g_idx + 1)].w13_task_off) {
      ++g_idx;
    }
    const ExpertGroup& g = job.groups[static_cast<size_t>(g_idx)];
    const int active_nb = (g.blk_end - g.blk_start) * 8;
    if (active_nb <= 0) continue;
    const int local_t = task - g.w13_task_off;
    const int proj = local_t / active_nb;
    const int bn = g.blk_start * 8 + (local_t % active_nb);

    const uint8_t* slab = job.cold_packed + static_cast<int64_t>(g.cold_idx) * job.slab_bytes;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(slab + job.off0) + (proj ? w1_words : 0);
    const int x_proj = (job.num_suh_projs == 1) ? 0 : proj;
    const float* xp = job.x_pack_buf.data() + g.xrot_off + static_cast<int64_t>(x_proj) * g.m * job.hidden_size;
    const float* xs = job.x_sum_buf.data() + (g.tok_off * job.num_suh_projs) + x_proj * g.m;
    float* dst = job.gu_buf.data() + g.gu_off + static_cast<int64_t>(proj) * g.m * job.inter_local;

    gemv_ntile_multi_m_avx2<K2>(
        tr, kb_w13, nb_w13, bn, xp, xs, g.m, dst, job.inter_local, bn * 16);
  }
}

static void run_prep_slice_avx2(ColdMoeJob& job, int tid, int n_threads) {
  const int n_groups = static_cast<int>(job.groups.size());
  const int H = job.hidden_size;
  const int sp = job.num_suh_projs;
  thread_local std::vector<float> tmp_rot;
  if (static_cast<int>(tmp_rot.size()) < H) tmp_rot.resize(static_cast<size_t>(H));

  int flat_idx = 0;
  for (int g_idx = 0; g_idx < n_groups; ++g_idx) {
    const ExpertGroup& g = job.groups[static_cast<size_t>(g_idx)];
    const uint8_t* slab = job.cold_packed + static_cast<int64_t>(g.cold_idx) * job.slab_bytes;
    const uint16_t* w13_suh = reinterpret_cast<const uint16_t*>(slab + job.off2);
    for (int p = 0; p < sp; ++p) {
      for (int t = 0; t < g.m; ++t, ++flat_idx) {
        if ((flat_idx % n_threads) != tid) continue;
        const int32_t tok = job.toks[static_cast<size_t>(g.tok_off + t)];
        const uint16_t* x_row = job.x_fp16 + static_cast<int64_t>(tok) * H;
        float* dst_pack =
            job.x_pack_buf.data() + g.xrot_off + static_cast<int64_t>(p * g.m + t) * H;
        job.x_sum_buf[static_cast<size_t>(g.tok_off * sp + p * g.m + t)] =
            prep_input_rot_pack_avx2(
                x_row, w13_suh + static_cast<int64_t>(p) * H, tmp_rot.data(), dst_pack, H);
      }
    }
  }
}

static void dispatch_w13_avx2(ColdMoeJob& job, int tid, int n_threads) {
  switch (job.K2) {
    case 2: run_w13_slice_avx2_k2<2>(job, tid, n_threads); break;
    case 3: run_w13_slice_avx2_k2<3>(job, tid, n_threads); break;
    case 4: run_w13_slice_avx2_k2<4>(job, tid, n_threads); break;
    case 5: run_w13_slice_avx2_k2<5>(job, tid, n_threads); break;
    case 6: run_w13_slice_avx2_k2<6>(job, tid, n_threads); break;
    case 7: run_w13_slice_avx2_k2<7>(job, tid, n_threads); break;
    case 8: run_w13_slice_avx2_k2<8>(job, tid, n_threads); break;
    case 10: run_w13_slice_avx2_k2<10>(job, tid, n_threads); break;
    case 12: run_w13_slice_avx2_k2<12>(job, tid, n_threads); break;
    default: break;
  }
}

static void run_w13_epilogue_slice_avx2(ColdMoeJob& job, int tid, int n_threads) {
  const int n_groups = static_cast<int>(job.groups.size());
  const int inter = job.inter_local;
  const float lim = job.swiglu_limit;

  int flat_idx = 0;
  thread_local std::vector<float> tmp_inter;
  if (static_cast<int>(tmp_inter.size()) < inter) tmp_inter.resize(static_cast<size_t>(inter));

  for (int g_idx = 0; g_idx < n_groups; ++g_idx) {
    const ExpertGroup& g = job.groups[static_cast<size_t>(g_idx)];
    const int i_start = g.blk_start * 128;
    const int i_end = g.blk_end * 128;
    const int active_inter = i_end - i_start;
    if (active_inter <= 0) continue;
    const uint8_t* slab = job.cold_packed + static_cast<int64_t>(g.cold_idx) * job.slab_bytes;
    const uint16_t* w13_svh = reinterpret_cast<const uint16_t*>(slab + job.off3);
    const uint16_t* w2_suh = reinterpret_cast<const uint16_t*>(slab + job.off4);

    for (int t = 0; t < g.m; ++t, ++flat_idx) {
      if ((flat_idx % n_threads) != tid) continue;
      float* g_vec = job.gu_buf.data() + g.gu_off + static_cast<int64_t>(t) * inter;
      float* u_vec = job.gu_buf.data() + g.gu_off + static_cast<int64_t>(g.m + t) * inter;

      for (int blk = i_start; blk < i_end; blk += 128) {
        fwht128_avx2_inplace(g_vec + blk);
        fwht128_avx2_inplace(u_vec + blk);
      }

      const float rw = job.rws[static_cast<size_t>(g.tok_off + t)];
      for (int i = i_start; i < i_end; i += 8) {
        __m256 gv = _mm256_mul_ps(
            _mm256_loadu_ps(g_vec + i),
            _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w13_svh + i))));
        __m256 uv = _mm256_mul_ps(
            _mm256_loadu_ps(u_vec + i),
            _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w13_svh + inter + i))));
        __m256 su = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2_suh + i)));

        alignas(32) float ga[8], ua[8], sua[8], oa[8];
        _mm256_store_ps(ga, gv);
        _mm256_store_ps(ua, uv);
        _mm256_store_ps(sua, su);
        for (int j = 0; j < 8; ++j) {
          float gf = ga[j];
          float uf = ua[j];
          if (lim > 0.0f) {
            if (gf > lim) gf = lim;
            if (uf > lim) uf = lim;
            if (uf < -lim) uf = -lim;
          }
          const float silu_g = gf / (1.0f + std::exp(-gf));
          oa[j] = silu_g * uf * rw * sua[j];
        }
        _mm256_storeu_ps(tmp_inter.data() + (i - i_start), _mm256_load_ps(oa));
      }

      for (int blk = 0; blk < active_inter; blk += 128) {
        fwht128_avx2_inplace(tmp_inter.data() + blk);
      }

      float* ip = job.inter_pack_buf.data() + g.inter_off + static_cast<int64_t>(t) * active_inter;
      job.inter_sum_buf[static_cast<size_t>(g.tok_off + t)] =
          pack_and_sum_fp32_avx2(tmp_inter.data(), ip, active_inter);
    }
  }
}

template <int K2>
static void run_w2_slice_avx2_k2(ColdMoeJob& job, int tid, int n_threads) {
  const int nb_w2 = job.hidden_size / 16;
  const int n_blk128 = job.hidden_size / 128;
  const int b0 = (n_blk128 * tid) / n_threads;
  const int b1 = (n_blk128 * (tid + 1)) / n_threads;
  if (b0 >= b1) return;

  for (int tok = 0; tok < job.M; ++tok) {
    if (job.tok_mask != 0u && (((job.tok_mask >> tok) & 1u) == 0u)) continue;
    std::memset(
        job.out_fp32 + static_cast<int64_t>(tok) * job.hidden_size + b0 * 128, 0,
        static_cast<size_t>((b1 - b0) * 128) * sizeof(float));
  }

  int max_m = 1;
  for (const auto& g : job.groups) {
    if (g.m > max_m) max_m = g.m;
  }
  thread_local std::vector<float> y_blk;
  if (static_cast<int>(y_blk.size()) < max_m * 128) {
    y_blk.resize(static_cast<size_t>(max_m) * 128);
  }

  const int n_groups = static_cast<int>(job.groups.size());
  for (int g_idx = 0; g_idx < n_groups; ++g_idx) {
    const ExpertGroup& g = job.groups[static_cast<size_t>(g_idx)];
    const int active_kb = (g.blk_end - g.blk_start) * 8;
    if (active_kb <= 0) continue;
    const uint8_t* slab = job.cold_packed + static_cast<int64_t>(g.cold_idx) * job.slab_bytes;
    const uint32_t* w2_tr = reinterpret_cast<const uint32_t*>(slab + job.off1) +
                            static_cast<int64_t>(g.blk_start * 8) * nb_w2 * (4 * K2);
    const uint16_t* w2_svh = reinterpret_cast<const uint16_t*>(slab + job.off5);
    const float* ip = job.inter_pack_buf.data() + g.inter_off;
    const float* isum = job.inter_sum_buf.data() + g.tok_off;

    for (int blk = b0; blk < b1; ++blk) {
      const int bn_base = blk * 8;
      for (int sub = 0; sub < 8; ++sub) {
        gemv_ntile_multi_m_avx2<K2>(
            w2_tr, active_kb, nb_w2, bn_base + sub, ip, isum, g.m,
            y_blk.data(), 128, sub * 16);
      }

      const uint16_t* svh_blk = w2_svh + blk * 128;
      for (int t = 0; t < g.m; ++t) {
        float* yb = y_blk.data() + static_cast<int64_t>(t) * 128;
        fwht128_avx2_inplace(yb);
        float* out_row =
            job.out_fp32 +
            static_cast<int64_t>(job.toks[static_cast<size_t>(g.tok_off + t)]) * job.hidden_size +
            blk * 128;
        for (int i = 0; i < 128; i += 8) {
          __m256 yv = _mm256_loadu_ps(yb + i);
          __m256 sv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(svh_blk + i)));
          __m256 ov = _mm256_loadu_ps(out_row + i);
          _mm256_storeu_ps(out_row + i, _mm256_fmadd_ps(yv, sv, ov));
        }
      }
    }
  }
}

static void dispatch_w2_avx2(ColdMoeJob& job, int tid, int n_threads) {
  switch (job.K2) {
    case 2: run_w2_slice_avx2_k2<2>(job, tid, n_threads); break;
    case 3: run_w2_slice_avx2_k2<3>(job, tid, n_threads); break;
    case 4: run_w2_slice_avx2_k2<4>(job, tid, n_threads); break;
    case 5: run_w2_slice_avx2_k2<5>(job, tid, n_threads); break;
    case 6: run_w2_slice_avx2_k2<6>(job, tid, n_threads); break;
    case 7: run_w2_slice_avx2_k2<7>(job, tid, n_threads); break;
    case 8: run_w2_slice_avx2_k2<8>(job, tid, n_threads); break;
    case 10: run_w2_slice_avx2_k2<10>(job, tid, n_threads); break;
    case 12: run_w2_slice_avx2_k2<12>(job, tid, n_threads); break;
    default: break;
  }
}

}  // namespace

const CpuKernelOps* get_avx2_fma_ops() noexcept {
  static constexpr CpuKernelOps kOps = {
      &run_prep_slice_avx2,
      &dispatch_w13_avx2,
      &run_w13_epilogue_slice_avx2,
      &dispatch_w2_avx2,
      false,
      2,
  };
  return &kOps;
}

}  // namespace onecat::exl3_cpu
