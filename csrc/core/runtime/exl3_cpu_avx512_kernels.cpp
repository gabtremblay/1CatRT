// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Zen 4 AVX-512F + VNNI + VBMI2 + BF16 EXL3 Cold-Expert Kernels.
// Compiled ONLY on x86_64 with per-file AVX-512/BF16 ISA flags and dispatched
// at runtime via __builtin_cpu_supports() from exl3_cpu_pool.cpp.
// STRICT HYGIENE: Pure C++20 + <immintrin.h>. Zero CUDA / Torch / Python / getenv.

#include "runtime/exl3_cpu_internal.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace onecat::exl3_cpu {
namespace {

static inline bool use_bf16_for_m(int m) noexcept {
#if defined(__AVX512BF16__)
  return m >= kExl3Bf16MinM;
#else
  (void)m;
  return false;
#endif
}

static inline uint32_t funnelshift_r(uint32_t lo, uint32_t hi, uint32_t s) noexcept {
  const uint64_t comb = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
  return static_cast<uint32_t>(comb >> (s & 31u));
}

template <int WORDS>
static inline int dq_wrap_idx(int i) noexcept {
  return i >= WORDS ? i - WORDS : i;
}

template <int K2>
struct CpuTileMetaVec {
  static constexpr int BITS = K2 >> 1;
  static constexpr bool HALF_K = (K2 & 1) != 0;
  static constexpr int WORDS = 4 * K2;

  alignas(64) int32_t i0[32];
  alignas(64) int32_t i1[32];
  alignas(64) int32_t i2[32];
  alignas(64) int32_t i3[32];
  alignas(64) int32_t s0[32];
  alignas(64) int32_t s1[32];

  CpuTileMetaVec() noexcept {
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
static inline const CpuTileMetaVec<K2>& get_meta_vec() noexcept {
  static const CpuTileMetaVec<K2> tbl;
  return tbl;
}

static inline void fwht128_avx512_inplace(float* __restrict__ p) noexcept {
  __m512 v0 = _mm512_loadu_ps(p + 0);
  __m512 v1 = _mm512_loadu_ps(p + 16);
  __m512 v2 = _mm512_loadu_ps(p + 32);
  __m512 v3 = _mm512_loadu_ps(p + 48);
  __m512 v4 = _mm512_loadu_ps(p + 64);
  __m512 v5 = _mm512_loadu_ps(p + 80);
  __m512 v6 = _mm512_loadu_ps(p + 96);
  __m512 v7 = _mm512_loadu_ps(p + 112);

  const __mmask16 m1 = 0xAAAAu;
  const __mmask16 m2 = 0xCCCCu;
  const __mmask16 m4 = 0xF0F0u;
  const __mmask16 m8 = 0xFF00u;

  auto stage_in_reg = [&](__m512& v) {
    __m512 p1 = _mm512_permute_ps(v, 0xB1);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, p1), m1, p1, v);
    __m512 p2 = _mm512_permute_ps(v, 0x4E);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, p2), m2, p2, v);
    __m512 p4 = _mm512_shuffle_f32x4(v, v, 0xB1);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, p4), m4, p4, v);
    __m512 p8 = _mm512_shuffle_f32x4(v, v, 0x4E);
    v = _mm512_mask_sub_ps(_mm512_add_ps(v, p8), m8, p8, v);
  };

  stage_in_reg(v0);
  stage_in_reg(v1);
  stage_in_reg(v2);
  stage_in_reg(v3);
  stage_in_reg(v4);
  stage_in_reg(v5);
  stage_in_reg(v6);
  stage_in_reg(v7);

  __m512 a0 = _mm512_add_ps(v0, v1), a1 = _mm512_sub_ps(v0, v1);
  __m512 a2 = _mm512_add_ps(v2, v3), a3 = _mm512_sub_ps(v2, v3);
  __m512 a4 = _mm512_add_ps(v4, v5), a5 = _mm512_sub_ps(v4, v5);
  __m512 a6 = _mm512_add_ps(v6, v7), a7 = _mm512_sub_ps(v6, v7);

  __m512 b0 = _mm512_add_ps(a0, a2), b2 = _mm512_sub_ps(a0, a2);
  __m512 b1 = _mm512_add_ps(a1, a3), b3 = _mm512_sub_ps(a1, a3);
  __m512 b4 = _mm512_add_ps(a4, a6), b6 = _mm512_sub_ps(a4, a6);
  __m512 b5 = _mm512_add_ps(a5, a7), b7 = _mm512_sub_ps(a5, a7);

  const __m512 scale = _mm512_set1_ps(kExl3InvSqrt128);
  _mm512_storeu_ps(p + 0, _mm512_mul_ps(_mm512_add_ps(b0, b4), scale));
  _mm512_storeu_ps(p + 16, _mm512_mul_ps(_mm512_add_ps(b1, b5), scale));
  _mm512_storeu_ps(p + 32, _mm512_mul_ps(_mm512_add_ps(b2, b6), scale));
  _mm512_storeu_ps(p + 48, _mm512_mul_ps(_mm512_add_ps(b3, b7), scale));
  _mm512_storeu_ps(p + 64, _mm512_mul_ps(_mm512_sub_ps(b0, b4), scale));
  _mm512_storeu_ps(p + 80, _mm512_mul_ps(_mm512_sub_ps(b1, b5), scale));
  _mm512_storeu_ps(p + 96, _mm512_mul_ps(_mm512_sub_ps(b2, b6), scale));
  _mm512_storeu_ps(p + 112, _mm512_mul_ps(_mm512_sub_ps(b3, b7), scale));
}

static inline __m512 decode_mul1_16_bytesum_ps(__m512i w16) noexcept {
  const __m512i k_mul = _mm512_set1_epi32(static_cast<int>(0x83DCD12Du));
  const __m512i k_ones = _mm512_set1_epi32(0x01010101);
  const __m512i x = _mm512_mullo_epi32(w16, k_mul);
#if defined(__AVX512VNNI__)
  const __m512i sum = _mm512_dpbusd_epi32(_mm512_setzero_si512(), x, k_ones);
#else
  const __m512i k_mask = _mm512_set1_epi32(0x00FF00FF);
  const __m512i k_one16 = _mm512_set1_epi16(1);
  const __m512i b02 = _mm512_and_si512(x, k_mask);
  const __m512i b13 = _mm512_and_si512(_mm512_srli_epi32(x, 8), k_mask);
  const __m512i sum = _mm512_madd_epi16(_mm512_add_epi16(b02, b13), k_one16);
#endif
  return _mm512_cvtepi32_ps(sum);
}

static inline __m512i funnelshift_r_vec(__m512i lo, __m512i hi, __m512i sh) noexcept {
#if defined(__AVX512VBMI2__)
  return _mm512_shrdv_epi32(lo, hi, sh);
#else
  const __m512i k32 = _mm512_set1_epi32(32);
  const __m512i r = _mm512_srlv_epi32(lo, sh);
  const __m512i l = _mm512_sllv_epi32(hi, _mm512_sub_epi32(k32, sh));
  const __mmask16 nz = _mm512_test_epi32_mask(sh, _mm512_set1_epi32(31));
  return _mm512_mask_or_epi32(r, nz, r, l);
#endif
}

template <int SHIFT>
static inline __m512i funnelshift_r_imm(__m512i lo, __m512i hi) noexcept {
#if defined(__AVX512VBMI2__)
  return _mm512_shrdi_epi32(lo, hi, SHIFT);
#else
  return _mm512_or_si512(_mm512_srli_epi32(lo, SHIFT), _mm512_slli_epi32(hi, 32 - SHIFT));
#endif
}

template <int K2>
static inline void decode_half_tile_8x16(
    const uint32_t* __restrict__ ptr,
    const __m512i raw0,
    const __m512i raw1,
    const CpuTileMetaVec<K2>& tbl,
    int off16,
    __m512i& w0, __m512i& w1, __m512i& w2, __m512i& w3,
    __m512i& w4, __m512i& w5, __m512i& w6, __m512i& w7) noexcept {
  constexpr int BITS = K2 >> 1;
  constexpr bool HALF_K = (K2 & 1) != 0;
  const __m512i k_ffff = _mm512_set1_epi32(0xFFFF);

  if constexpr (!HALF_K && BITS == 1) {
    const __m512i va = _mm512_permutexvar_epi32(_mm512_load_si512(tbl.i0 + off16), raw0);
    const __m512i vb = _mm512_permutexvar_epi32(_mm512_load_si512(tbl.i1 + off16), raw0);
    const __m512i b = funnelshift_r_vec(vb, va, _mm512_load_si512(tbl.s0 + off16));
    w7 = _mm512_and_si512(b, k_ffff);
    w6 = _mm512_and_si512(_mm512_srli_epi32(b, 1), k_ffff);
    w5 = _mm512_and_si512(_mm512_srli_epi32(b, 2), k_ffff);
    w4 = _mm512_and_si512(_mm512_srli_epi32(b, 3), k_ffff);
    w3 = _mm512_and_si512(_mm512_srli_epi32(b, 4), k_ffff);
    w2 = _mm512_and_si512(_mm512_srli_epi32(b, 5), k_ffff);
    w1 = _mm512_and_si512(_mm512_srli_epi32(b, 6), k_ffff);
    w0 = _mm512_and_si512(_mm512_srli_epi32(b, 7), k_ffff);
  } else if constexpr (HALF_K && BITS == 1) {
    const __m512i va = _mm512_permutexvar_epi32(_mm512_load_si512(tbl.i0 + off16), raw0);
    const __m512i vb = _mm512_permutexvar_epi32(_mm512_load_si512(tbl.i1 + off16), raw0);
    const __m512i vs = _mm512_load_si512(tbl.s0 + off16);
    const __m512i t7 = funnelshift_r_vec(vb, va, vs);
    const __m512i hi = _mm512_srlv_epi32(va, vs);
    const __m512i t3 = funnelshift_r_imm<6>(t7, hi);
    w7 = _mm512_and_si512(t7, k_ffff);
    w6 = _mm512_and_si512(_mm512_srli_epi32(t7, 2), k_ffff);
    w5 = _mm512_and_si512(_mm512_srli_epi32(t7, 3), k_ffff);
    w4 = _mm512_and_si512(_mm512_srli_epi32(t7, 5), k_ffff);
    w3 = _mm512_and_si512(t3, k_ffff);
    w2 = _mm512_and_si512(_mm512_srli_epi32(t3, 2), k_ffff);
    w1 = _mm512_and_si512(_mm512_srli_epi32(t3, 3), k_ffff);
    w0 = _mm512_and_si512(_mm512_srli_epi32(t3, 5), k_ffff);
  } else if constexpr (!HALF_K && BITS == 2) {
    const __m512i va = _mm512_permutexvar_epi32(_mm512_load_si512(tbl.i0 + off16), raw0);
    const __m512i vb = _mm512_permutexvar_epi32(_mm512_load_si512(tbl.i1 + off16), raw0);
    const __m512i b = funnelshift_r_vec(vb, va, _mm512_load_si512(tbl.s0 + off16));
    w7 = _mm512_and_si512(b, k_ffff);
    w6 = _mm512_and_si512(_mm512_srli_epi32(b, 2), k_ffff);
    w5 = _mm512_and_si512(_mm512_srli_epi32(b, 4), k_ffff);
    w4 = _mm512_and_si512(_mm512_srli_epi32(b, 6), k_ffff);
    w3 = _mm512_and_si512(_mm512_srli_epi32(b, 8), k_ffff);
    w2 = _mm512_and_si512(_mm512_srli_epi32(b, 10), k_ffff);
    w1 = _mm512_and_si512(_mm512_srli_epi32(b, 12), k_ffff);
    w0 = _mm512_and_si512(_mm512_srli_epi32(b, 14), k_ffff);
  } else if constexpr (HALF_K && BITS == 2) {
    const __m512i va = _mm512_permutex2var_epi32(raw0, _mm512_load_si512(tbl.i0 + off16), raw1);
    const __m512i vb = _mm512_permutex2var_epi32(raw0, _mm512_load_si512(tbl.i1 + off16), raw1);
    const __m512i vs = _mm512_load_si512(tbl.s0 + off16);
    const __m512i t7 = funnelshift_r_vec(vb, va, vs);
    const __m512i hi = _mm512_srlv_epi32(va, vs);
    const __m512i t3 = funnelshift_r_imm<10>(t7, hi);
    w7 = _mm512_and_si512(t7, k_ffff);
    w6 = _mm512_and_si512(_mm512_srli_epi32(t7, 3), k_ffff);
    w5 = _mm512_and_si512(_mm512_srli_epi32(t7, 5), k_ffff);
    w4 = _mm512_and_si512(_mm512_srli_epi32(t7, 8), k_ffff);
    w3 = _mm512_and_si512(t3, k_ffff);
    w2 = _mm512_and_si512(_mm512_srli_epi32(t3, 3), k_ffff);
    w1 = _mm512_and_si512(_mm512_srli_epi32(t3, 5), k_ffff);
    w0 = _mm512_and_si512(_mm512_srli_epi32(t3, 8), k_ffff);
  } else if constexpr (!HALF_K && BITS == 3) {
    const __m512i va = _mm512_permutex2var_epi32(raw0, _mm512_load_si512(tbl.i0 + off16), raw1);
    const __m512i vb = _mm512_permutex2var_epi32(raw0, _mm512_load_si512(tbl.i1 + off16), raw1);
    const __m512i vs = _mm512_load_si512(tbl.s0 + off16);
    const __m512i t7 = funnelshift_r_vec(vb, va, vs);
    const __m512i hi = _mm512_srlv_epi32(va, vs);
    const __m512i t3 = funnelshift_r_imm<12>(t7, hi);
    w7 = _mm512_and_si512(t7, k_ffff);
    w6 = _mm512_and_si512(_mm512_srli_epi32(t7, 3), k_ffff);
    w5 = _mm512_and_si512(_mm512_srli_epi32(t7, 6), k_ffff);
    w4 = _mm512_and_si512(_mm512_srli_epi32(t7, 9), k_ffff);
    w3 = _mm512_and_si512(t3, k_ffff);
    w2 = _mm512_and_si512(_mm512_srli_epi32(t3, 3), k_ffff);
    w1 = _mm512_and_si512(_mm512_srli_epi32(t3, 6), k_ffff);
    w0 = _mm512_and_si512(_mm512_srli_epi32(t3, 9), k_ffff);
  } else if constexpr (HALF_K && BITS == 3) {
    const __m512i a7 = _mm512_permutex2var_epi32(raw0, _mm512_load_si512(tbl.i0 + off16), raw1);
    const __m512i b7 = _mm512_permutex2var_epi32(raw0, _mm512_load_si512(tbl.i1 + off16), raw1);
    const __m512i t7 = funnelshift_r_vec(b7, a7, _mm512_load_si512(tbl.s0 + off16));
    const __m512i a3 = _mm512_permutex2var_epi32(raw0, _mm512_load_si512(tbl.i2 + off16), raw1);
    const __m512i b3 = _mm512_permutex2var_epi32(raw0, _mm512_load_si512(tbl.i3 + off16), raw1);
    const __m512i t3 = funnelshift_r_vec(b3, a3, _mm512_load_si512(tbl.s1 + off16));
    w7 = _mm512_and_si512(t7, k_ffff);
    w6 = _mm512_and_si512(_mm512_srli_epi32(t7, 4), k_ffff);
    w5 = _mm512_and_si512(_mm512_srli_epi32(t7, 7), k_ffff);
    w4 = _mm512_and_si512(_mm512_srli_epi32(t7, 11), k_ffff);
    w3 = _mm512_and_si512(t3, k_ffff);
    w2 = _mm512_and_si512(_mm512_srli_epi32(t3, 4), k_ffff);
    w1 = _mm512_and_si512(_mm512_srli_epi32(t3, 7), k_ffff);
    w0 = _mm512_and_si512(_mm512_srli_epi32(t3, 11), k_ffff);
  } else if constexpr (!HALF_K && BITS == 4) {
    const __m512i va = _mm512_permutex2var_epi32(raw0, _mm512_load_si512(tbl.i0 + off16), raw1);
    const __m512i vb = (off16 == 0) ? raw0 : raw1;
    const __m512i s = funnelshift_r_imm<20>(vb, va);
    w7 = _mm512_and_si512(vb, k_ffff);
    w6 = _mm512_and_si512(_mm512_srli_epi32(vb, 4), k_ffff);
    w5 = _mm512_and_si512(_mm512_srli_epi32(vb, 8), k_ffff);
    w4 = _mm512_and_si512(_mm512_srli_epi32(vb, 12), k_ffff);
    w3 = _mm512_srli_epi32(vb, 16);
    w2 = _mm512_and_si512(s, k_ffff);
    w1 = _mm512_and_si512(_mm512_srli_epi32(s, 4), k_ffff);
    w0 = _mm512_and_si512(_mm512_srli_epi32(s, 8), k_ffff);
  } else if constexpr (!HALF_K && BITS == 5) {
    alignas(64) uint32_t m0[16];
    alignas(64) uint32_t lo[16];
    for (int j = 0; j < 16; ++j) {
      const int L = off16 + j;
      const uint32_t u0 = ptr[tbl.i0[L]];
      const uint32_t u1 = ptr[tbl.i1[L]];
      const uint32_t u2 = ptr[tbl.i2[L]];
      const uint32_t sh = static_cast<uint32_t>(tbl.s0[L]);
      lo[j] = funnelshift_r(u2, u1, sh);
      const uint32_t mid = funnelshift_r(u1, u0, sh);
      m0[j] = funnelshift_r(lo[j], mid, 20);
    }
    const __m512i vlo = _mm512_load_si512(lo);
    const __m512i vm0 = _mm512_load_si512(m0);
    w7 = _mm512_and_si512(vlo, k_ffff);
    w6 = _mm512_and_si512(_mm512_srli_epi32(vlo, 5), k_ffff);
    w5 = _mm512_and_si512(_mm512_srli_epi32(vlo, 10), k_ffff);
    w4 = _mm512_and_si512(_mm512_srli_epi32(vlo, 15), k_ffff);
    w3 = _mm512_and_si512(vm0, k_ffff);
    w2 = _mm512_and_si512(_mm512_srli_epi32(vm0, 5), k_ffff);
    w1 = _mm512_and_si512(_mm512_srli_epi32(vm0, 10), k_ffff);
    w0 = _mm512_and_si512(_mm512_srli_epi32(vm0, 15), k_ffff);
  } else if constexpr (!HALF_K && BITS == 6) {
    alignas(64) uint32_t mid[16];
    alignas(64) uint32_t m0[16];
    alignas(64) uint32_t lo[16];
    for (int j = 0; j < 16; ++j) {
      const int L = off16 + j;
      const uint32_t u0 = ptr[tbl.i0[L]];
      const uint32_t u1 = ptr[tbl.i1[L]];
      const uint32_t u2 = ptr[tbl.i2[L]];
      const uint32_t sh = static_cast<uint32_t>(tbl.s0[L]);
      lo[j] = funnelshift_r(u2, u1, sh);
      mid[j] = funnelshift_r(u1, u0, sh);
      m0[j] = funnelshift_r(lo[j], mid[j], 18);
    }
    const __m512i vlo = _mm512_load_si512(lo);
    const __m512i vm0 = _mm512_load_si512(m0);
    const __m512i vmid = _mm512_load_si512(mid);
    w7 = _mm512_and_si512(vlo, k_ffff);
    w6 = _mm512_and_si512(_mm512_srli_epi32(vlo, 6), k_ffff);
    w5 = _mm512_and_si512(_mm512_srli_epi32(vlo, 12), k_ffff);
    w4 = _mm512_and_si512(vm0, k_ffff);
    w3 = _mm512_and_si512(_mm512_srli_epi32(vm0, 6), k_ffff);
    w2 = _mm512_and_si512(_mm512_srli_epi32(vm0, 12), k_ffff);
    w1 = _mm512_and_si512(_mm512_srli_epi32(vmid, 4), k_ffff);
    w0 = _mm512_and_si512(_mm512_srli_epi32(vmid, 10), k_ffff);
  }
}

static inline void reduce4_quarters_store(
    __m512 v, float scale, float bias, float* __restrict__ dst) noexcept {
  __m512 t1 = _mm512_add_ps(v, _mm512_permute_ps(v, 0xB1));
  __m512 t2 = _mm512_add_ps(t1, _mm512_permute_ps(t1, 0x4E));
  alignas(64) float tmp[16];
  _mm512_store_ps(tmp, t2);
  dst[0] = tmp[0] * scale + bias;
  dst[1] = tmp[4] * scale + bias;
  dst[2] = tmp[8] * scale + bias;
  dst[3] = tmp[12] * scale + bias;
}

template <int K2>
static inline void gemv_ntile_multi_m(
    const uint32_t* __restrict__ trellis_base, int kb, int nb, int bn,
    const float* __restrict__ x_pack, const float* __restrict__ x_sum, int m,
    float* __restrict__ y_out, int y_stride, int y_col_off) {
  constexpr int WORDS = 4 * K2;
  const int64_t row_stride = static_cast<int64_t>(nb) * WORDS;
  const uint32_t* tile_ptr = trellis_base + static_cast<int64_t>(bn) * WORDS;
  const auto& tbl = get_meta_vec<K2>();

  constexpr __mmask16 tail_mask =
      (WORDS <= 16) ? static_cast<__mmask16>((1u << WORDS) - 1u)
                    : ((WORDS < 32) ? static_cast<__mmask16>((1u << (WORDS - 16)) - 1u)
                                    : static_cast<__mmask16>(0xFFFFu));

  auto load_tile_regs = [](const uint32_t* p, __m512i& r0, __m512i& r1) {
    if constexpr (WORDS < 16) {
      r0 = _mm512_maskz_loadu_epi32(tail_mask, p);
      r1 = _mm512_setzero_si512();
    } else if constexpr (WORDS == 16) {
      r0 = _mm512_loadu_si512(p);
      r1 = _mm512_setzero_si512();
    } else if constexpr (WORDS < 32) {
      r0 = _mm512_loadu_si512(p);
      r1 = _mm512_maskz_loadu_epi32(tail_mask, p + 16);
    } else if constexpr (WORDS == 32) {
      r0 = _mm512_loadu_si512(p);
      r1 = _mm512_loadu_si512(p + 16);
    } else {
      r0 = _mm512_setzero_si512();
      r1 = _mm512_setzero_si512();
    }
  };

  if (m == 1) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();

    for (int bk = 0; bk < kb; ++bk) {
      if (bk + 4 < kb) {
        _mm_prefetch(reinterpret_cast<const char*>(tile_ptr + 4 * row_stride), _MM_HINT_T0);
        if constexpr (WORDS * 4 > 64) {
          _mm_prefetch(reinterpret_cast<const char*>(tile_ptr + 4 * row_stride) + 64, _MM_HINT_T0);
        }
      }
      const float* xp = x_pack + bk * 16;
      const __m512 xv0 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 0));
      const __m512 xv1 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 4));
      const __m512 xv2 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 8));
      const __m512 xv3 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 12));

      __m512i r0, r1;
      load_tile_regs(tile_ptr, r0, r1);

      __m512i w0, w1, w2, w3, w4, w5, w6, w7;
      decode_half_tile_8x16<K2>(tile_ptr, r0, r1, tbl, 0, w0, w1, w2, w3, w4, w5, w6, w7);
      acc0 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w0), xv0, acc0);
      acc0 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w1), xv1, acc0);
      acc0 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w2), xv2, acc0);
      acc0 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w3), xv3, acc0);
      acc2 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w4), xv0, acc2);
      acc2 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w5), xv1, acc2);
      acc2 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w6), xv2, acc2);
      acc2 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w7), xv3, acc2);

      decode_half_tile_8x16<K2>(tile_ptr, r0, r1, tbl, 16, w0, w1, w2, w3, w4, w5, w6, w7);
      acc1 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w0), xv0, acc1);
      acc1 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w1), xv1, acc1);
      acc1 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w2), xv2, acc1);
      acc1 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w3), xv3, acc1);
      acc3 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w4), xv0, acc3);
      acc3 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w5), xv1, acc3);
      acc3 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w6), xv2, acc3);
      acc3 = _mm512_fmadd_ps(decode_mul1_16_bytesum_ps(w7), xv3, acc3);

      tile_ptr += row_stride;
    }

    const float bias = kExl3Mul1Bias * x_sum[0];
    float* dst = y_out + y_col_off;
    reduce4_quarters_store(acc0, kExl3Mul1Scale, bias, dst + 0);
    reduce4_quarters_store(acc1, kExl3Mul1Scale, bias, dst + 4);
    reduce4_quarters_store(acc2, kExl3Mul1Scale, bias, dst + 8);
    reduce4_quarters_store(acc3, kExl3Mul1Scale, bias, dst + 12);
    return;
  }

  const int k_dim = kb * 16;
  constexpr int kMaxMStack = 64;
  alignas(64) float acc_stack[kMaxMStack * 64];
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
    __m512i r0, r1;
    load_tile_regs(tile_ptr, r0, r1);

    __m512i w0, w1, w2, w3, w4, w5, w6, w7;
    decode_half_tile_8x16<K2>(tile_ptr, r0, r1, tbl, 0, w0, w1, w2, w3, w4, w5, w6, w7);
    const __m512 f0 = decode_mul1_16_bytesum_ps(w0);
    const __m512 f1 = decode_mul1_16_bytesum_ps(w1);
    const __m512 f2 = decode_mul1_16_bytesum_ps(w2);
    const __m512 f3 = decode_mul1_16_bytesum_ps(w3);
    const __m512 f4 = decode_mul1_16_bytesum_ps(w4);
    const __m512 f5 = decode_mul1_16_bytesum_ps(w5);
    const __m512 f6 = decode_mul1_16_bytesum_ps(w6);
    const __m512 f7 = decode_mul1_16_bytesum_ps(w7);
    for (int t = 0; t < m; ++t) {
      const float* xp = x_pack + static_cast<int64_t>(t) * k_dim + bk * 16;
      const __m512 xv0 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 0));
      const __m512 xv1 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 4));
      const __m512 xv2 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 8));
      const __m512 xv3 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 12));
      float* ab = acc_buf + t * 64;
      __m512 a0 = _mm512_loadu_ps(ab + 0);
      __m512 a2 = _mm512_loadu_ps(ab + 32);
      a0 = _mm512_fmadd_ps(f0, xv0, a0);
      a0 = _mm512_fmadd_ps(f1, xv1, a0);
      a0 = _mm512_fmadd_ps(f2, xv2, a0);
      a0 = _mm512_fmadd_ps(f3, xv3, a0);
      a2 = _mm512_fmadd_ps(f4, xv0, a2);
      a2 = _mm512_fmadd_ps(f5, xv1, a2);
      a2 = _mm512_fmadd_ps(f6, xv2, a2);
      a2 = _mm512_fmadd_ps(f7, xv3, a2);
      _mm512_storeu_ps(ab + 0, a0);
      _mm512_storeu_ps(ab + 32, a2);
    }

    decode_half_tile_8x16<K2>(tile_ptr, r0, r1, tbl, 16, w0, w1, w2, w3, w4, w5, w6, w7);
    const __m512 g0 = decode_mul1_16_bytesum_ps(w0);
    const __m512 g1 = decode_mul1_16_bytesum_ps(w1);
    const __m512 g2 = decode_mul1_16_bytesum_ps(w2);
    const __m512 g3 = decode_mul1_16_bytesum_ps(w3);
    const __m512 g4 = decode_mul1_16_bytesum_ps(w4);
    const __m512 g5 = decode_mul1_16_bytesum_ps(w5);
    const __m512 g6 = decode_mul1_16_bytesum_ps(w6);
    const __m512 g7 = decode_mul1_16_bytesum_ps(w7);
    for (int t = 0; t < m; ++t) {
      const float* xp = x_pack + static_cast<int64_t>(t) * k_dim + bk * 16;
      const __m512 xv0 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 0));
      const __m512 xv1 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 4));
      const __m512 xv2 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 8));
      const __m512 xv3 = _mm512_broadcast_f32x4(_mm_loadu_ps(xp + 12));
      float* ab = acc_buf + t * 64;
      __m512 a1 = _mm512_loadu_ps(ab + 16);
      __m512 a3 = _mm512_loadu_ps(ab + 48);
      a1 = _mm512_fmadd_ps(g0, xv0, a1);
      a1 = _mm512_fmadd_ps(g1, xv1, a1);
      a1 = _mm512_fmadd_ps(g2, xv2, a1);
      a1 = _mm512_fmadd_ps(g3, xv3, a1);
      a3 = _mm512_fmadd_ps(g4, xv0, a3);
      a3 = _mm512_fmadd_ps(g5, xv1, a3);
      a3 = _mm512_fmadd_ps(g6, xv2, a3);
      a3 = _mm512_fmadd_ps(g7, xv3, a3);
      _mm512_storeu_ps(ab + 16, a1);
      _mm512_storeu_ps(ab + 48, a3);
    }
    tile_ptr += row_stride;
  }

  for (int t = 0; t < m; ++t) {
    const float bias = kExl3Mul1Bias * x_sum[t];
    float* dst = y_out + static_cast<int64_t>(t) * y_stride + y_col_off;
    const float* ab = acc_buf + t * 64;
    reduce4_quarters_store(_mm512_loadu_ps(ab + 0), kExl3Mul1Scale, bias, dst + 0);
    reduce4_quarters_store(_mm512_loadu_ps(ab + 16), kExl3Mul1Scale, bias, dst + 4);
    reduce4_quarters_store(_mm512_loadu_ps(ab + 32), kExl3Mul1Scale, bias, dst + 8);
    reduce4_quarters_store(_mm512_loadu_ps(ab + 48), kExl3Mul1Scale, bias, dst + 12);
  }
}

#if defined(__AVX512BF16__)
static inline __m512i pack_bf16_pair(
    __m512 a, __m512 b, __m512 vcenter, __m512i perm_idx) noexcept {
  const __m512bh packed =
      _mm512_cvtne2ps_pbh(_mm512_sub_ps(b, vcenter), _mm512_sub_ps(a, vcenter));
  return _mm512_permutexvar_epi16(perm_idx, reinterpret_cast<__m512i>(packed));
}

template <int K2>
static inline void gemv_ntile_multi_m_bf16(
    const uint32_t* __restrict__ trellis_base, int kb, int nb, int bn,
    const uint16_t* __restrict__ x_bf16, const float* __restrict__ x_sum, int m,
    float* __restrict__ y_out, int y_stride, int y_col_off) {
  constexpr int WORDS = 4 * K2;
  constexpr int kKTile = 8;
  const int64_t row_stride = static_cast<int64_t>(nb) * WORDS;
  const uint32_t* tile_ptr = trellis_base + static_cast<int64_t>(bn) * WORDS;
  const auto& tbl = get_meta_vec<K2>();

  constexpr __mmask16 tail_mask =
      (WORDS <= 16) ? static_cast<__mmask16>((1u << WORDS) - 1u)
                    : ((WORDS < 32) ? static_cast<__mmask16>((1u << (WORDS - 16)) - 1u)
                                    : static_cast<__mmask16>(0xFFFFu));

  auto load_tile_regs = [](const uint32_t* p, __m512i& r0, __m512i& r1) {
    if constexpr (WORDS < 16) {
      r0 = _mm512_maskz_loadu_epi32(tail_mask, p);
      r1 = _mm512_setzero_si512();
    } else if constexpr (WORDS == 16) {
      r0 = _mm512_loadu_si512(p);
      r1 = _mm512_setzero_si512();
    } else if constexpr (WORDS < 32) {
      r0 = _mm512_loadu_si512(p);
      r1 = _mm512_maskz_loadu_epi32(tail_mask, p + 16);
    } else if constexpr (WORDS == 32) {
      r0 = _mm512_loadu_si512(p);
      r1 = _mm512_loadu_si512(p + 16);
    } else {
      r0 = _mm512_setzero_si512();
      r1 = _mm512_setzero_si512();
    }
  };

  const int k_dim = kb * 16;
  constexpr int kMaxMStack = 64;
  alignas(64) float acc_stack[kMaxMStack * 64];
  thread_local std::vector<float> acc_heap;
  float* acc_buf = acc_stack;
  if (m > kMaxMStack) {
    const size_t need = static_cast<size_t>(m) * 64;
    if (acc_heap.size() < need) acc_heap.resize(need);
    acc_buf = acc_heap.data();
  }
  std::memset(acc_buf, 0, static_cast<size_t>(m) * 64 * sizeof(float));

  alignas(64) uint16_t w_buf[kKTile][2][4][32];
  const __m512 vcenter = _mm512_set1_ps(kExl3Center);
  const __m512i perm_idx = _mm512_set_epi16(
      31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8,
      23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);

  for (int bk0 = 0; bk0 < kb; bk0 += kKTile) {
    const int k_cnt = (bk0 + kKTile <= kb) ? kKTile : (kb - bk0);
    for (int k = 0; k < k_cnt; ++k) {
      if (bk0 + k + 4 < kb) {
        _mm_prefetch(reinterpret_cast<const char*>(tile_ptr + 4 * row_stride), _MM_HINT_T0);
        if constexpr (WORDS * 4 > 64) {
          _mm_prefetch(reinterpret_cast<const char*>(tile_ptr + 4 * row_stride) + 64, _MM_HINT_T0);
        }
      }
      __m512i r0, r1;
      load_tile_regs(tile_ptr, r0, r1);
      __m512i w0, w1, w2, w3, w4, w5, w6, w7;

      decode_half_tile_8x16<K2>(tile_ptr, r0, r1, tbl, 0, w0, w1, w2, w3, w4, w5, w6, w7);
      _mm512_store_si512(w_buf[k][0][0], pack_bf16_pair(decode_mul1_16_bytesum_ps(w0), decode_mul1_16_bytesum_ps(w1), vcenter, perm_idx));
      _mm512_store_si512(w_buf[k][1][0], pack_bf16_pair(decode_mul1_16_bytesum_ps(w2), decode_mul1_16_bytesum_ps(w3), vcenter, perm_idx));
      _mm512_store_si512(w_buf[k][0][2], pack_bf16_pair(decode_mul1_16_bytesum_ps(w4), decode_mul1_16_bytesum_ps(w5), vcenter, perm_idx));
      _mm512_store_si512(w_buf[k][1][2], pack_bf16_pair(decode_mul1_16_bytesum_ps(w6), decode_mul1_16_bytesum_ps(w7), vcenter, perm_idx));

      decode_half_tile_8x16<K2>(tile_ptr, r0, r1, tbl, 16, w0, w1, w2, w3, w4, w5, w6, w7);
      _mm512_store_si512(w_buf[k][0][1], pack_bf16_pair(decode_mul1_16_bytesum_ps(w0), decode_mul1_16_bytesum_ps(w1), vcenter, perm_idx));
      _mm512_store_si512(w_buf[k][1][1], pack_bf16_pair(decode_mul1_16_bytesum_ps(w2), decode_mul1_16_bytesum_ps(w3), vcenter, perm_idx));
      _mm512_store_si512(w_buf[k][0][3], pack_bf16_pair(decode_mul1_16_bytesum_ps(w4), decode_mul1_16_bytesum_ps(w5), vcenter, perm_idx));
      _mm512_store_si512(w_buf[k][1][3], pack_bf16_pair(decode_mul1_16_bytesum_ps(w6), decode_mul1_16_bytesum_ps(w7), vcenter, perm_idx));

      tile_ptr += row_stride;
    }

    int t = 0;
    for (; t + 3 < m; t += 4) {
      float* ab0 = acc_buf + (t + 0) * 64;
      float* ab1 = acc_buf + (t + 1) * 64;
      float* ab2 = acc_buf + (t + 2) * 64;
      float* ab3 = acc_buf + (t + 3) * 64;
      __m512 c00 = _mm512_loadu_ps(ab0 + 0), c01 = _mm512_loadu_ps(ab0 + 16), c02 = _mm512_loadu_ps(ab0 + 32), c03 = _mm512_loadu_ps(ab0 + 48);
      __m512 c10 = _mm512_loadu_ps(ab1 + 0), c11 = _mm512_loadu_ps(ab1 + 16), c12 = _mm512_loadu_ps(ab1 + 32), c13 = _mm512_loadu_ps(ab1 + 48);
      __m512 c20 = _mm512_loadu_ps(ab2 + 0), c21 = _mm512_loadu_ps(ab2 + 16), c22 = _mm512_loadu_ps(ab2 + 32), c23 = _mm512_loadu_ps(ab2 + 48);
      __m512 c30 = _mm512_loadu_ps(ab3 + 0), c31 = _mm512_loadu_ps(ab3 + 16), c32 = _mm512_loadu_ps(ab3 + 32), c33 = _mm512_loadu_ps(ab3 + 48);

      const uint16_t* xp0 = x_bf16 + static_cast<int64_t>(t + 0) * k_dim + bk0 * 16;
      const uint16_t* xp1 = x_bf16 + static_cast<int64_t>(t + 1) * k_dim + bk0 * 16;
      const uint16_t* xp2 = x_bf16 + static_cast<int64_t>(t + 2) * k_dim + bk0 * 16;
      const uint16_t* xp3 = x_bf16 + static_cast<int64_t>(t + 3) * k_dim + bk0 * 16;

      for (int k = 0; k < k_cnt; ++k) {
        for (int p = 0; p < 2; ++p) {
          const __m512bh w0 = reinterpret_cast<__m512bh>(_mm512_load_si512(w_buf[k][p][0]));
          const __m512bh w1 = reinterpret_cast<__m512bh>(_mm512_load_si512(w_buf[k][p][1]));
          const __m512bh w2 = reinterpret_cast<__m512bh>(_mm512_load_si512(w_buf[k][p][2]));
          const __m512bh w3 = reinterpret_cast<__m512bh>(_mm512_load_si512(w_buf[k][p][3]));
          const __m512bh x0 = reinterpret_cast<__m512bh>(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp0 + k * 16 + p * 8))));
          c00 = _mm512_dpbf16_ps(c00, w0, x0); c01 = _mm512_dpbf16_ps(c01, w1, x0);
          c02 = _mm512_dpbf16_ps(c02, w2, x0); c03 = _mm512_dpbf16_ps(c03, w3, x0);
          const __m512bh x1 = reinterpret_cast<__m512bh>(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp1 + k * 16 + p * 8))));
          c10 = _mm512_dpbf16_ps(c10, w0, x1); c11 = _mm512_dpbf16_ps(c11, w1, x1);
          c12 = _mm512_dpbf16_ps(c12, w2, x1); c13 = _mm512_dpbf16_ps(c13, w3, x1);
          const __m512bh x2 = reinterpret_cast<__m512bh>(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp2 + k * 16 + p * 8))));
          c20 = _mm512_dpbf16_ps(c20, w0, x2); c21 = _mm512_dpbf16_ps(c21, w1, x2);
          c22 = _mm512_dpbf16_ps(c22, w2, x2); c23 = _mm512_dpbf16_ps(c23, w3, x2);
          const __m512bh x3 = reinterpret_cast<__m512bh>(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp3 + k * 16 + p * 8))));
          c30 = _mm512_dpbf16_ps(c30, w0, x3); c31 = _mm512_dpbf16_ps(c31, w1, x3);
          c32 = _mm512_dpbf16_ps(c32, w2, x3); c33 = _mm512_dpbf16_ps(c33, w3, x3);
        }
      }
      _mm512_storeu_ps(ab0 + 0, c00); _mm512_storeu_ps(ab0 + 16, c01); _mm512_storeu_ps(ab0 + 32, c02); _mm512_storeu_ps(ab0 + 48, c03);
      _mm512_storeu_ps(ab1 + 0, c10); _mm512_storeu_ps(ab1 + 16, c11); _mm512_storeu_ps(ab1 + 32, c12); _mm512_storeu_ps(ab1 + 48, c13);
      _mm512_storeu_ps(ab2 + 0, c20); _mm512_storeu_ps(ab2 + 16, c21); _mm512_storeu_ps(ab2 + 32, c22); _mm512_storeu_ps(ab2 + 48, c23);
      _mm512_storeu_ps(ab3 + 0, c30); _mm512_storeu_ps(ab3 + 16, c31); _mm512_storeu_ps(ab3 + 32, c32); _mm512_storeu_ps(ab3 + 48, c33);
    }

    for (; t < m; ++t) {
      float* ab = acc_buf + t * 64;
      __m512 c0 = _mm512_loadu_ps(ab + 0), c1 = _mm512_loadu_ps(ab + 16), c2 = _mm512_loadu_ps(ab + 32), c3 = _mm512_loadu_ps(ab + 48);
      const uint16_t* xp = x_bf16 + static_cast<int64_t>(t) * k_dim + bk0 * 16;
      for (int k = 0; k < k_cnt; ++k) {
        for (int p = 0; p < 2; ++p) {
          const __m512bh x0 = reinterpret_cast<__m512bh>(_mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(xp + k * 16 + p * 8))));
          c0 = _mm512_dpbf16_ps(c0, reinterpret_cast<__m512bh>(_mm512_load_si512(w_buf[k][p][0])), x0);
          c1 = _mm512_dpbf16_ps(c1, reinterpret_cast<__m512bh>(_mm512_load_si512(w_buf[k][p][1])), x0);
          c2 = _mm512_dpbf16_ps(c2, reinterpret_cast<__m512bh>(_mm512_load_si512(w_buf[k][p][2])), x0);
          c3 = _mm512_dpbf16_ps(c3, reinterpret_cast<__m512bh>(_mm512_load_si512(w_buf[k][p][3])), x0);
        }
      }
      _mm512_storeu_ps(ab + 0, c0); _mm512_storeu_ps(ab + 16, c1); _mm512_storeu_ps(ab + 32, c2); _mm512_storeu_ps(ab + 48, c3);
    }
  }

  for (int t = 0; t < m; ++t) {
    const float bias = kExl3CenteredBias * x_sum[t];
    float* dst = y_out + static_cast<int64_t>(t) * y_stride + y_col_off;
    const float* ab = acc_buf + t * 64;
    reduce4_quarters_store(_mm512_loadu_ps(ab + 0), kExl3Mul1Scale, bias, dst + 0);
    reduce4_quarters_store(_mm512_loadu_ps(ab + 16), kExl3Mul1Scale, bias, dst + 4);
    reduce4_quarters_store(_mm512_loadu_ps(ab + 32), kExl3Mul1Scale, bias, dst + 8);
    reduce4_quarters_store(_mm512_loadu_ps(ab + 48), kExl3Mul1Scale, bias, dst + 12);
  }
}

static inline float pack_and_sum_bf16(
    const float* __restrict__ src_rot, uint16_t* __restrict__ out_bf16, int D) noexcept {
  __m512 vsum = _mm512_setzero_ps();
  for (int i = 0; i < D; i += 16) {
    const __m512 v = _mm512_loadu_ps(src_rot + i);
    vsum = _mm512_add_ps(vsum, v);
    const __m256bh bh = _mm512_cvtneps_pbh(v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_bf16 + i), reinterpret_cast<__m256i>(bh));
  }
  return _mm512_reduce_add_ps(vsum);
}

static inline float prep_input_rot_pack_bf16(
    const uint16_t* __restrict__ x_fp16, const uint16_t* __restrict__ suh_fp16,
    float* __restrict__ tmp_rot, uint16_t* __restrict__ out_bf16, int D) noexcept {
  for (int i = 0; i < D; i += 16) {
    __m512 xv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_fp16 + i)));
    __m512 sv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(suh_fp16 + i)));
    _mm512_storeu_ps(tmp_rot + i, _mm512_mul_ps(xv, sv));
  }
  for (int blk = 0; blk < D; blk += 128) {
    fwht128_avx512_inplace(tmp_rot + blk);
  }
  return pack_and_sum_bf16(tmp_rot, out_bf16, D);
}
#endif

static inline float pack_and_sum_fp32(
    const float* __restrict__ src_rot, float* __restrict__ out_pack, int D) noexcept {
  const __m512i idx = _mm512_set_epi32(15, 13, 11, 9, 14, 12, 10, 8, 7, 5, 3, 1, 6, 4, 2, 0);
  __m512 vsum = _mm512_setzero_ps();
  for (int i = 0; i < D; i += 16) {
    __m512 v = _mm512_loadu_ps(src_rot + i);
    vsum = _mm512_add_ps(vsum, v);
    _mm512_storeu_ps(out_pack + i, _mm512_permutexvar_ps(idx, v));
  }
  return _mm512_reduce_add_ps(vsum);
}

static inline float prep_input_rot_pack(
    const uint16_t* __restrict__ x_fp16, const uint16_t* __restrict__ suh_fp16,
    float* __restrict__ tmp_rot, float* __restrict__ out_pack, int D) noexcept {
  for (int i = 0; i < D; i += 16) {
    __m512 xv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_fp16 + i)));
    __m512 sv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(suh_fp16 + i)));
    _mm512_storeu_ps(tmp_rot + i, _mm512_mul_ps(xv, sv));
  }
  for (int blk = 0; blk < D; blk += 128) {
    fwht128_avx512_inplace(tmp_rot + blk);
  }
  return pack_and_sum_fp32(tmp_rot, out_pack, D);
}

template <int K2>
static void run_w13_slice_k2(ColdMoeJob& job, int tid, int n_threads) {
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

#if defined(__AVX512BF16__)
    if (use_bf16_for_m(g.m)) {
      gemv_ntile_multi_m_bf16<K2>(
          tr, kb_w13, nb_w13, bn, reinterpret_cast<const uint16_t*>(xp), xs, g.m, dst,
          job.inter_local, bn * 16);
    } else
#endif
    {
      gemv_ntile_multi_m<K2>(
          tr, kb_w13, nb_w13, bn, xp, xs, g.m, dst, job.inter_local, bn * 16);
    }
  }
}

static void run_prep_slice_avx512(ColdMoeJob& job, int tid, int n_threads) {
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
#if defined(__AVX512BF16__)
        if (use_bf16_for_m(g.m)) {
          uint16_t* dst_bf16 =
              reinterpret_cast<uint16_t*>(
                  job.x_pack_buf.data() + g.xrot_off + static_cast<int64_t>(p) * g.m * H) +
              static_cast<int64_t>(t) * H;
          job.x_sum_buf[static_cast<size_t>(g.tok_off * sp + p * g.m + t)] =
              prep_input_rot_pack_bf16(
                  x_row, w13_suh + static_cast<int64_t>(p) * H, tmp_rot.data(), dst_bf16, H);
        } else
#endif
        {
          float* dst_pack =
              job.x_pack_buf.data() + g.xrot_off + static_cast<int64_t>(p * g.m + t) * H;
          job.x_sum_buf[static_cast<size_t>(g.tok_off * sp + p * g.m + t)] =
              prep_input_rot_pack(
                  x_row, w13_suh + static_cast<int64_t>(p) * H, tmp_rot.data(), dst_pack, H);
        }
      }
    }
  }
}

static void dispatch_w13_avx512(ColdMoeJob& job, int tid, int n_threads) {
  switch (job.K2) {
    case 2: run_w13_slice_k2<2>(job, tid, n_threads); break;
    case 3: run_w13_slice_k2<3>(job, tid, n_threads); break;
    case 4: run_w13_slice_k2<4>(job, tid, n_threads); break;
    case 5: run_w13_slice_k2<5>(job, tid, n_threads); break;
    case 6: run_w13_slice_k2<6>(job, tid, n_threads); break;
    case 7: run_w13_slice_k2<7>(job, tid, n_threads); break;
    case 8: run_w13_slice_k2<8>(job, tid, n_threads); break;
    case 10: run_w13_slice_k2<10>(job, tid, n_threads); break;
    case 12: run_w13_slice_k2<12>(job, tid, n_threads); break;
    default: break;
  }
}

static void run_w13_epilogue_slice_avx512(ColdMoeJob& job, int tid, int n_threads) {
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
        fwht128_avx512_inplace(g_vec + blk);
        fwht128_avx512_inplace(u_vec + blk);
      }

      const float rw = job.rws[static_cast<size_t>(g.tok_off + t)];
      for (int i = i_start; i < i_end; i += 16) {
        __m512 gv = _mm512_mul_ps(
            _mm512_loadu_ps(g_vec + i),
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w13_svh + i))));
        __m512 uv = _mm512_mul_ps(
            _mm512_loadu_ps(u_vec + i),
            _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w13_svh + inter + i))));
        __m512 su = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2_suh + i)));

        alignas(64) float ga[16], ua[16], sua[16], oa[16];
        _mm512_store_ps(ga, gv);
        _mm512_store_ps(ua, uv);
        _mm512_store_ps(sua, su);
        for (int j = 0; j < 16; ++j) {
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
        _mm512_storeu_ps(tmp_inter.data() + (i - i_start), _mm512_load_ps(oa));
      }

      for (int blk = 0; blk < active_inter; blk += 128) {
        fwht128_avx512_inplace(tmp_inter.data() + blk);
      }
#if defined(__AVX512BF16__)
      if (use_bf16_for_m(g.m)) {
        uint16_t* ip_bf16 =
            reinterpret_cast<uint16_t*>(job.inter_pack_buf.data() + g.inter_off) +
            static_cast<int64_t>(t) * active_inter;
        job.inter_sum_buf[static_cast<size_t>(g.tok_off + t)] =
            pack_and_sum_bf16(tmp_inter.data(), ip_bf16, active_inter);
      } else
#endif
      {
        float* ip = job.inter_pack_buf.data() + g.inter_off + static_cast<int64_t>(t) * active_inter;
        job.inter_sum_buf[static_cast<size_t>(g.tok_off + t)] =
            pack_and_sum_fp32(tmp_inter.data(), ip, active_inter);
      }
    }
  }
}

template <int K2>
static void run_w2_slice_k2(ColdMoeJob& job, int tid, int n_threads) {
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
#if defined(__AVX512BF16__)
      if (use_bf16_for_m(g.m)) {
        const uint16_t* ip_bf16 = reinterpret_cast<const uint16_t*>(ip);
        for (int sub = 0; sub < 8; ++sub) {
          gemv_ntile_multi_m_bf16<K2>(
              w2_tr, active_kb, nb_w2, bn_base + sub, ip_bf16, isum, g.m,
              y_blk.data(), 128, sub * 16);
        }
      } else
#endif
      {
        for (int sub = 0; sub < 8; ++sub) {
          gemv_ntile_multi_m<K2>(
              w2_tr, active_kb, nb_w2, bn_base + sub, ip, isum, g.m,
              y_blk.data(), 128, sub * 16);
        }
      }

      const uint16_t* svh_blk = w2_svh + blk * 128;
      for (int t = 0; t < g.m; ++t) {
        float* yb = y_blk.data() + static_cast<int64_t>(t) * 128;
        fwht128_avx512_inplace(yb);
        float* out_row =
            job.out_fp32 +
            static_cast<int64_t>(job.toks[static_cast<size_t>(g.tok_off + t)]) * job.hidden_size +
            blk * 128;
        for (int i = 0; i < 128; i += 16) {
          __m512 yv = _mm512_loadu_ps(yb + i);
          __m512 sv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(svh_blk + i)));
          __m512 ov = _mm512_loadu_ps(out_row + i);
          _mm512_storeu_ps(out_row + i, _mm512_fmadd_ps(yv, sv, ov));
        }
      }
    }
  }
}

static void dispatch_w2_avx512(ColdMoeJob& job, int tid, int n_threads) {
  switch (job.K2) {
    case 2: run_w2_slice_k2<2>(job, tid, n_threads); break;
    case 3: run_w2_slice_k2<3>(job, tid, n_threads); break;
    case 4: run_w2_slice_k2<4>(job, tid, n_threads); break;
    case 5: run_w2_slice_k2<5>(job, tid, n_threads); break;
    case 6: run_w2_slice_k2<6>(job, tid, n_threads); break;
    case 7: run_w2_slice_k2<7>(job, tid, n_threads); break;
    case 8: run_w2_slice_k2<8>(job, tid, n_threads); break;
    case 10: run_w2_slice_k2<10>(job, tid, n_threads); break;
    case 12: run_w2_slice_k2<12>(job, tid, n_threads); break;
    default: break;
  }
}

}  // namespace

const CpuKernelOps* get_avx512_bf16_ops() noexcept {
  static constexpr CpuKernelOps kOps = {
      &run_prep_slice_avx512,
      &dispatch_w13_avx512,
      &run_w13_epilogue_slice_avx512,
      &dispatch_w2_avx512,
      true,
      1,
  };
  return &kOps;
}

}  // namespace onecat::exl3_cpu
