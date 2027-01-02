// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Per-Rank EXL3 Host Cold-Expert Worker Pool + Portable Scalar
// Fallback + Runtime AVX-512F/VNNI/VBMI2/BF16 Dispatch.
// STRICT HYGIENE: Zero Torch / Python / getenv / global singletons.

#include "kernels/moe/moe_exl3_common.cuh"
#include "onecat/ops_moe_exl3.h"
#include "runtime/exl3_cpu_internal.hpp"
#include "runtime/internal.hpp"

#include <pthread.h>
#include <sched.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace onecat::exl3_cpu {
namespace {

static inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

static inline float fp16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t frac = h & 0x03FFu;
  uint32_t out_bits = 0;
  if (exp == 0) {
    if (frac == 0) {
      out_bits = sign;
    } else {
      uint32_t e = 127 - 14;
      uint32_t f = frac;
      while ((f & 0x0400u) == 0) {
        f <<= 1;
        --e;
      }
      f &= 0x03FFu;
      out_bits = sign | (e << 23) | (f << 13);
    }
  } else if (exp == 31) {
    out_bits = sign | 0x7F800000u | (frac << 13);
  } else {
    out_bits = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float res = 0.0f;
  std::memcpy(&res, &out_bits, sizeof(res));
  return res;
}

static inline uint32_t funnelshift_r_u32(uint32_t lo, uint32_t hi, uint32_t s) noexcept {
  const uint64_t comb = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
  return static_cast<uint32_t>(comb >> (s & 31u));
}

template <int WORDS>
static inline int dq_wrap_idx_scalar(int i) noexcept {
  return i >= WORDS ? i - WORDS : i;
}

static inline float decode_mul1_scalar_bytesum(uint32_t w) noexcept {
  const uint32_t x = (w & 0xFFFFu) * 0x83DCD12Du;
  const uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) +
                        ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
  return static_cast<float>(bsum);
}

static inline void fwht128_scalar_inplace(float* p) noexcept {
  for (int len = 1; len < 128; len <<= 1) {
    for (int i = 0; i < 128; i += (len << 1)) {
      for (int j = 0; j < len; ++j) {
        const float u = p[i + j];
        const float v = p[i + j + len];
        p[i + j] = u + v;
        p[i + j + len] = u - v;
      }
    }
  }
  for (int i = 0; i < 128; ++i) {
    p[i] *= kExl3InvSqrt128;
  }
}

template <int K2>
static inline void decode_lane_8_scalar(const uint32_t* ptr, int lane_id, uint32_t out_w[8]) noexcept {
  constexpr int BITS = K2 >> 1;
  constexpr bool HALF_K = (K2 & 1) != 0;
  const int t_offset = lane_id << 3;

  if constexpr (HALF_K && BITS == 1) {
    const int e7 = ((t_offset >> 1) + 4) * 3 + 128 * 3;
    const int hi7 = dq_wrap_idx_scalar<12>((e7 - 1) >> 5);
    const int lo7 = hi7 ? (hi7 - 1) : 11;
    const uint32_t s0 = static_cast<uint32_t>((-e7) & 31);
    const uint32_t a = ptr[lo7];
    const uint32_t b = ptr[hi7];
    const uint32_t hi = a >> s0;
    const uint32_t t7 = funnelshift_r_u32(b, a, s0);
    const uint32_t t3 = funnelshift_r_u32(t7, hi, 6);
    out_w[7] = t7 & 0xFFFFu;
    out_w[6] = (t7 >> 2) & 0xFFFFu;
    out_w[5] = (t7 >> 3) & 0xFFFFu;
    out_w[4] = (t7 >> 5) & 0xFFFFu;
    out_w[3] = t3 & 0xFFFFu;
    out_w[2] = (t3 >> 2) & 0xFFFFu;
    out_w[1] = (t3 >> 3) & 0xFFFFu;
    out_w[0] = (t3 >> 5) & 0xFFFFu;
  } else if constexpr (HALF_K && BITS == 2) {
    const int e7 = ((t_offset >> 1) + 4) * 5 + 128 * 5;
    const int hi7 = dq_wrap_idx_scalar<20>((e7 - 1) >> 5);
    const int lo7 = hi7 ? (hi7 - 1) : 19;
    const uint32_t s0 = static_cast<uint32_t>((-e7) & 31);
    const uint32_t a = ptr[lo7];
    const uint32_t b = ptr[hi7];
    const uint32_t hi = a >> s0;
    const uint32_t t7 = funnelshift_r_u32(b, a, s0);
    const uint32_t t3 = funnelshift_r_u32(t7, hi, 10);
    out_w[7] = t7 & 0xFFFFu;
    out_w[6] = (t7 >> 3) & 0xFFFFu;
    out_w[5] = (t7 >> 5) & 0xFFFFu;
    out_w[4] = (t7 >> 8) & 0xFFFFu;
    out_w[3] = t3 & 0xFFFFu;
    out_w[2] = (t3 >> 3) & 0xFFFFu;
    out_w[1] = (t3 >> 5) & 0xFFFFu;
    out_w[0] = (t3 >> 8) & 0xFFFFu;
  } else if constexpr (HALF_K && BITS == 3) {
    const int e7 = ((t_offset >> 1) + 4) * 7 + 128 * 7;
    const int e3 = e7 - 14;
    const int lo7 = dq_wrap_idx_scalar<28>((e7 - 27) >> 5);
    const int hi7 = dq_wrap_idx_scalar<28>((e7 - 1) >> 5);
    const uint32_t s7 = static_cast<uint32_t>((-e7) & 31);
    const int lo3 = dq_wrap_idx_scalar<28>((e3 - 27) >> 5);
    const int hi3 = dq_wrap_idx_scalar<28>((e3 - 1) >> 5);
    const uint32_t s3 = static_cast<uint32_t>((-e3) & 31);
    const uint32_t t7 = funnelshift_r_u32(ptr[hi7], ptr[lo7], s7);
    const uint32_t t3 = funnelshift_r_u32(ptr[hi3], ptr[lo3], s3);
    out_w[7] = t7 & 0xFFFFu;
    out_w[6] = (t7 >> 4) & 0xFFFFu;
    out_w[5] = (t7 >> 7) & 0xFFFFu;
    out_w[4] = (t7 >> 11) & 0xFFFFu;
    out_w[3] = t3 & 0xFFFFu;
    out_w[2] = (t3 >> 4) & 0xFFFFu;
    out_w[1] = (t3 >> 7) & 0xFFFFu;
    out_w[0] = (t3 >> 11) & 0xFFFFu;
  } else if constexpr (!HALF_K && BITS == 1) {
    const int i1 = t_offset >> 5;
    const int i0 = (i1 + 7) & 7;
    const uint32_t b = funnelshift_r_u32(ptr[i1], ptr[i0], static_cast<uint32_t>((~t_offset) & 24));
    for (int j = 0; j < 8; ++j) out_w[7 - j] = (b >> j) & 0xFFFFu;
  } else if constexpr (!HALF_K && BITS == 2) {
    const int i1 = t_offset >> 4;
    const int i0 = (i1 + 15) & 15;
    const uint32_t b = funnelshift_r_u32(ptr[i1], ptr[i0], static_cast<uint32_t>(((~t_offset) & 8) << 1));
    for (int j = 0; j < 8; ++j) out_w[7 - j] = (b >> (2 * j)) & 0xFFFFu;
  } else if constexpr (!HALF_K && BITS == 3) {
    const int b1 = (t_offset + 257) * 3;
    const int i0 = dq_wrap_idx_scalar<24>((b1 - 16) >> 5);
    const int i1 = dq_wrap_idx_scalar<24>((b1 + 20) >> 5);
    const uint32_t s0 = static_cast<uint32_t>((-(b1 + 21)) & 31);
    const uint32_t a = ptr[i0];
    const uint32_t b = ptr[i1];
    const uint32_t hi = a >> s0;
    const uint32_t t7 = funnelshift_r_u32(b, a, s0);
    const uint32_t t3 = funnelshift_r_u32(t7, hi, 12);
    out_w[7] = t7 & 0xFFFFu;
    out_w[6] = (t7 >> 3) & 0xFFFFu;
    out_w[5] = (t7 >> 6) & 0xFFFFu;
    out_w[4] = (t7 >> 9) & 0xFFFFu;
    out_w[3] = t3 & 0xFFFFu;
    out_w[2] = (t3 >> 3) & 0xFFFFu;
    out_w[1] = (t3 >> 6) & 0xFFFFu;
    out_w[0] = (t3 >> 9) & 0xFFFFu;
  } else if constexpr (!HALF_K && BITS == 4) {
    const int i1 = lane_id;
    const int i0 = (lane_id + 31) & 31;
    const uint32_t b = ptr[i1];
    const uint32_t s = funnelshift_r_u32(b, ptr[i0], 20);
    out_w[7] = b & 0xFFFFu;
    out_w[6] = (b >> 4) & 0xFFFFu;
    out_w[5] = (b >> 8) & 0xFFFFu;
    out_w[4] = (b >> 12) & 0xFFFFu;
    out_w[3] = (b >> 16) & 0xFFFFu;
    out_w[2] = s & 0xFFFFu;
    out_w[1] = (s >> 4) & 0xFFFFu;
    out_w[0] = (s >> 8) & 0xFFFFu;
  } else if constexpr (!HALF_K && BITS == 5) {
    const int idx2 = ((40 * lane_id + 1319) >> 5) - 40;
    const int idx1 = idx2 - 1;
    const int idx0 = idx1 ? (idx1 - 1) : 39;
    const uint32_t sh = static_cast<uint32_t>((24 - (lane_id << 3)) & 31);
    const uint32_t lo = funnelshift_r_u32(ptr[idx2], ptr[idx1], sh);
    const uint32_t mid = funnelshift_r_u32(ptr[idx1], ptr[idx0], sh);
    const uint32_t m0 = funnelshift_r_u32(lo, mid, 20);
    out_w[7] = lo & 0xFFFFu;
    out_w[6] = (lo >> 5) & 0xFFFFu;
    out_w[5] = (lo >> 10) & 0xFFFFu;
    out_w[4] = (lo >> 15) & 0xFFFFu;
    out_w[3] = m0 & 0xFFFFu;
    out_w[2] = (m0 >> 5) & 0xFFFFu;
    out_w[1] = (m0 >> 10) & 0xFFFFu;
    out_w[0] = (m0 >> 15) & 0xFFFFu;
  } else if constexpr (!HALF_K && BITS == 6) {
    const int idx2 = ((48 * lane_id + 1583) >> 5) - 48;
    const int idx1 = idx2 - 1;
    const int idx0 = idx1 ? (idx1 - 1) : 47;
    const uint32_t sh = (lane_id & 1) ? 0u : 16u;
    const uint32_t lo = funnelshift_r_u32(ptr[idx2], ptr[idx1], sh);
    const uint32_t mid = funnelshift_r_u32(ptr[idx1], ptr[idx0], sh);
    const uint32_t m0 = funnelshift_r_u32(lo, mid, 18);
    out_w[7] = lo & 0xFFFFu;
    out_w[6] = (lo >> 6) & 0xFFFFu;
    out_w[5] = (lo >> 12) & 0xFFFFu;
    out_w[4] = m0 & 0xFFFFu;
    out_w[3] = (m0 >> 6) & 0xFFFFu;
    out_w[2] = (m0 >> 12) & 0xFFFFu;
    out_w[1] = (mid >> 4) & 0xFFFFu;
    out_w[0] = (mid >> 10) & 0xFFFFu;
  }
}

template <int K2>
static void gemv_ntile_scalar(
    const uint32_t* trellis_base, int kb, int nb, int bn,
    const float* x_nat, const float* x_sum, int m,
    float* y_out, int y_stride, int y_col_off) {
  constexpr int WORDS = 4 * K2;
  const int64_t row_stride = static_cast<int64_t>(nb) * WORDS;
  const uint32_t* tile_ptr = trellis_base + static_cast<int64_t>(bn) * WORDS;
  const int k_dim = kb * 16;

  std::vector<float> acc(static_cast<size_t>(m) * 16, 0.0f);
  float tile_w[16][16];

  for (int bk = 0; bk < kb; ++bk) {
    for (int lane = 0; lane < 32; ++lane) {
      uint32_t w[8];
      decode_lane_8_scalar<K2>(tile_ptr, lane, w);
      const int col0 = lane >> 2;
      const int col1 = col0 + 8;
      const int row_base = (lane & 3) << 1;
      tile_w[row_base + 0][col0] = decode_mul1_scalar_bytesum(w[0]);
      tile_w[row_base + 1][col0] = decode_mul1_scalar_bytesum(w[1]);
      tile_w[row_base + 8][col0] = decode_mul1_scalar_bytesum(w[2]);
      tile_w[row_base + 9][col0] = decode_mul1_scalar_bytesum(w[3]);
      tile_w[row_base + 0][col1] = decode_mul1_scalar_bytesum(w[4]);
      tile_w[row_base + 1][col1] = decode_mul1_scalar_bytesum(w[5]);
      tile_w[row_base + 8][col1] = decode_mul1_scalar_bytesum(w[6]);
      tile_w[row_base + 9][col1] = decode_mul1_scalar_bytesum(w[7]);
    }
    for (int t = 0; t < m; ++t) {
      const float* xp = x_nat + static_cast<int64_t>(t) * k_dim + bk * 16;
      float* a = acc.data() + static_cast<size_t>(t) * 16;
      for (int r = 0; r < 16; ++r) {
        const float xv = xp[r];
        for (int c = 0; c < 16; ++c) {
          a[c] += tile_w[r][c] * xv;
        }
      }
    }
    tile_ptr += row_stride;
  }

  for (int t = 0; t < m; ++t) {
    const float bias = kExl3Mul1Bias * x_sum[t];
    float* dst = y_out + static_cast<int64_t>(t) * y_stride + y_col_off;
    const float* a = acc.data() + static_cast<size_t>(t) * 16;
    for (int c = 0; c < 16; ++c) {
      dst[c] = a[c] * kExl3Mul1Scale + bias;
    }
  }
}

static void run_prep_slice_scalar(ColdMoeJob& job, int tid, int n_threads) {
  const int n_groups = static_cast<int>(job.groups.size());
  const int H = job.hidden_size;
  const int sp = job.num_suh_projs;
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
        const uint16_t* suh_row = w13_suh + static_cast<int64_t>(p) * H;
        float* dst = job.x_pack_buf.data() + g.xrot_off + static_cast<int64_t>(p * g.m + t) * H;
        for (int i = 0; i < H; ++i) {
          dst[i] = fp16_bits_to_f32(x_row[i]) * fp16_bits_to_f32(suh_row[i]);
        }
        for (int blk = 0; blk < H; blk += 128) {
          fwht128_scalar_inplace(dst + blk);
        }
        float s = 0.0f;
        for (int i = 0; i < H; ++i) s += dst[i];
        job.x_sum_buf[static_cast<size_t>(g.tok_off * sp + p * g.m + t)] = s;
      }
    }
  }
}

template <int K2>
static void run_w13_slice_scalar_k2(ColdMoeJob& job, int tid, int n_threads) {
  const int kb_w13 = job.hidden_size / 16;
  const int nb_w13 = job.inter_local / 16;
  const int64_t w1_words = static_cast<int64_t>(kb_w13) * nb_w13 * (4 * K2);
  const int n_groups = static_cast<int>(job.groups.size());
  const int total_tasks = job.total_w13_tasks;
  if (total_tasks <= 0) return;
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
    const int local_task = task - g.w13_task_off;
    const int proj = local_task / active_nb;
    const int bn = g.blk_start * 8 + (local_task % active_nb);
    const uint8_t* slab = job.cold_packed + static_cast<int64_t>(g.cold_idx) * job.slab_bytes;
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(slab + job.off0) + (proj ? w1_words : 0);
    const int x_proj = (job.num_suh_projs == 1) ? 0 : proj;
    const float* xp = job.x_pack_buf.data() + g.xrot_off + static_cast<int64_t>(x_proj) * g.m * job.hidden_size;
    const float* xs = job.x_sum_buf.data() + (g.tok_off * job.num_suh_projs) + x_proj * g.m;
    float* dst = job.gu_buf.data() + g.gu_off + static_cast<int64_t>(proj) * g.m * job.inter_local;
    gemv_ntile_scalar<K2>(tr, kb_w13, nb_w13, bn, xp, xs, g.m, dst, job.inter_local, bn * 16);
  }
}

static void dispatch_w13_scalar(ColdMoeJob& job, int tid, int n_threads) {
  switch (job.K2) {
    case 2: run_w13_slice_scalar_k2<2>(job, tid, n_threads); break;
    case 3: run_w13_slice_scalar_k2<3>(job, tid, n_threads); break;
    case 4: run_w13_slice_scalar_k2<4>(job, tid, n_threads); break;
    case 5: run_w13_slice_scalar_k2<5>(job, tid, n_threads); break;
    case 6: run_w13_slice_scalar_k2<6>(job, tid, n_threads); break;
    case 7: run_w13_slice_scalar_k2<7>(job, tid, n_threads); break;
    case 8: run_w13_slice_scalar_k2<8>(job, tid, n_threads); break;
    case 10: run_w13_slice_scalar_k2<10>(job, tid, n_threads); break;
    case 12: run_w13_slice_scalar_k2<12>(job, tid, n_threads); break;
    default: break;
  }
}

static void run_w13_epilogue_slice_scalar(ColdMoeJob& job, int tid, int n_threads) {
  const int n_groups = static_cast<int>(job.groups.size());
  const int inter = job.inter_local;
  const float lim = job.swiglu_limit;
  int flat_idx = 0;

  for (int g_idx = 0; g_idx < n_groups; ++g_idx) {
    const ExpertGroup& g = job.groups[static_cast<size_t>(g_idx)];
    const int col0 = g.blk_start * 128;
    const int active_inter = (g.blk_end - g.blk_start) * 128;
    if (active_inter <= 0) continue;
    const uint8_t* slab = job.cold_packed + static_cast<int64_t>(g.cold_idx) * job.slab_bytes;
    const uint16_t* w13_svh = reinterpret_cast<const uint16_t*>(slab + job.off3);
    const uint16_t* w2_suh = reinterpret_cast<const uint16_t*>(slab + job.off4);

    for (int t = 0; t < g.m; ++t, ++flat_idx) {
      if ((flat_idx % n_threads) != tid) continue;
      float* g_vec = job.gu_buf.data() + g.gu_off + static_cast<int64_t>(t) * inter;
      float* u_vec = job.gu_buf.data() + g.gu_off + static_cast<int64_t>(g.m + t) * inter;
      for (int blk = col0; blk < col0 + active_inter; blk += 128) {
        fwht128_scalar_inplace(g_vec + blk);
        fwht128_scalar_inplace(u_vec + blk);
      }
      const float rw = job.rws[static_cast<size_t>(g.tok_off + t)];
      float* ip = job.inter_pack_buf.data() + g.inter_off + static_cast<int64_t>(t) * active_inter;
      for (int j = 0; j < active_inter; ++j) {
        const int i = col0 + j;
        float gf = g_vec[i] * fp16_bits_to_f32(w13_svh[i]);
        float uf = u_vec[i] * fp16_bits_to_f32(w13_svh[inter + i]);
        if (lim > 0.0f) {
          if (gf > lim) gf = lim;
          if (uf > lim) uf = lim;
          if (uf < -lim) uf = -lim;
        }
        const float silu_g = gf / (1.0f + std::exp(-gf));
        ip[j] = silu_g * uf * rw * fp16_bits_to_f32(w2_suh[i]);
      }
      for (int blk = 0; blk < active_inter; blk += 128) {
        fwht128_scalar_inplace(ip + blk);
      }
      float s = 0.0f;
      for (int j = 0; j < active_inter; ++j) s += ip[j];
      job.inter_sum_buf[static_cast<size_t>(g.tok_off + t)] = s;
    }
  }
}

template <int K2>
static void run_w2_slice_scalar_k2(ColdMoeJob& job, int tid, int n_threads) {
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
    const uint32_t* w2_tr =
        reinterpret_cast<const uint32_t*>(slab + job.off1) +
        static_cast<int64_t>(g.blk_start * 8) * nb_w2 * (4 * K2);
    const uint16_t* w2_svh = reinterpret_cast<const uint16_t*>(slab + job.off5);
    const float* ip = job.inter_pack_buf.data() + g.inter_off;
    const float* isum = job.inter_sum_buf.data() + g.tok_off;

    for (int blk = b0; blk < b1; ++blk) {
      const int bn_base = blk * 8;
      for (int sub = 0; sub < 8; ++sub) {
        gemv_ntile_scalar<K2>(
            w2_tr, active_kb, nb_w2, bn_base + sub, ip, isum, g.m,
            y_blk.data(), 128, sub * 16);
      }
      const uint16_t* svh_blk = w2_svh + blk * 128;
      for (int t = 0; t < g.m; ++t) {
        float* yb = y_blk.data() + static_cast<int64_t>(t) * 128;
        fwht128_scalar_inplace(yb);
        float* out_row =
            job.out_fp32 +
            static_cast<int64_t>(job.toks[static_cast<size_t>(g.tok_off + t)]) * job.hidden_size +
            blk * 128;
        for (int i = 0; i < 128; ++i) {
          out_row[i] += yb[i] * fp16_bits_to_f32(svh_blk[i]);
        }
      }
    }
  }
}

static void dispatch_w2_scalar(ColdMoeJob& job, int tid, int n_threads) {
  switch (job.K2) {
    case 2: run_w2_slice_scalar_k2<2>(job, tid, n_threads); break;
    case 3: run_w2_slice_scalar_k2<3>(job, tid, n_threads); break;
    case 4: run_w2_slice_scalar_k2<4>(job, tid, n_threads); break;
    case 5: run_w2_slice_scalar_k2<5>(job, tid, n_threads); break;
    case 6: run_w2_slice_scalar_k2<6>(job, tid, n_threads); break;
    case 7: run_w2_slice_scalar_k2<7>(job, tid, n_threads); break;
    case 8: run_w2_slice_scalar_k2<8>(job, tid, n_threads); break;
    case 10: run_w2_slice_scalar_k2<10>(job, tid, n_threads); break;
    case 12: run_w2_slice_scalar_k2<12>(job, tid, n_threads); break;
    default: break;
  }
}

static const CpuKernelOps* get_scalar_ops() noexcept {
  static constexpr CpuKernelOps kScalarOps = {
      &run_prep_slice_scalar,
      &dispatch_w13_scalar,
      &run_w13_epilogue_slice_scalar,
      &dispatch_w2_scalar,
      false,
      ONECAT_EXL3_CPU_ISA_SCALAR,
  };
  return &kScalarOps;
}

static bool host_supports_avx512_bf16() noexcept {
  static const bool kSupported = []() -> bool {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni") &&
           __builtin_cpu_supports("avx512vbmi2") &&
           __builtin_cpu_supports("avx512bf16") &&
           __builtin_cpu_supports("f16c") &&
           __builtin_cpu_supports("fma");
#endif
#endif
    return false;
  }();
  return kSupported;
}

static bool host_supports_avx2_fma() noexcept {
  static const bool kSupported = []() -> bool {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") &&
           __builtin_cpu_supports("f16c") &&
           __builtin_cpu_supports("fma");
#endif
#endif
    return false;
  }();
  return kSupported;
}

static const CpuKernelOps* select_cpu_ops_for_mode(int32_t isa_mode) noexcept {
  switch (isa_mode) {
    case ONECAT_EXL3_CPU_ISA_AUTO:
#if defined(__x86_64__) || defined(_M_X64)
      if (host_supports_avx512_bf16()) return get_avx512_bf16_ops();
      if (host_supports_avx2_fma()) return get_avx2_fma_ops();
#endif
      return get_scalar_ops();
    case ONECAT_EXL3_CPU_ISA_AVX512_BF16:
#if defined(__x86_64__) || defined(_M_X64)
      if (host_supports_avx512_bf16()) return get_avx512_bf16_ops();
#endif
      return nullptr;
    case ONECAT_EXL3_CPU_ISA_AVX2_FMA:
#if defined(__x86_64__) || defined(_M_X64)
      if (host_supports_avx2_fma()) return get_avx2_fma_ops();
#endif
      return nullptr;
    case ONECAT_EXL3_CPU_ISA_SCALAR:
      return get_scalar_ops();
    default:
      return nullptr;
  }
}

static const CpuKernelOps* select_cpu_ops() noexcept {
  return select_cpu_ops_for_mode(ONECAT_EXL3_CPU_ISA_AUTO);
}

static bool is_valid_k2(int32_t k2) noexcept {
  return (k2 >= 2 && k2 <= 8) || k2 == 10 || k2 == 12;
}

}  // namespace
}  // namespace onecat::exl3_cpu

struct OnecatMoeExl3CpuPoolImpl {
  explicit OnecatMoeExl3CpuPoolImpl(const onecat::exl3_cpu::CpuKernelOps* ops_in)
      : ops(ops_in) {}

  ~OnecatMoeExl3CpuPoolImpl() { shutdown(); }

  int32_t isa_id() const noexcept {
    return ops != nullptr ? ops->isa_id : ONECAT_EXL3_CPU_ISA_SCALAR;
  }

  void configure(int num_threads, const std::vector<int>& cpu_ids, int decode_threads) {
    std::lock_guard<std::mutex> lk(mu_);
    const int eff_n = std::max(1, num_threads);
    const int eff_dec = (decode_threads > 0) ? std::min(eff_n, decode_threads) : eff_n;
    shutdown_locked();
    n_threads_ = eff_n;
    decode_threads_ = eff_dec;
    active_threads_.store(eff_n, std::memory_order_relaxed);
    cpu_ids_ = cpu_ids;
    stop_.store(false, std::memory_order_relaxed);
    gen_.store(0, std::memory_order_relaxed);
    sleeping_dec_.store(0, std::memory_order_relaxed);
    sleeping_extra_.store(0, std::memory_order_relaxed);
    phase_count_.store(0, std::memory_order_relaxed);
    phase_gen_.store(0, std::memory_order_relaxed);
    done_count_.store(0, std::memory_order_relaxed);
    inflight_ = false;
    db_in_flight_.store(false, std::memory_order_relaxed);

    constexpr int kMaxR = onecat::exl3::kDbMaxRoutes;
    db_c_to_grp_.assign(384, -1);
    db_grp_counts_.reserve(kMaxR);
    db_grp_cidx_.reserve(kMaxR);
    db_grp_blk_start_.reserve(kMaxR);
    db_grp_cursor_.reserve(kMaxR);
    job_.groups.reserve(kMaxR);
    job_.toks.reserve(kMaxR);
    job_.rws.reserve(kMaxR);
    job_.x_pack_buf.resize(static_cast<size_t>(kMaxR) * 2 * onecat::exl3::kDbHidden);
    job_.x_sum_buf.resize(static_cast<size_t>(kMaxR) * 2);
    job_.gu_buf.resize(static_cast<size_t>(kMaxR) * 2 * 1024);
    job_.inter_pack_buf.resize(static_cast<size_t>(kMaxR) * 1024);
    job_.inter_sum_buf.resize(static_cast<size_t>(kMaxR));

    workers_.reserve(static_cast<size_t>(n_threads_));
    for (int t = 0; t < n_threads_; ++t) {
      workers_.emplace_back([this, t]() { this->worker_loop(t); });
    }
  }

  void register_layer(const OnecatMoeExl3CpuLayerDesc& d) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& slot = db_layers_[static_cast<size_t>(d.layer_id)];
    slot.cold_packed = d.cold_packed;
    slot.slab_bytes = static_cast<int64_t>(d.slab_bytes);
    slot.n_cold = d.num_cold;
    slot.K2 = d.k2;
    slot.num_suh_projs = d.num_suh_projs;
    slot.hidden_size = d.hidden_size;
    slot.inter_local = d.inter_size;
    slot.off0 = static_cast<int64_t>(d.off0_w13_tr);
    slot.off1 = static_cast<int64_t>(d.off1_w2_tr);
    slot.off2 = static_cast<int64_t>(d.off2_w13_suh);
    slot.off3 = static_cast<int64_t>(d.off3_w13_svh);
    slot.off4 = static_cast<int64_t>(d.off4_w2_suh);
    slot.off5 = static_cast<int64_t>(d.off5_w2_svh);
    slot.swiglu_limit = d.swiglu_limit;
    slot.valid = true;
    if (static_cast<int>(db_c_to_grp_.size()) < d.num_cold) {
      db_c_to_grp_.assign(static_cast<size_t>(d.num_cold), -1);
    }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    const size_t total_bytes =
        static_cast<size_t>(d.num_cold) * static_cast<size_t>(d.slab_bytes);
    if (d.cold_packed != nullptr && total_bytes >= (2u << 20)) {
      const uintptr_t addr = reinterpret_cast<uintptr_t>(d.cold_packed);
      const uintptr_t aligned = addr & ~static_cast<uintptr_t>(4095u);
      const size_t len = total_bytes + static_cast<size_t>(addr - aligned);
      (void)madvise(reinterpret_cast<void*>(aligned), len, MADV_HUGEPAGE);
    }
#endif
  }

  void attach_doorbell(onecat::exl3::Exl3RankMailbox* mbx, int64_t spin_us) {
    wait();
    if (mbx == nullptr) {
      db_armed_.store(0u, std::memory_order_release);
      db_enabled_.store(0u, std::memory_order_release);
      while (db_in_flight_.load(std::memory_order_acquire)) {
        onecat::exl3_cpu::cpu_pause();
      }
      std::lock_guard<std::mutex> lk(mu_);
      db_mbx_.store(nullptr, std::memory_order_relaxed);
      cv_dec_.notify_all();
      cv_extra_.notify_all();
      return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    spin_us_.store(std::max<int64_t>(0, spin_us), std::memory_order_relaxed);
    db_mbx_.store(mbx, std::memory_order_relaxed);
    db_last_turn_ = __atomic_load_n(&mbx->req_turn, __ATOMIC_ACQUIRE);
    db_last_share_turn_ = __atomic_load_n(&mbx->last_share_turn, __ATOMIC_ACQUIRE);
    db_share_score_.fill(0);
    db_armed_.store(0u, std::memory_order_relaxed);
    db_enabled_.store(1u, std::memory_order_release);
    cv_dec_.notify_all();
  }

  void set_doorbell_armed(bool armed) {
    if (!db_enabled_.load(std::memory_order_acquire)) return;
    if (armed) {
      db_armed_.store(1u, std::memory_order_release);
      armed_gen_.fetch_add(1, std::memory_order_release);
      if (sleeping_dec_.load(std::memory_order_acquire) > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_dec_.notify_all();
      }
    } else {
      db_armed_.store(0u, std::memory_order_release);
    }
  }

  void submit(const OnecatMoeExl3CpuJobDesc& d) {
    wait();
    job_.out_fp32 = d.out_fp32;
    job_.x_fp16 = reinterpret_cast<const uint16_t*>(d.x_fp16);
    job_.cold_packed = d.cold_packed;
    job_.slab_bytes = static_cast<int64_t>(d.slab_bytes);
    job_.off0 = static_cast<int64_t>(d.off0_w13_tr);
    job_.off1 = static_cast<int64_t>(d.off1_w2_tr);
    job_.off2 = static_cast<int64_t>(d.off2_w13_suh);
    job_.off3 = static_cast<int64_t>(d.off3_w13_svh);
    job_.off4 = static_cast<int64_t>(d.off4_w2_suh);
    job_.off5 = static_cast<int64_t>(d.off5_w2_svh);
    job_.M = d.num_tokens;
    job_.K2 = d.k2;
    job_.num_suh_projs = d.num_suh_projs;
    job_.hidden_size = d.hidden_size;
    job_.inter_local = d.inter_size;
    job_.swiglu_limit = d.swiglu_limit;
    job_.tok_mask = 0u;

    const int R = d.num_routes;
    job_.groups.clear();
    job_.toks.resize(static_cast<size_t>(R));
    job_.rws.resize(static_cast<size_t>(R));

    std::vector<int32_t> c_to_grp(static_cast<size_t>(d.num_cold), -1);
    std::vector<int32_t> grp_counts;
    std::vector<int32_t> grp_cidx;
    grp_counts.reserve(256);
    grp_cidx.reserve(256);

    for (int i = 0; i < R; ++i) {
      const int32_t c = d.route_cold_idx[i];
      if (c < 0 || c >= d.num_cold) continue;
      int32_t gid = c_to_grp[static_cast<size_t>(c)];
      if (gid < 0) {
        gid = static_cast<int32_t>(grp_cidx.size());
        c_to_grp[static_cast<size_t>(c)] = gid;
        grp_cidx.push_back(c);
        grp_counts.push_back(1);
      } else {
        ++grp_counts[static_cast<size_t>(gid)];
      }
    }

    const int n_grp = static_cast<int>(grp_cidx.size());
    const int total_blks = d.inter_size / 128;
    job_.groups.resize(static_cast<size_t>(n_grp));
    std::vector<int32_t> grp_cursor(static_cast<size_t>(n_grp), 0);
    int32_t tok_cursor = 0;
    int32_t w13_task_cursor = 0;
    int64_t xrot_cursor = 0;
    int64_t gu_cursor = 0;
    int64_t inter_cursor = 0;
    int max_m = 0;
    for (int gid = 0; gid < n_grp; ++gid) {
      const int32_t cnt = grp_counts[static_cast<size_t>(gid)];
      if (cnt > max_m) max_m = cnt;
      auto& g = job_.groups[static_cast<size_t>(gid)];
      g.cold_idx = grp_cidx[static_cast<size_t>(gid)];
      g.m = cnt;
      g.tok_off = tok_cursor;
      g.blk_start = 0;
      g.blk_end = total_blks;
      g.w13_task_off = w13_task_cursor;
      g.xrot_off = xrot_cursor;
      g.gu_off = gu_cursor;
      g.inter_off = inter_cursor;
      grp_cursor[static_cast<size_t>(gid)] = tok_cursor;
      tok_cursor += cnt;
      w13_task_cursor += 2 * total_blks * 8;
      xrot_cursor += static_cast<int64_t>(cnt) * d.num_suh_projs * d.hidden_size;
      gu_cursor += static_cast<int64_t>(cnt) * 2 * d.inter_size;
      inter_cursor += static_cast<int64_t>(cnt) * d.inter_size;
    }
    job_.total_w13_tasks = w13_task_cursor;

    for (int i = 0; i < R; ++i) {
      const int32_t c = d.route_cold_idx[i];
      if (c < 0 || c >= d.num_cold) continue;
      const int32_t gid = c_to_grp[static_cast<size_t>(c)];
      const int32_t dst = grp_cursor[static_cast<size_t>(gid)]++;
      job_.toks[static_cast<size_t>(dst)] = d.route_tok_idx[i];
      job_.rws[static_cast<size_t>(dst)] = d.route_weights[i];
    }

    if (static_cast<int64_t>(job_.x_pack_buf.size()) < xrot_cursor) {
      job_.x_pack_buf.resize(static_cast<size_t>(xrot_cursor));
    }
    if (static_cast<int64_t>(job_.x_sum_buf.size()) <
        static_cast<int64_t>(tok_cursor) * d.num_suh_projs) {
      job_.x_sum_buf.resize(static_cast<size_t>(tok_cursor) * static_cast<size_t>(d.num_suh_projs));
    }
    if (static_cast<int64_t>(job_.gu_buf.size()) < gu_cursor) {
      job_.gu_buf.resize(static_cast<size_t>(gu_cursor));
    }
    if (static_cast<int64_t>(job_.inter_pack_buf.size()) < inter_cursor) {
      job_.inter_pack_buf.resize(static_cast<size_t>(inter_cursor));
    }
    if (static_cast<int64_t>(job_.inter_sum_buf.size()) < tok_cursor) {
      job_.inter_sum_buf.resize(static_cast<size_t>(tok_cursor));
    }

    const int n_act = (max_m < 4 && decode_threads_ < n_threads_) ? decode_threads_ : n_threads_;
    active_threads_.store(n_act, std::memory_order_relaxed);
    db_job_turn_ = 0u;
    job_t0_ = std::chrono::steady_clock::now();
    done_count_.store(0, std::memory_order_relaxed);
    inflight_ = true;
    gen_.fetch_add(1, std::memory_order_release);

    const bool wake_dec = sleeping_dec_.load(std::memory_order_acquire) > 0;
    const bool wake_ext =
        (n_act > decode_threads_) && (sleeping_extra_.load(std::memory_order_acquire) > 0);
    if (wake_dec || wake_ext) {
      std::lock_guard<std::mutex> lk(mu_);
      if (wake_dec) cv_dec_.notify_all();
      if (wake_ext) cv_extra_.notify_all();
    }
  }

  void wait() {
    while (db_in_flight_.load(std::memory_order_acquire)) {
      onecat::exl3_cpu::cpu_pause();
    }
    if (!inflight_) return;
    const int n_act = active_threads_.load(std::memory_order_relaxed);
    for (int spin = 0; spin < 4000; ++spin) {
      if (done_count_.load(std::memory_order_acquire) >= n_act) {
        inflight_ = false;
        return;
      }
      onecat::exl3_cpu::cpu_pause();
    }
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [this, n_act]() {
      return done_count_.load(std::memory_order_acquire) >= n_act;
    });
    inflight_ = false;
  }

  double last_job_ms() const noexcept {
    return last_job_ms_.load(std::memory_order_acquire);
  }

 private:
  void shutdown() {
    db_enabled_.store(0u, std::memory_order_release);
    std::lock_guard<std::mutex> lk(mu_);
    shutdown_locked();
  }

  void shutdown_locked() {
    if (workers_.empty()) return;
    stop_.store(true, std::memory_order_release);
    db_armed_.store(0u, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_release);
    cv_dec_.notify_all();
    cv_extra_.notify_all();
    mu_.unlock();
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
    mu_.lock();
    workers_.clear();
  }

  void barrier(int n_act) {
    if (n_act <= 1) return;
    const uint64_t g = phase_gen_.load(std::memory_order_relaxed);
    if (phase_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_act) {
      phase_count_.store(0, std::memory_order_relaxed);
      phase_gen_.store(g + 1, std::memory_order_release);
    } else {
      while (phase_gen_.load(std::memory_order_acquire) == g) {
        onecat::exl3_cpu::cpu_pause();
      }
    }
  }

  void update_share_learner(onecat::exl3::Exl3RankMailbox* mbx) noexcept {
    if (__atomic_load_n(&mbx->share_mode, __ATOMIC_RELAXED) != 1) return;
    const uint32_t sturn = __atomic_load_n(&mbx->last_share_turn, __ATOMIC_ACQUIRE);
    if (sturn == db_last_share_turn_) return;
    db_last_share_turn_ = sturn;
    const int kind = mbx->last_share_kind;
    if (kind < 0 || kind >= onecat::exl3::kDbShareKinds) return;
    const uint32_t waited = mbx->last_gpu_waited;
    int8_t& score = db_share_score_[static_cast<size_t>(kind)];
    const uint8_t cur = __atomic_load_n(&mbx->share_q16[kind], __ATOMIC_RELAXED);
    if (waited == 0u) {
      if (score > 0) score = 0;
      if (--score <= -4) {
        score = 0;
        if (cur > 0u) {
          __atomic_store_n(&mbx->share_q16[kind], static_cast<uint8_t>(cur - 1u),
                           __ATOMIC_RELEASE);
        }
      }
    } else if (waited > 40000u) {
      if (score < 0) score = 0;
      if (++score >= 4) {
        score = 0;
        if (cur < 15u) {
          __atomic_store_n(&mbx->share_q16[kind], static_cast<uint8_t>(cur + 1u),
                           __ATOMIC_RELEASE);
        }
      }
    } else {
      if (score > 0) --score;
      else if (score < 0) ++score;
    }
  }

  int prepare_doorbell_job_worker0(onecat::exl3::Exl3RankMailbox* mbx, uint32_t rturn) {
    update_share_learner(mbx);
    const int lid = mbx->layer_id;
    const int n_tok = mbx->n_tok;
    const int R = mbx->n_cold_routes;
    const uint32_t cmask = mbx->cold_tok_mask;

    if (lid < 0 || lid >= onecat::exl3::kDbMaxLayers ||
        !db_layers_[static_cast<size_t>(lid)].valid) {
      job_.groups.clear();
      job_.total_w13_tasks = 0;
      job_.M = std::max(0, std::min(n_tok, onecat::exl3::kDbMaxTok));
      job_.hidden_size = onecat::exl3::kDbHidden;
      job_.out_fp32 = &mbx->y_fp32[0][0];
      active_threads_.store(1, std::memory_order_relaxed);
      db_job_turn_ = rturn;
      db_in_flight_.store(true, std::memory_order_relaxed);
      job_t0_ = std::chrono::steady_clock::now();
      done_count_.store(0, std::memory_order_relaxed);
      return 1;
    }

    const auto& d = db_layers_[static_cast<size_t>(lid)];
    job_.out_fp32 = &mbx->y_fp32[0][0];
    job_.x_fp16 = &mbx->x_fp16[0][0];
    job_.cold_packed = d.cold_packed;
    job_.slab_bytes = d.slab_bytes;
    job_.off0 = d.off0;
    job_.off1 = d.off1;
    job_.off2 = d.off2;
    job_.off3 = d.off3;
    job_.off4 = d.off4;
    job_.off5 = d.off5;
    job_.M = n_tok;
    job_.K2 = d.K2;
    job_.num_suh_projs = d.num_suh_projs;
    job_.hidden_size = d.hidden_size;
    job_.inter_local = d.inter_local;
    job_.swiglu_limit = d.swiglu_limit;
    job_.tok_mask = cmask;

    const int total_blks = d.inter_local / 128;
    db_grp_cidx_.clear();
    db_grp_counts_.clear();
    db_grp_blk_start_.clear();
    for (int i = 0; i < R; ++i) {
      const int32_t c = mbx->cold_cidx[i];
      if (c < 0 || c >= static_cast<int32_t>(db_c_to_grp_.size())) continue;
      int32_t gid = db_c_to_grp_[static_cast<size_t>(c)];
      if (gid < 0) {
        gid = static_cast<int32_t>(db_grp_cidx_.size());
        db_c_to_grp_[static_cast<size_t>(c)] = gid;
        db_grp_cidx_.push_back(c);
        db_grp_counts_.push_back(1);
        const int32_t bs = std::max(0, std::min(total_blks, static_cast<int32_t>(mbx->cold_blk_start[i])));
        db_grp_blk_start_.push_back(bs);
      } else {
        ++db_grp_counts_[static_cast<size_t>(gid)];
      }
    }

    const int n_grp = static_cast<int>(db_grp_cidx_.size());
    job_.groups.resize(static_cast<size_t>(n_grp));
    db_grp_cursor_.resize(static_cast<size_t>(n_grp));
    int32_t tok_cursor = 0;
    int32_t w13_task_cursor = 0;
    int64_t xrot_cursor = 0;
    int64_t gu_cursor = 0;
    int64_t inter_cursor = 0;
    int max_m = 0;
    for (int gid = 0; gid < n_grp; ++gid) {
      const int32_t cnt = db_grp_counts_[static_cast<size_t>(gid)];
      if (cnt > max_m) max_m = cnt;
      const int32_t bs = db_grp_blk_start_[static_cast<size_t>(gid)];
      const int32_t active_blks = total_blks - bs;
      auto& g = job_.groups[static_cast<size_t>(gid)];
      g.cold_idx = db_grp_cidx_[static_cast<size_t>(gid)];
      g.m = cnt;
      g.tok_off = tok_cursor;
      g.blk_start = bs;
      g.blk_end = total_blks;
      g.w13_task_off = w13_task_cursor;
      g.xrot_off = xrot_cursor;
      g.gu_off = gu_cursor;
      g.inter_off = inter_cursor;
      db_grp_cursor_[static_cast<size_t>(gid)] = tok_cursor;
      tok_cursor += cnt;
      w13_task_cursor += 2 * active_blks * 8;
      xrot_cursor += static_cast<int64_t>(cnt) * d.num_suh_projs * d.hidden_size;
      gu_cursor += static_cast<int64_t>(cnt) * 2 * d.inter_local;
      inter_cursor += static_cast<int64_t>(cnt) * active_blks * 128;
    }
    job_.total_w13_tasks = w13_task_cursor;

    job_.toks.resize(static_cast<size_t>(tok_cursor));
    job_.rws.resize(static_cast<size_t>(tok_cursor));
    for (int i = 0; i < R; ++i) {
      const int32_t c = mbx->cold_cidx[i];
      if (c < 0 || c >= static_cast<int32_t>(db_c_to_grp_.size())) continue;
      const int32_t gid = db_c_to_grp_[static_cast<size_t>(c)];
      const int32_t dst = db_grp_cursor_[static_cast<size_t>(gid)]++;
      job_.toks[static_cast<size_t>(dst)] = mbx->cold_tok[i];
      job_.rws[static_cast<size_t>(dst)] = mbx->cold_w[i];
    }
    for (int32_t c : db_grp_cidx_) {
      db_c_to_grp_[static_cast<size_t>(c)] = -1;
    }

    if (static_cast<int64_t>(job_.x_pack_buf.size()) < xrot_cursor) {
      job_.x_pack_buf.resize(static_cast<size_t>(xrot_cursor));
    }
    if (static_cast<int64_t>(job_.x_sum_buf.size()) <
        static_cast<int64_t>(tok_cursor) * d.num_suh_projs) {
      job_.x_sum_buf.resize(static_cast<size_t>(tok_cursor) * static_cast<size_t>(d.num_suh_projs));
    }
    if (static_cast<int64_t>(job_.gu_buf.size()) < gu_cursor) {
      job_.gu_buf.resize(static_cast<size_t>(gu_cursor));
    }
    if (static_cast<int64_t>(job_.inter_pack_buf.size()) < inter_cursor) {
      job_.inter_pack_buf.resize(static_cast<size_t>(inter_cursor));
    }
    if (static_cast<int64_t>(job_.inter_sum_buf.size()) < tok_cursor) {
      job_.inter_sum_buf.resize(static_cast<size_t>(tok_cursor));
    }

    const int n_act = (max_m < 4 && decode_threads_ < n_threads_) ? decode_threads_ : n_threads_;
    active_threads_.store(n_act, std::memory_order_relaxed);
    db_job_turn_ = rturn;
    db_in_flight_.store(true, std::memory_order_relaxed);
    job_t0_ = std::chrono::steady_clock::now();
    done_count_.store(0, std::memory_order_relaxed);
    return n_act;
  }

  void worker_loop(int tid) {
    if (tid < static_cast<int>(cpu_ids_.size()) && cpu_ids_[static_cast<size_t>(tid)] >= 0) {
      cpu_set_t cpuset;
      CPU_ZERO(&cpuset);
      CPU_SET(cpu_ids_[static_cast<size_t>(tid)], &cpuset);
      pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
    }

    uint64_t my_gen = 0;
    auto last_active = std::chrono::steady_clock::now();
    const bool is_dec_worker = (tid < decode_threads_);

    while (true) {
      int n_act = 1;
      if (!is_dec_worker) {
        for (;;) {
          if (stop_.load(std::memory_order_acquire)) return;
          const uint64_t g = gen_.load(std::memory_order_acquire);
          if (g != my_gen) {
            my_gen = g;
            n_act = active_threads_.load(std::memory_order_relaxed);
            if (tid < n_act) break;
            continue;
          }
          std::unique_lock<std::mutex> lk(mu_);
          sleeping_extra_.fetch_add(1, std::memory_order_acq_rel);
          cv_extra_.wait(lk, [&]() {
            if (stop_.load(std::memory_order_acquire)) return true;
            const uint64_t gx = gen_.load(std::memory_order_acquire);
            return gx != my_gen && active_threads_.load(std::memory_order_relaxed) > tid;
          });
          sleeping_extra_.fetch_sub(1, std::memory_order_acq_rel);
        }
      } else {
        int spin_it = 0;
        bool idle_polling = false;
        for (;;) {
          if (stop_.load(std::memory_order_acquire)) return;
          const uint64_t g = gen_.load(std::memory_order_acquire);
          if (g != my_gen) {
            my_gen = g;
            n_act = active_threads_.load(std::memory_order_relaxed);
            idle_polling = false;
            break;
          }

          const bool armed = (db_armed_.load(std::memory_order_acquire) != 0u);
          if (tid == 0 && db_enabled_.load(std::memory_order_acquire)) {
            auto* mbx = db_mbx_.load(std::memory_order_relaxed);
            if (mbx != nullptr) {
              const uint32_t rturn = __atomic_load_n(&mbx->req_turn, __ATOMIC_ACQUIRE);
              if (rturn != db_last_turn_) {
                db_last_turn_ = rturn;
                n_act = prepare_doorbell_job_worker0(mbx, rturn);
                my_gen = gen_.fetch_add(1, std::memory_order_release) + 1;
                const bool wake_dec =
                    (n_act > 1) && (sleeping_dec_.load(std::memory_order_acquire) > 0);
                const bool wake_ext =
                    (n_act > decode_threads_) &&
                    (sleeping_extra_.load(std::memory_order_acquire) > 0);
                if (wake_dec || wake_ext) {
                  std::lock_guard<std::mutex> lk(mu_);
                  if (wake_dec) cv_dec_.notify_all();
                  if (wake_ext) cv_extra_.notify_all();
                }
                idle_polling = false;
                break;
              }
            }
          }

          bool should_sleep = !armed || idle_polling;
          bool timed_out = armed && idle_polling;
          int64_t elapsed_us = 0;
          if (armed && !idle_polling) {
            onecat::exl3_cpu::cpu_pause();
            if ((++spin_it & 511) == 0) {
              const int64_t spin_lim = spin_us_.load(std::memory_order_relaxed);
              elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                  std::chrono::steady_clock::now() - last_active).count();
              if (elapsed_us >= spin_lim) {
                should_sleep = true;
                timed_out = true;
              }
            }
          } else if (armed) {
            elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - last_active).count();
          }

          if (should_sleep) {
            const uint64_t sleep_agen = armed_gen_.load(std::memory_order_acquire);
            std::unique_lock<std::mutex> lk(mu_);
            sleeping_dec_.fetch_add(1, std::memory_order_acq_rel);
            bool woke_by_signal = true;
            if (tid == 0 && db_enabled_.load(std::memory_order_acquire) && armed) {
              const int64_t poll_us = (elapsed_us >= 20000) ? 2000 : 100;
              woke_by_signal = cv_dec_.wait_for(lk, std::chrono::microseconds(poll_us), [&]() {
                return stop_.load(std::memory_order_acquire) ||
                       gen_.load(std::memory_order_acquire) != my_gen ||
                       armed_gen_.load(std::memory_order_acquire) != sleep_agen;
              });
            } else if (timed_out) {
              cv_dec_.wait(lk, [&]() {
                return stop_.load(std::memory_order_acquire) ||
                       gen_.load(std::memory_order_acquire) != my_gen ||
                       armed_gen_.load(std::memory_order_acquire) != sleep_agen;
              });
            } else {
              cv_dec_.wait(lk, [&]() {
                return stop_.load(std::memory_order_acquire) ||
                       gen_.load(std::memory_order_acquire) != my_gen ||
                       db_armed_.load(std::memory_order_acquire) != 0u;
              });
            }
            sleeping_dec_.fetch_sub(1, std::memory_order_acq_rel);
            if (stop_.load(std::memory_order_acquire)) return;
            if (woke_by_signal) {
              last_active = std::chrono::steady_clock::now();
              idle_polling = false;
            } else {
              idle_polling = true;
            }
            spin_it = 0;
          }
        }
      }

      if (tid >= n_act) continue;

      if (!job_.groups.empty()) {
        ops->prep_slice(job_, tid, n_act);
        barrier(n_act);
        ops->w13_slice(job_, tid, n_act);
        barrier(n_act);
        ops->w13_epilogue_slice(job_, tid, n_act);
        barrier(n_act);
        ops->w2_slice(job_, tid, n_act);
      } else {
        const int total = job_.M * job_.hidden_size;
        const int i0 = (total * tid) / n_act;
        const int i1 = (total * (tid + 1)) / n_act;
        if (i1 > i0) {
          std::memset(job_.out_fp32 + i0, 0, static_cast<size_t>(i1 - i0) * sizeof(float));
        }
      }

      if (done_count_.fetch_add(1, std::memory_order_acq_rel) + 1 == n_act) {
        const auto dt_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - job_t0_).count();
        last_job_ms_.store(static_cast<double>(dt_us) * 0.001, std::memory_order_release);
        const uint32_t t_done = db_job_turn_;
        if (t_done != 0u) {
          db_job_turn_ = 0u;
          auto* mbx = db_mbx_.load(std::memory_order_relaxed);
          db_in_flight_.store(false, std::memory_order_release);
          __atomic_store_n(&mbx->done_turn, t_done, __ATOMIC_RELEASE);
        } else {
          std::lock_guard<std::mutex> lk(mu_);
          cv_done_.notify_one();
        }
      }
      last_active = std::chrono::steady_clock::now();
    }
  }

  const onecat::exl3_cpu::CpuKernelOps* ops = nullptr;
  int n_threads_ = 1;
  int decode_threads_ = 1;
  std::atomic<int> active_threads_{1};
  std::vector<int> cpu_ids_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_dec_;
  std::condition_variable cv_extra_;
  std::condition_variable cv_done_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<bool> stop_{false};
  std::atomic<int> sleeping_dec_{0};
  std::atomic<int> sleeping_extra_{0};
  bool inflight_ = false;
  std::atomic<int> phase_count_{0};
  std::atomic<uint64_t> phase_gen_{0};
  std::atomic<int> done_count_{0};
  std::chrono::steady_clock::time_point job_t0_{};
  std::atomic<double> last_job_ms_{0.0};

  std::atomic<int64_t> spin_us_{2000};
  std::atomic<onecat::exl3::Exl3RankMailbox*> db_mbx_{nullptr};
  std::atomic<uint32_t> db_enabled_{0};
  std::atomic<uint32_t> db_armed_{0};
  std::atomic<uint64_t> armed_gen_{0};
  std::atomic<bool> db_in_flight_{false};
  uint32_t db_last_turn_ = 0;
  uint32_t db_job_turn_ = 0;
  uint32_t db_last_share_turn_ = 0;
  std::array<int8_t, onecat::exl3::kDbShareKinds> db_share_score_{};
  std::array<onecat::exl3_cpu::DoorbellLayerDesc, onecat::exl3::kDbMaxLayers> db_layers_{};
  std::vector<int32_t> db_c_to_grp_;
  std::vector<int32_t> db_grp_counts_;
  std::vector<int32_t> db_grp_cidx_;
  std::vector<int32_t> db_grp_blk_start_;
  std::vector<int32_t> db_grp_cursor_;

  onecat::exl3_cpu::ColdMoeJob job_;
};

extern "C" {

OnecatStatus onecat_moe_exl3_cpu_pool_create_with_isa(
    const OnecatMoeExl3CpuPoolConfigDesc* cfg,
    int32_t isa_mode,
    OnecatMoeExl3CpuPool* out_pool) {
  if (cfg == nullptr || out_pool == nullptr) {
    onecat::detail::set_last_error("onecat_moe_exl3_cpu_pool_create_with_isa: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (cfg->num_threads <= 0 || cfg->num_cpu_ids < 0 ||
      (cfg->num_cpu_ids > 0 && cfg->cpu_ids == nullptr)) {
    onecat::detail::set_last_error("onecat_moe_exl3_cpu_pool_create_with_isa: invalid config");
    return ONECAT_ERR_INVALID_ARG;
  }
  const auto* ops = onecat::exl3_cpu::select_cpu_ops_for_mode(isa_mode);
  if (ops == nullptr) {
    onecat::detail::set_last_error(
        "onecat_moe_exl3_cpu_pool_create_with_isa: requested CPU ISA is unsupported on this host");
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto* pool = new (std::nothrow) OnecatMoeExl3CpuPoolImpl(ops);
  if (pool == nullptr) {
    onecat::detail::set_last_error("onecat_moe_exl3_cpu_pool_create_with_isa: allocation failed");
    return ONECAT_ERR_OOM;
  }
  std::vector<int> ids;
  if (cfg->num_cpu_ids > 0) {
    ids.assign(cfg->cpu_ids, cfg->cpu_ids + cfg->num_cpu_ids);
  }
  pool->configure(cfg->num_threads, ids, cfg->decode_threads);
  *out_pool = pool;
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_cpu_pool_create(
    const OnecatMoeExl3CpuPoolConfigDesc* cfg, OnecatMoeExl3CpuPool* out_pool) {
  return onecat_moe_exl3_cpu_pool_create_with_isa(cfg, ONECAT_EXL3_CPU_ISA_AUTO, out_pool);
}

int32_t onecat_moe_exl3_cpu_pool_isa(OnecatMoeExl3CpuPool pool) {
  if (pool == nullptr) return ONECAT_EXL3_CPU_ISA_SCALAR;
  return pool->isa_id();
}

void onecat_moe_exl3_cpu_pool_destroy(OnecatMoeExl3CpuPool pool) {
  delete pool;
}

OnecatStatus onecat_moe_exl3_cpu_pool_register_layer(
    OnecatMoeExl3CpuPool pool, const OnecatMoeExl3CpuLayerDesc* desc) {
  if (pool == nullptr || desc == nullptr || desc->cold_packed == nullptr) {
    onecat::detail::set_last_error("onecat_moe_exl3_cpu_pool_register_layer: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->layer_id < 0 || desc->layer_id >= onecat::exl3::kDbMaxLayers ||
      desc->num_cold <= 0 || desc->slab_bytes == 0 ||
      !onecat::exl3_cpu::is_valid_k2(desc->k2) ||
      (desc->num_suh_projs != 1 && desc->num_suh_projs != 2) ||
      desc->hidden_size <= 0 || (desc->hidden_size % 128) != 0 ||
      desc->inter_size <= 0 || (desc->inter_size % 128) != 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_cpu_pool_register_layer: invalid layer geometry");
    return ONECAT_ERR_INVALID_ARG;
  }
  pool->register_layer(*desc);
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_cpu_pool_submit(
    OnecatMoeExl3CpuPool pool, const OnecatMoeExl3CpuJobDesc* desc) {
  if (pool == nullptr || desc == nullptr) {
    onecat::detail::set_last_error("onecat_moe_exl3_cpu_pool_submit: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->out_fp32 == nullptr || desc->x_fp16 == nullptr ||
      desc->cold_packed == nullptr || desc->num_tokens < 0 || desc->num_routes < 0 ||
      (desc->num_routes > 0 &&
       (desc->route_tok_idx == nullptr || desc->route_cold_idx == nullptr ||
        desc->route_weights == nullptr)) ||
      desc->num_cold <= 0 || desc->slab_bytes == 0 ||
      !onecat::exl3_cpu::is_valid_k2(desc->k2) ||
      (desc->num_suh_projs != 1 && desc->num_suh_projs != 2) ||
      desc->hidden_size <= 0 || (desc->hidden_size % 128) != 0 ||
      desc->inter_size <= 0 || (desc->inter_size % 128) != 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_cpu_pool_submit: invalid job descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  pool->submit(*desc);
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_cpu_pool_wait(OnecatMoeExl3CpuPool pool, double* out_last_ms) {
  if (pool == nullptr) {
    onecat::detail::set_last_error("onecat_moe_exl3_cpu_pool_wait: null pool");
    return ONECAT_ERR_INVALID_ARG;
  }
  pool->wait();
  if (out_last_ms != nullptr) {
    *out_last_ms = pool->last_job_ms();
  }
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_cpu_pool_attach_doorbell(
    OnecatMoeExl3CpuPool pool, OnecatMoeExl3Doorbell db, int64_t spin_us) {
  if (pool == nullptr) {
    onecat::detail::set_last_error("onecat_moe_exl3_cpu_pool_attach_doorbell: null pool");
    return ONECAT_ERR_INVALID_ARG;
  }
  pool->attach_doorbell(db != nullptr ? db->mbx_host : nullptr, spin_us);
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_cpu_pool_set_doorbell_armed(
    OnecatMoeExl3CpuPool pool, bool armed) {
  if (pool == nullptr) {
    onecat::detail::set_last_error("onecat_moe_exl3_cpu_pool_set_doorbell_armed: null pool");
    return ONECAT_ERR_INVALID_ARG;
  }
  pool->set_doorbell_armed(armed);
  return ONECAT_OK;
}

bool onecat_moe_exl3_cpu_has_avx512_bf16(void) {
  return onecat::exl3_cpu::select_cpu_ops()->has_avx512_bf16;
}

}  // extern "C"
