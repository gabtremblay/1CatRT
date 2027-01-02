// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Portable CUDA EXL3 (mul1 codebook, Block-H128) Primitives &
// Shared GPU-Doorbell Mailbox Layout (SM70 / SM80 / SM86, portable SIMT CUDA).
//
// EXL3 trellis bit extraction & mul1 codebook decoding follow the MIT-licensed
// ExLlamaV3 specification (turboderp-org/exllamav3).
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

namespace onecat::exl3 {

static constexpr int kTileDim = 16;
static constexpr int kHBlock = 128;
static constexpr float kInvSqrt128 = 0.08838834764831845f;

static constexpr int kDbMaxTok = 24;
static constexpr int kDbTopK = 6;
static constexpr int kDbMaxRoutes = kDbMaxTok * kDbTopK;  // 144
static constexpr int kDbHidden = 5120;
static constexpr int kDbMaxLayers = 40;
static constexpr int kDbSeenRing = 8;
static constexpr int kDbMaxSlots = 512;
static constexpr int kDbShareKinds = 12;

static inline
#ifdef __CUDACC__
__host__ __device__
#endif
int exl3_share_kind_of(int u_cold, int n_routes) noexcept {
  const int b = (u_cold <= 1) ? 0 : (u_cold < 5 ? u_cold - 1 : (u_cold < 7 ? 4 : 5));
  return b + ((n_routes > u_cold) ? 6 : 0);
}

// Per-layer UVA device descriptor for GPU-side cold-expert sharing over PCIe.
// Populated once at startup when cold_packed is pinned & cudaHostRegisterMapped.
struct Exl3DoorbellColdLayer {
  const uint8_t* cold_base_dev = nullptr;
  int64_t slab_bytes = 0;
  int64_t off0 = 0;
  int64_t off1 = 0;
  int64_t off2 = 0;
  int64_t off3 = 0;
  int64_t off4 = 0;
  int64_t off5 = 0;
  int32_t num_cold = 0;
  int32_t num_h128_blks = 0;
};

// Per-rank pinned & device-mapped mailbox shared between 1 GPU and its CPU workers.
// Allocated via cudaHostAlloc(..., cudaHostAllocMapped). Total size ~864 KiB/rank.
struct alignas(64) Exl3RankMailbox {
  volatile uint32_t req_turn;
  uint32_t _pad0[15];

  volatile uint32_t done_turn;
  uint32_t _pad1[15];

  volatile uint32_t fault;
  volatile uint32_t fault_layer;
  volatile uint32_t fault_turn;
  uint32_t _pad2[13];

  int32_t layer_id;
  int32_t n_tok;
  int32_t n_cold_routes;
  uint32_t cold_tok_mask;
  int32_t cold_tok[kDbMaxRoutes];
  int32_t cold_cidx[kDbMaxRoutes];
  float cold_w[kDbMaxRoutes];
  int8_t cold_blk_start[kDbMaxRoutes];

  alignas(64) volatile int32_t share_mode;      // 0=off, 1=learn, 2=fixed
  volatile int32_t share_fixed_pct;             // 0..100 when share_mode==2
  volatile uint8_t share_q16[kDbShareKinds];    // 0..15 (q/16 of total cold H128 blocks)
  volatile uint32_t last_share_turn;
  volatile int32_t last_share_kind;
  volatile uint32_t last_gpu_waited;
  uint32_t _pad_share[8];

  alignas(64) uint16_t x_fp16[kDbMaxTok][kDbHidden];
  alignas(64) float y_fp32[kDbMaxTok][kDbHidden];

  alignas(64) int16_t seen_eids[kDbSeenRing][kDbMaxLayers][kDbMaxRoutes];
  alignas(64) uint16_t seen_counts[kDbSeenRing][kDbMaxLayers];
  alignas(64) uint16_t seen_hot_counts[kDbSeenRing][kDbMaxLayers];
  volatile uint32_t seen_round_seq;
  uint32_t _pad3[15];
};

// Pure GPU-resident per-rank scratch desk (~18 KiB in HBM).
struct alignas(64) Exl3DoorbellDesk {
  uint32_t turn;
  uint32_t asked;
  uint32_t lost;
  uint32_t round_idx;
  uint32_t cold_tok_mask;
  int32_t n_hot;
  int32_t n_tiles;
  int32_t n_cold_gpu;
  int32_t n_cold_gpu_tiles;
  int32_t share_kind;
  int32_t _pad0;
  int32_t _pad1;

  int64_t hot_tok[kDbMaxRoutes];
  float hot_w[kDbMaxRoutes];
  int32_t hot_slot[kDbMaxRoutes];
  int32_t tile_slot[kDbMaxRoutes];
  int32_t tile_m[kDbMaxRoutes];
  int32_t tile_routes[kDbMaxRoutes * 4];

  int64_t cold_gpu_tok[kDbMaxRoutes];
  float cold_gpu_w[kDbMaxRoutes];
  int32_t cold_gpu_cidx[kDbMaxRoutes];
  int32_t cold_gpu_blks[kDbMaxRoutes];
  int32_t cold_tile_cidx[kDbMaxRoutes];
  int32_t cold_tile_m[kDbMaxRoutes];
  int32_t cold_tile_blks[kDbMaxRoutes];
  int32_t cold_tile_routes[kDbMaxRoutes * 4];
};

}  // namespace onecat::exl3

struct OnecatMoeExl3DoorbellImpl {
  int32_t device_id = -1;
  onecat::exl3::Exl3RankMailbox* mbx_host = nullptr;
  onecat::exl3::Exl3RankMailbox* mbx_dev = nullptr;
  onecat::exl3::Exl3DoorbellDesk* desk_dev = nullptr;
  onecat::exl3::Exl3DoorbellColdLayer* cold_layers_dev = nullptr;
  onecat::exl3::Exl3DoorbellColdLayer cold_layers_host[onecat::exl3::kDbMaxLayers]{};
  bool has_any_cold_layer = false;
};

#ifdef __CUDACC__
namespace onecat::exl3 {

template <int POS>
__device__ __forceinline__ uint32_t bfe16_const(uint32_t src) {
  if constexpr (POS == 0) {
    return src & 0xffffu;
  } else if constexpr (POS == 16) {
    return src >> 16;
  } else if constexpr (POS == 8) {
    return __byte_perm(src, 0u, 0x7721u);
  } else {
    uint32_t dst;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
    return dst;
  }
}

template <int WORDS>
__device__ __forceinline__ int dq_wrap_idx(int i) {
  return i >= WORDS ? i - WORDS : i;
}

// Decode two EXL3 mul1 (cb=2) 16-bit trellis indices into a half2 pair.
// 4 native hardware ops per pair (IMUL, unsigned DP4A, PRMT, HFMA2) — zero SMEM LUT.
__device__ __forceinline__ half2 decode_mul1_2(uint32_t w0, uint32_t w1) {
  const uint32_t x0 = w0 * 0x83DCD12Du;
  const uint32_t x1 = w1 * 0x83DCD12Du;
  const uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
  const uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
  const uint32_t packed = __byte_perm(sum0, sum1, 0x5410u);
  const half2 h01 = *reinterpret_cast<const half2*>(&packed);
  const uint32_t k_inv_raw = 0x1eee1eeeu;   // 0.00677 = 1 / 147.7
  const uint32_t k_bias_raw = 0xc931c931u;  // -10.39 = (-1024 - 510) * k_inv
  return __hfma2(h01, *reinterpret_cast<const half2*>(&k_inv_raw),
                 *reinterpret_cast<const half2*>(&k_bias_raw));
}

template <int K2>
struct DqLaneMeta {
  static constexpr int BITS = K2 >> 1;
  static constexpr bool HALF_K = (K2 & 1) != 0;
  static constexpr int WORDS = 4 * K2;

  uint32_t p0;

  __device__ __forceinline__ explicit DqLaneMeta(int lane_id) {
    const int t_offset = lane_id << 3;
    p0 = static_cast<uint32_t>(lane_id);
    if constexpr (HALF_K) {
      constexpr int bits2 = 2 * BITS + 1;
      constexpr int words = 4 * bits2;
      constexpr int gspan = 18 + 3 * BITS;
      const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
      const int e3 = e7 - 2 * bits2;
      const uint32_t hi7 = static_cast<uint32_t>(dq_wrap_idx<words>((e7 - 1) >> 5));
      const uint32_t s7 = static_cast<uint32_t>((-e7) & 31);
      if constexpr (BITS <= 2) {
        const uint32_t lo7 = hi7 ? (hi7 - 1u) : static_cast<uint32_t>(words - 1);
        p0 = lo7 | (hi7 << 5) | (s7 << 10);
      } else {
        const uint32_t lo7 = static_cast<uint32_t>(dq_wrap_idx<words>((e7 - gspan) >> 5));
        const uint32_t lo3 = static_cast<uint32_t>(dq_wrap_idx<words>((e3 - gspan) >> 5));
        const uint32_t hi3 = static_cast<uint32_t>(dq_wrap_idx<words>((e3 - 1) >> 5));
        const uint32_t s3 = static_cast<uint32_t>((-e3) & 31);
        p0 = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
      }
    } else if constexpr (BITS == 3) {
      const int b1 = (t_offset + 257) * 3;
      const int b0 = b1 - 16;
      const int b2 = b1 + 21;
      const uint32_t i0 = static_cast<uint32_t>(dq_wrap_idx<24>(b0 >> 5));
      const uint32_t i1 = static_cast<uint32_t>(dq_wrap_idx<24>((b2 - 1) >> 5));
      const uint32_t s0 = static_cast<uint32_t>((-b2) & 31);
      p0 = i0 | (i1 << 5) | (s0 << 10);
    } else if constexpr (BITS == 5) {
      const uint32_t idx2 = static_cast<uint32_t>(((40 * lane_id + 1319) >> 5) - 40);
      const uint32_t idx1 = idx2 - 1u;
      const uint32_t idx0 = idx1 ? (idx1 - 1u) : 39u;
      const uint32_t sh = static_cast<uint32_t>((24 - (lane_id << 3)) & 31);
      p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
    } else if constexpr (BITS == 6) {
      const uint32_t idx2 = static_cast<uint32_t>(((48 * lane_id + 1583) >> 5) - 48);
      const uint32_t idx1 = idx2 - 1u;
      const uint32_t idx0 = idx1 ? (idx1 - 1u) : 47u;
      const uint32_t sh = (lane_id & 1) ? 0u : 16u;
      p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
    }
  }
};

template <int K2>
__device__ __forceinline__ void dq8_mul1(const uint32_t* __restrict__ ptr,
                                         const DqLaneMeta<K2>& m,
                                         half2& f00, half2& f01, half2& f10,
                                         half2& f11) {
  constexpr int BITS = K2 >> 1;
  constexpr bool HALF_K = (K2 & 1) != 0;

  uint32_t w0, w1, w2, w3, w4, w5, w6, w7;

  if constexpr (HALF_K && BITS == 1) {
    const uint32_t a = ptr[m.p0 & 31u];
    const uint32_t b = ptr[(m.p0 >> 5) & 31u];
    const int s0 = static_cast<int>((m.p0 >> 10) & 31u);
    const uint32_t hi = a >> s0;
    const uint32_t t7 = __funnelshift_r(b, a, s0);
    const uint32_t t3 = __funnelshift_r(t7, hi, 6);
    w7 = t7 & 0xffffu;
    w6 = bfe16_const<2>(t7);
    w5 = bfe16_const<3>(t7);
    w4 = bfe16_const<5>(t7);
    w3 = t3 & 0xffffu;
    w2 = bfe16_const<2>(t3);
    w1 = bfe16_const<3>(t3);
    w0 = bfe16_const<5>(t3);
  } else if constexpr (HALF_K && BITS == 2) {
    const uint32_t a = ptr[m.p0 & 31u];
    const uint32_t b = ptr[(m.p0 >> 5) & 31u];
    const int s0 = static_cast<int>((m.p0 >> 10) & 31u);
    const uint32_t hi = a >> s0;
    const uint32_t t7 = __funnelshift_r(b, a, s0);
    const uint32_t t3 = __funnelshift_r(t7, hi, 10);
    w7 = t7 & 0xffffu;
    w6 = bfe16_const<3>(t7);
    w5 = bfe16_const<5>(t7);
    w4 = bfe16_const<8>(t7);
    w3 = t3 & 0xffffu;
    w2 = bfe16_const<3>(t3);
    w1 = bfe16_const<5>(t3);
    w0 = bfe16_const<8>(t3);
  } else if constexpr (HALF_K && BITS == 3) {
    const uint32_t lo7 = m.p0 & 31u;
    const uint32_t hi7 = (m.p0 >> 5) & 31u;
    const uint32_t s7 = (m.p0 >> 10) & 31u;
    const uint32_t lo3 = (m.p0 >> 15) & 31u;
    const uint32_t hi3 = (m.p0 >> 20) & 31u;
    const uint32_t s3 = (m.p0 >> 25) & 31u;
    const uint32_t t7 = __funnelshift_r(ptr[hi7], ptr[lo7], s7);
    w7 = t7 & 0xffffu;
    w6 = bfe16_const<4>(t7);
    w5 = bfe16_const<7>(t7);
    w4 = bfe16_const<11>(t7);
    const uint32_t t3 = __funnelshift_r(ptr[hi3], ptr[lo3], s3);
    w3 = t3 & 0xffffu;
    w2 = bfe16_const<4>(t3);
    w1 = bfe16_const<7>(t3);
    w0 = bfe16_const<11>(t3);
  } else if constexpr (!HALF_K && BITS == 1) {
    const int t_offset = static_cast<int>(m.p0) << 3;
    const uint32_t i1 = static_cast<uint32_t>(t_offset >> 5);
    const uint32_t i0 = (i1 + 7u) & 7u;
    const uint32_t a = ptr[i0];
    uint32_t b = ptr[i1];
    b = __funnelshift_r(b, a, (~t_offset) & 24);
    w7 = b & 0xffffu;
    w6 = bfe16_const<1>(b);
    w5 = bfe16_const<2>(b);
    w4 = bfe16_const<3>(b);
    w3 = bfe16_const<4>(b);
    w2 = bfe16_const<5>(b);
    w1 = bfe16_const<6>(b);
    w0 = bfe16_const<7>(b);
  } else if constexpr (!HALF_K && BITS == 2) {
    const int t_offset = static_cast<int>(m.p0) << 3;
    const uint32_t i1 = static_cast<uint32_t>(t_offset >> 4);
    const uint32_t i0 = (i1 + 15u) & 15u;
    const uint32_t a = ptr[i0];
    uint32_t b = ptr[i1];
    b = __funnelshift_r(b, a, ((~t_offset) & 8) << 1);
    w7 = b & 0xffffu;
    w6 = bfe16_const<2>(b);
    w5 = bfe16_const<4>(b);
    w4 = bfe16_const<6>(b);
    w3 = bfe16_const<8>(b);
    w2 = bfe16_const<10>(b);
    w1 = bfe16_const<12>(b);
    w0 = bfe16_const<14>(b);
  } else if constexpr (!HALF_K && BITS == 3) {
    const uint32_t a = ptr[m.p0 & 31u];
    const uint32_t b = ptr[(m.p0 >> 5) & 31u];
    const int s0 = static_cast<int>((m.p0 >> 10) & 31u);
    const uint32_t hi = a >> s0;
    const uint32_t t7 = __funnelshift_r(b, a, s0);
    const uint32_t t3 = __funnelshift_r(t7, hi, 12);
    w7 = t7 & 0xffffu;
    w6 = bfe16_const<3>(t7);
    w5 = bfe16_const<6>(t7);
    w4 = bfe16_const<9>(t7);
    w3 = t3 & 0xffffu;
    w2 = bfe16_const<3>(t3);
    w1 = bfe16_const<6>(t3);
    w0 = bfe16_const<9>(t3);
  } else if constexpr (!HALF_K && BITS == 4) {
    const uint32_t i1 = m.p0;
    const uint32_t i0 = (i1 + 31u) & 31u;
    const uint32_t a = ptr[i0];
    const uint32_t b = ptr[i1];
    const uint32_t s = __funnelshift_r(b, a, 20);
    w7 = b & 0xffffu;
    w6 = bfe16_const<4>(b);
    w5 = bfe16_const<8>(b);
    w4 = bfe16_const<12>(b);
    w3 = bfe16_const<16>(b);
    w2 = s & 0xffffu;
    w1 = bfe16_const<4>(s);
    w0 = bfe16_const<8>(s);
  } else if constexpr (!HALF_K && BITS == 5) {
    const uint32_t u0 = ptr[m.p0 & 63u];
    const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
    const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
    const int sh = static_cast<int>((m.p0 >> 18) & 31u);
    const uint32_t lo = __funnelshift_r(u2, u1, sh);
    const uint32_t mid = __funnelshift_r(u1, u0, sh);
    const uint32_t m0 = __funnelshift_r(lo, mid, 20);
    w7 = lo & 0xffffu;
    w6 = bfe16_const<5>(lo);
    w5 = bfe16_const<10>(lo);
    w4 = bfe16_const<15>(lo);
    w3 = m0 & 0xffffu;
    w2 = bfe16_const<5>(m0);
    w1 = bfe16_const<10>(m0);
    w0 = bfe16_const<15>(m0);
  } else if constexpr (!HALF_K && BITS == 6) {
    const uint32_t u0 = ptr[m.p0 & 63u];
    const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
    const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
    const int sh = static_cast<int>((m.p0 >> 18) & 31u);
    const uint32_t lo = __funnelshift_r(u2, u1, sh);
    const uint32_t mid = __funnelshift_r(u1, u0, sh);
    const uint32_t m0 = __funnelshift_r(lo, mid, 18);
    w7 = lo & 0xffffu;
    w6 = bfe16_const<6>(lo);
    w5 = bfe16_const<12>(lo);
    w4 = m0 & 0xffffu;
    w3 = bfe16_const<6>(m0);
    w2 = bfe16_const<12>(m0);
    w1 = bfe16_const<4>(mid);
    w0 = bfe16_const<10>(mid);
  }

  f00 = decode_mul1_2(w0, w1);
  f01 = decode_mul1_2(w2, w3);
  f10 = decode_mul1_2(w4, w5);
  f11 = decode_mul1_2(w6, w7);
}

// Orthonormal 128-point Sylvester Fast Walsh-Hadamard Transform across 1 warp.
__device__ __forceinline__ void fwht128_warp_4elem(
    float& v0, float& v1, float& v2, float& v3, int lane) {
#pragma unroll
  for (int stride = 1; stride < 32; stride <<= 1) {
    const float p0 = __shfl_xor_sync(0xffffffffu, v0, stride);
    const float p1 = __shfl_xor_sync(0xffffffffu, v1, stride);
    const float p2 = __shfl_xor_sync(0xffffffffu, v2, stride);
    const float p3 = __shfl_xor_sync(0xffffffffu, v3, stride);
    const bool upper = (lane & stride) != 0;
    v0 = upper ? (p0 - v0) : (v0 + p0);
    v1 = upper ? (p1 - v1) : (v1 + p1);
    v2 = upper ? (p2 - v2) : (v2 + p2);
    v3 = upper ? (p3 - v3) : (v3 + p3);
  }
  const float a0 = v0 + v1;
  const float a1 = v0 - v1;
  const float a2 = v2 + v3;
  const float a3 = v2 - v3;
  v0 = (a0 + a2) * kInvSqrt128;
  v1 = (a1 + a3) * kInvSqrt128;
  v2 = (a0 - a2) * kInvSqrt128;
  v3 = (a1 - a3) * kInvSqrt128;
}

}  // namespace onecat::exl3
#endif
