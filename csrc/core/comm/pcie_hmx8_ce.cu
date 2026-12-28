// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Hierarchical PCIe P2P Copy-Engine H-MX8 AllReduce & AllGather (SM70).
//
// Activated strictly for eager large payloads (>= 512 KiB) on verified direct PCIe P2P groups
// (`all_p2p && !has_nvlink_p2p`, TP2/TP4): WHT64 Hadamard rotation + MXINT8 micro-block (64 elems)
// gives 1.94x (FP16) / 3.88x (FP32) wire compression over Copy-Engine P2P DMA (`cudaMemcpyAsync`)
// along hierarchical PIX -> PXB -> PXB -> PIX routes with 0-ULP cross-rank parity and lmem == 0.
#include "comm/nvlink_comm_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace onecat::comm {

namespace {

constexpr int kHmxBlockElems = 64;
constexpr int kHmxWarpsPerCta = 8;
constexpr int kHmxThreadsPerCta = kHmxWarpsPerCta * 32;  // 256
constexpr int kHmxMaxGridBlocks = 320;
constexpr size_t kHmxMinBytes = 512u * 1024u;

constexpr size_t kHmxMaxChunkBlocks = 131072u;  // 8,388,608 elems (16 MiB FP16)
constexpr size_t kHmxMaxHalfBlocks = (kHmxMaxChunkBlocks + 1u) / 2u;
constexpr size_t kHmxMaxQuarterBlocks = (kHmxMaxChunkBlocks + 3u) / 4u;

constexpr size_t hmx_align256(size_t n) { return (n + 255u) & ~size_t(255u); }
constexpr size_t hmx_packet_bytes(size_t num_blocks) {
  return num_blocks == 0u ? 0u : hmx_align256(num_blocks * 66u);
}

constexpr size_t kHmxMaxHalfPktBytes = hmx_packet_bytes(kHmxMaxHalfBlocks);
constexpr size_t kHmxMaxQuarterPktBytes = hmx_packet_bytes(kHmxMaxQuarterBlocks);

enum HmxStage : int {
  kStageRsPix = 0,
  kStageRsPxb = 1,
  kStageAgPxb = 2,
  kStageAgPix = 3,
  kNumStages = 4,
};

constexpr int kHmxNumEpochs = 2;
constexpr size_t kHmxFlagsBytes = hmx_align256(kHmxNumEpochs * kNumStages * sizeof(uint32_t));

constexpr size_t kHmxOffFlags = 0u;
constexpr size_t kHmxOffSend = kHmxOffFlags + kHmxFlagsBytes;
constexpr size_t kHmxOffRsPix = kHmxOffSend + kHmxMaxHalfPktBytes;
constexpr size_t kHmxOffRsPxb = kHmxOffRsPix + kHmxNumEpochs * kHmxMaxHalfPktBytes;
constexpr size_t kHmxOffAgPxb = kHmxOffRsPxb + kHmxNumEpochs * kHmxMaxQuarterPktBytes;
constexpr size_t kHmxOffAgPix = kHmxOffAgPxb + kHmxNumEpochs * kHmxMaxQuarterPktBytes;
constexpr size_t kHmxWorkspaceBytes =
    kHmxOffAgPix + kHmxNumEpochs * (2u * kHmxMaxQuarterPktBytes);

template <typename T>
__device__ __forceinline__ void hmx_load_pair(const T* __restrict__ src, int pair_idx,
                                              float& a, float& b);

template <>
__device__ __forceinline__ void hmx_load_pair<__half>(const __half* __restrict__ src, int pair_idx,
                                                      float& a, float& b) {
  const __half2 v = reinterpret_cast<const __half2*>(src)[pair_idx];
  a = __half2float(v.x);
  b = __half2float(v.y);
}

template <>
__device__ __forceinline__ void hmx_load_pair<float>(const float* __restrict__ src, int pair_idx,
                                                     float& a, float& b) {
  const float2 v = reinterpret_cast<const float2*>(src)[pair_idx];
  a = v.x;
  b = v.y;
}

template <typename T>
__device__ __forceinline__ void hmx_store_pair(T* __restrict__ dst, int pair_idx, float a, float b);

template <>
__device__ __forceinline__ void hmx_store_pair<__half>(__half* __restrict__ dst, int pair_idx,
                                                       float a, float b) {
  reinterpret_cast<__half2*>(dst)[pair_idx] = __floats2half2_rn(a, b);
}

template <>
__device__ __forceinline__ void hmx_store_pair<float>(float* __restrict__ dst, int pair_idx,
                                                      float a, float b) {
  reinterpret_cast<float2*>(dst)[pair_idx] = make_float2(a, b);
}

__device__ __forceinline__ void hmx_wht64_warp(float& a, float& b, int lane) {
  const float t = a;
  a = t + b;
  b = t - b;
#pragma unroll
  for (int delta = 1; delta <= 16; delta <<= 1) {
    const float oa = __shfl_xor_sync(0xffffffffu, a, delta);
    const float ob = __shfl_xor_sync(0xffffffffu, b, delta);
    const bool hi = (lane & delta) != 0;
    a = hi ? (oa - a) : (a + oa);
    b = hi ? (ob - b) : (b + ob);
  }
  a *= 0.125f;
  b *= 0.125f;
}

__device__ __forceinline__ void hmx_quant64_warp(float a, float b, int lane, int blk,
                                                 int8_t* __restrict__ dst_q,
                                                 __half* __restrict__ dst_s,
                                                 float& deq_a, float& deq_b) {
  float amax = fmaxf(fabsf(a), fabsf(b));
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
  }
  __half scale_h = __float2half_rn(amax * (1.0f / 127.0f));
  float scale_f = __half2float(scale_h);
  if (amax > 0.0f && scale_f == 0.0f) {
    scale_h = __ushort_as_half(0x0001u);
    scale_f = __half2float(scale_h);
  }
  const float inv_s = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;
  const int qa = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, a * inv_s)));
  const int qb = __float2int_rn(fmaxf(-127.0f, fminf(127.0f, b * inv_s)));
  const uint16_t packed = static_cast<uint16_t>(static_cast<uint8_t>(qa)) |
                          (static_cast<uint16_t>(static_cast<uint8_t>(qb)) << 8);
  reinterpret_cast<uint16_t*>(dst_q)[blk * 32 + lane] = packed;
  if (lane == 0) dst_s[blk] = scale_h;
  deq_a = static_cast<float>(qa) * scale_f;
  deq_b = static_cast<float>(qb) * scale_f;
}

__device__ __forceinline__ void hmx_dequant64_warp(const int8_t* __restrict__ src_q,
                                                   const __half* __restrict__ src_s, int lane,
                                                   int blk, float& a, float& b) {
  const uint16_t packed = reinterpret_cast<const uint16_t*>(src_q)[blk * 32 + lane];
  const int qa = static_cast<int8_t>(packed & 0xffu);
  const int qb = static_cast<int8_t>(packed >> 8);
  const float scale_f = __half2float(src_s[blk]);
  a = static_cast<float>(qa) * scale_f;
  b = static_cast<float>(qb) * scale_f;
}

__global__ void __launch_bounds__(32, 1)
hmx8_signal_kernel(uint32_t* flag_ptr, uint32_t seq) {
  if (threadIdx.x == 0) {
    st_release_sys_u32(flag_ptr, seq);
  }
}

__global__ void __launch_bounds__(32, 1)
hmx8_wait_kernel(const P2PDevTable* __restrict__ tbl, const uint32_t* flag_ptr, uint32_t seq) {
  if (threadIdx.x == 0) {
    uint32_t misses = 0u;
    while (static_cast<int32_t>(ld_acquire_sys_u32(flag_ptr) - seq) < 0) {
      spin_miss(tbl, misses);
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(kHmxThreadsPerCta)
hmx8_encode_kernel(const T* __restrict__ src, int8_t* __restrict__ dst_q,
                   __half* __restrict__ dst_s, int num_blocks) {
  const int warp_id = (blockIdx.x * kHmxWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kHmxWarpsPerCta;
  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    float a, b, da, db;
    hmx_load_pair(src, blk * 32 + lane, a, b);
    hmx_wht64_warp(a, b, lane);
    hmx_quant64_warp(a, b, lane, blk, dst_q, dst_s, da, db);
  }
}

template <typename T>
__global__ void __launch_bounds__(kHmxThreadsPerCta)
hmx8_decode_kernel(const int8_t* __restrict__ src_q, const __half* __restrict__ src_s,
                   T* __restrict__ dst, int num_blocks) {
  const int warp_id = (blockIdx.x * kHmxWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kHmxWarpsPerCta;
  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    float a, b;
    hmx_dequant64_warp(src_q, src_s, lane, blk, a, b);
    hmx_wht64_warp(a, b, lane);
    hmx_store_pair(dst, blk * 32 + lane, a, b);
  }
}

__global__ void __launch_bounds__(kHmxThreadsPerCta)
hmx8_encode_local_fp16_kernel(const __half* __restrict__ src, int8_t* __restrict__ dst_q,
                              __half* __restrict__ dst_s, __half* __restrict__ out,
                              int num_blocks) {
  const int warp_id = (blockIdx.x * kHmxWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kHmxWarpsPerCta;
  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    float a, b, da, db;
    hmx_load_pair(src, blk * 32 + lane, a, b);
    hmx_wht64_warp(a, b, lane);
    hmx_quant64_warp(a, b, lane, blk, dst_q, dst_s, da, db);
    hmx_wht64_warp(da, db, lane);
    hmx_store_pair(out, blk * 32 + lane, da, db);
  }
}

template <typename T>
__global__ void __launch_bounds__(kHmxThreadsPerCta)
hmx8_reduce_tp2_final_kernel(const T* __restrict__ local_src, const int8_t* __restrict__ peer_q,
                             const __half* __restrict__ peer_s, int8_t* __restrict__ send_q,
                             __half* __restrict__ send_s, T* __restrict__ out_dst, int num_blocks) {
  const int warp_id = (blockIdx.x * kHmxWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kHmxWarpsPerCta;
  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    float la, lb, pa, pb, da, db;
    hmx_load_pair(local_src, blk * 32 + lane, la, lb);
    hmx_wht64_warp(la, lb, lane);
    hmx_dequant64_warp(peer_q, peer_s, lane, blk, pa, pb);
    hmx_quant64_warp(la + pa, lb + pb, lane, blk, send_q, send_s, da, db);
    hmx_wht64_warp(da, db, lane);
    hmx_store_pair(out_dst, blk * 32 + lane, da, db);
  }
}

template <typename T>
__global__ void __launch_bounds__(kHmxThreadsPerCta)
hmx8_reduce_pix_tp4_kernel(const T* __restrict__ local_src, const int8_t* __restrict__ peer_q,
                           const __half* __restrict__ peer_s, float* __restrict__ keep_fp32,
                           int8_t* __restrict__ send_q, __half* __restrict__ send_s, int split_blk,
                           int total_half_blocks, bool keep_first) {
  const int warp_id = (blockIdx.x * kHmxWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kHmxWarpsPerCta;
  auto* keep2 = reinterpret_cast<float2*>(keep_fp32);
  for (int blk = warp_id; blk < total_half_blocks; blk += stride) {
    float la, lb, pa, pb;
    hmx_load_pair(local_src, blk * 32 + lane, la, lb);
    hmx_wht64_warp(la, lb, lane);
    hmx_dequant64_warp(peer_q, peer_s, lane, blk, pa, pb);
    const float sa = la + pa;
    const float sb = lb + pb;
    const bool is_first = blk < split_blk;
    if (is_first == keep_first) {
      const int kblk = keep_first ? blk : (blk - split_blk);
      keep2[kblk * 32 + lane] = make_float2(sa, sb);
    } else {
      const int sblk = keep_first ? (blk - split_blk) : blk;
      float da, db;
      hmx_quant64_warp(sa, sb, lane, sblk, send_q, send_s, da, db);
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(kHmxThreadsPerCta)
hmx8_reduce_pxb_final_kernel(const float* __restrict__ keep_fp32, const int8_t* __restrict__ peer_q,
                             const __half* __restrict__ peer_s, int8_t* __restrict__ send_q,
                             __half* __restrict__ send_s, T* __restrict__ out_dst, int num_blocks) {
  const int warp_id = (blockIdx.x * kHmxWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kHmxWarpsPerCta;
  const auto* keep2 = reinterpret_cast<const float2*>(keep_fp32);
  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    const float2 lv = keep2[blk * 32 + lane];
    float pa, pb, da, db;
    hmx_dequant64_warp(peer_q, peer_s, lane, blk, pa, pb);
    hmx_quant64_warp(lv.x + pa, lv.y + pb, lane, blk, send_q, send_s, da, db);
    hmx_wht64_warp(da, db, lane);
    hmx_store_pair(out_dst, blk * 32 + lane, da, db);
  }
}

template <typename T>
__global__ void __launch_bounds__(kHmxThreadsPerCta)
hmx8_encode_2q_kernel(const T* __restrict__ src0, const T* __restrict__ src1,
                      int8_t* __restrict__ dst_q, __half* __restrict__ dst_s,
                      int q_blocks) {
  const int warp_id = (blockIdx.x * kHmxWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kHmxWarpsPerCta;
  const int total = 2 * q_blocks;
  for (int blk = warp_id; blk < total; blk += stride) {
    const bool second = blk >= q_blocks;
    const T* src = second ? src1 : src0;
    const int sblk = second ? (blk - q_blocks) : blk;
    float a, b, da, db;
    hmx_load_pair(src, sblk * 32 + lane, a, b);
    hmx_wht64_warp(a, b, lane);
    hmx_quant64_warp(a, b, lane, blk, dst_q, dst_s, da, db);
  }
}

template <typename T>
__global__ void __launch_bounds__(kHmxThreadsPerCta)
hmx8_reduce_tp2_rs_final_kernel(const T* __restrict__ local_src,
                                const int8_t* __restrict__ peer_q,
                                const __half* __restrict__ peer_s,
                                T* __restrict__ out_dst, int num_blocks) {
  const int warp_id = (blockIdx.x * kHmxWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kHmxWarpsPerCta;
  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    float la, lb, pa, pb;
    hmx_load_pair(local_src, blk * 32 + lane, la, lb);
    hmx_wht64_warp(la, lb, lane);
    hmx_dequant64_warp(peer_q, peer_s, lane, blk, pa, pb);
    float sa = la + pa;
    float sb = lb + pb;
    hmx_wht64_warp(sa, sb, lane);
    hmx_store_pair(out_dst, blk * 32 + lane, sa, sb);
  }
}

template <typename T>
__global__ void __launch_bounds__(kHmxThreadsPerCta)
hmx8_reduce_pix_tp4_rs_kernel(const T* __restrict__ src0, const T* __restrict__ src1,
                              const int8_t* __restrict__ peer_q,
                              const __half* __restrict__ peer_s,
                              float* __restrict__ keep_fp32,
                              int8_t* __restrict__ send_q, __half* __restrict__ send_s,
                              int q_blocks, bool keep_first) {
  const int warp_id = (blockIdx.x * kHmxWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kHmxWarpsPerCta;
  const int total = 2 * q_blocks;
  auto* keep2 = reinterpret_cast<float2*>(keep_fp32);
  for (int blk = warp_id; blk < total; blk += stride) {
    const bool is_first = blk < q_blocks;
    const T* src = is_first ? src0 : src1;
    const int sblk = is_first ? blk : (blk - q_blocks);
    float la, lb, pa, pb;
    hmx_load_pair(src, sblk * 32 + lane, la, lb);
    hmx_wht64_warp(la, lb, lane);
    hmx_dequant64_warp(peer_q, peer_s, lane, blk, pa, pb);
    const float sa = la + pa;
    const float sb = lb + pb;
    if (is_first == keep_first) {
      keep2[sblk * 32 + lane] = make_float2(sa, sb);
    } else {
      float da, db;
      hmx_quant64_warp(sa, sb, lane, sblk, send_q, send_s, da, db);
    }
  }
}

template <typename T>
__global__ void __launch_bounds__(kHmxThreadsPerCta)
hmx8_reduce_pxb_rs_final_kernel(const float* __restrict__ keep_fp32,
                                const int8_t* __restrict__ peer_q,
                                const __half* __restrict__ peer_s,
                                T* __restrict__ out_dst, int num_blocks) {
  const int warp_id = (blockIdx.x * kHmxWarpsPerCta) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * kHmxWarpsPerCta;
  const auto* keep2 = reinterpret_cast<const float2*>(keep_fp32);
  for (int blk = warp_id; blk < num_blocks; blk += stride) {
    const float2 lv = keep2[blk * 32 + lane];
    float pa, pb;
    hmx_dequant64_warp(peer_q, peer_s, lane, blk, pa, pb);
    float sa = lv.x + pa;
    float sb = lv.y + pb;
    hmx_wht64_warp(sa, sb, lane);
    hmx_store_pair(out_dst, blk * 32 + lane, sa, sb);
  }
}

inline int hmx_grid(size_t num_blocks) {
  const int needed = static_cast<int>((num_blocks + kHmxWarpsPerCta - 1u) / kHmxWarpsPerCta);
  return std::max(1, std::min(needed, kHmxMaxGridBlocks));
}

using Hmx8State = P2PGroup::Hmx8State;

inline uint32_t* hmx_flag(const Hmx8State& st, int peer, int epoch, HmxStage stage) {
  auto* base = reinterpret_cast<uint32_t*>(st.peer_bases[peer] + kHmxOffFlags);
  return base + epoch * kNumStages + static_cast<int>(stage);
}

inline char* hmx_send(const Hmx8State& st, int self) {
  return st.peer_bases[self] + kHmxOffSend;
}
inline char* hmx_rs_pix(const Hmx8State& st, int peer, int epoch) {
  return st.peer_bases[peer] + kHmxOffRsPix + epoch * kHmxMaxHalfPktBytes;
}
inline char* hmx_rs_pxb(const Hmx8State& st, int peer, int epoch) {
  return st.peer_bases[peer] + kHmxOffRsPxb + epoch * kHmxMaxQuarterPktBytes;
}
inline char* hmx_ag_pxb(const Hmx8State& st, int peer, int epoch) {
  return st.peer_bases[peer] + kHmxOffAgPxb + epoch * kHmxMaxQuarterPktBytes;
}
inline char* hmx_ag_pix(const Hmx8State& st, int peer, int epoch, int sub) {
  return st.peer_bases[peer] + kHmxOffAgPix + (epoch * 2 + sub) * kHmxMaxQuarterPktBytes;
}
inline void hmx_split_pkt(char* base, size_t n, int8_t*& q, __half*& s) {
  q = reinterpret_cast<int8_t*>(base);
  s = reinterpret_cast<__half*>(base + n * 64u);
}

template <typename T>
OnecatStatus run_hmx8_ar_tp2(P2PGroup& g, int self, const T* inp, T* out, size_t chunk_blocks,
                             cudaStream_t stream) {
  Hmx8State& st = g.hmx8;
  const P2PDevTable* tbl = g.dev_tables[self];
  const int lrank = st.logical_rank[self];
  const int pix_peer = st.pix_order[lrank ^ 1];
  const uint32_t seq = ++st.seq[self];
  const int ep = static_cast<int>(seq & 1u);

  const size_t h_len[2] = {(chunk_blocks + 1u) / 2u, chunk_blocks - (chunk_blocks + 1u) / 2u};
  const size_t h_start[2] = {0u, h_len[0]};
  const int own_h = lrank;
  const int send_h = lrank ^ 1;
  int8_t *sq = nullptr, *pq = nullptr;
  __half *ss = nullptr, *ps = nullptr;

  if (h_len[send_h] > 0u) {
    hmx_split_pkt(hmx_send(st, self), h_len[send_h], sq, ss);
    hmx8_encode_kernel<T><<<hmx_grid(h_len[send_h]), kHmxThreadsPerCta, 0, stream>>>(
        inp + h_start[send_h] * kHmxBlockElems, sq, ss, static_cast<int>(h_len[send_h]));
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(hmx_rs_pix(st, pix_peer, ep), hmx_send(st, self),
                                      hmx_packet_bytes(h_len[send_h]), cudaMemcpyDeviceToDevice,
                                      stream));
  }
  hmx8_signal_kernel<<<1, 32, 0, stream>>>(hmx_flag(st, pix_peer, ep, kStageRsPix), seq);
  hmx8_wait_kernel<<<1, 32, 0, stream>>>(tbl, hmx_flag(st, self, ep, kStageRsPix), seq);

  if (h_len[own_h] > 0u) {
    hmx_split_pkt(hmx_rs_pix(st, self, ep), h_len[own_h], pq, ps);
    hmx_split_pkt(hmx_send(st, self), h_len[own_h], sq, ss);
    hmx8_reduce_tp2_final_kernel<T><<<hmx_grid(h_len[own_h]), kHmxThreadsPerCta, 0, stream>>>(
        inp + h_start[own_h] * kHmxBlockElems, pq, ps, sq, ss,
        out + h_start[own_h] * kHmxBlockElems, static_cast<int>(h_len[own_h]));
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(hmx_ag_pix(st, pix_peer, ep, 0), hmx_send(st, self),
                                      hmx_packet_bytes(h_len[own_h]), cudaMemcpyDeviceToDevice,
                                      stream));
  }
  hmx8_signal_kernel<<<1, 32, 0, stream>>>(hmx_flag(st, pix_peer, ep, kStageAgPix), seq);
  hmx8_wait_kernel<<<1, 32, 0, stream>>>(tbl, hmx_flag(st, self, ep, kStageAgPix), seq);

  if (h_len[send_h] > 0u) {
    hmx_split_pkt(hmx_ag_pix(st, self, ep, 0), h_len[send_h], pq, ps);
    hmx8_decode_kernel<T><<<hmx_grid(h_len[send_h]), kHmxThreadsPerCta, 0, stream>>>(
        pq, ps, out + h_start[send_h] * kHmxBlockElems, static_cast<int>(h_len[send_h]));
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

template <typename T>
OnecatStatus run_hmx8_ar_tp4(P2PGroup& g, int self, const T* inp, T* out, size_t chunk_blocks,
                             cudaStream_t stream) {
  Hmx8State& st = g.hmx8;
  const P2PDevTable* tbl = g.dev_tables[self];
  const int lrank = st.logical_rank[self];
  const int pix_peer = st.pix_order[lrank ^ 1];
  const int pxb_peer = st.pix_order[lrank ^ 2];
  const uint32_t seq = ++st.seq[self];
  const int ep = static_cast<int>(seq & 1u);

  const size_t base_q = chunk_blocks / 4u;
  const size_t rem_q = chunk_blocks % 4u;
  size_t q_len[4], q_start[4];
  size_t acc = 0u;
  for (int i = 0; i < 4; ++i) {
    q_start[i] = acc;
    q_len[i] = base_q + (static_cast<size_t>(i) < rem_q ? 1u : 0u);
    acc += q_len[i];
  }
  const size_t h_start[2] = {q_start[0], q_start[2]};
  const size_t h_len[2] = {q_len[0] + q_len[1], q_len[2] + q_len[3]};
  const int own_h = lrank & 1;
  const int other_h = own_h ^ 1;
  const bool keep_first = lrank < 2;
  const int q_first = own_h * 2;
  const int q_second = own_h * 2 + 1;
  const int q_keep = keep_first ? q_first : q_second;
  const int q_send = keep_first ? q_second : q_first;
  const int peer_q0 = other_h * 2;
  const int peer_q1 = other_h * 2 + 1;

  int8_t *sq = nullptr, *pq = nullptr;
  __half *ss = nullptr, *ps = nullptr;

  if (h_len[other_h] > 0u) {
    hmx_split_pkt(hmx_send(st, self), h_len[other_h], sq, ss);
    hmx8_encode_kernel<T><<<hmx_grid(h_len[other_h]), kHmxThreadsPerCta, 0, stream>>>(
        inp + h_start[other_h] * kHmxBlockElems, sq, ss, static_cast<int>(h_len[other_h]));
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(hmx_rs_pix(st, pix_peer, ep), hmx_send(st, self),
                                      hmx_packet_bytes(h_len[other_h]), cudaMemcpyDeviceToDevice,
                                      stream));
  }
  hmx8_signal_kernel<<<1, 32, 0, stream>>>(hmx_flag(st, pix_peer, ep, kStageRsPix), seq);
  hmx8_wait_kernel<<<1, 32, 0, stream>>>(tbl, hmx_flag(st, self, ep, kStageRsPix), seq);

  if (h_len[own_h] > 0u) {
    hmx_split_pkt(hmx_rs_pix(st, self, ep), h_len[own_h], pq, ps);
    hmx_split_pkt(hmx_send(st, self), q_len[q_send], sq, ss);
    hmx8_reduce_pix_tp4_kernel<T><<<hmx_grid(h_len[own_h]), kHmxThreadsPerCta, 0, stream>>>(
        inp + h_start[own_h] * kHmxBlockElems, pq, ps, st.local_fp32_accum[self], sq, ss,
        static_cast<int>(q_len[q_first]), static_cast<int>(h_len[own_h]), keep_first);
  }

  if (q_len[q_send] > 0u) {
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(hmx_rs_pxb(st, pxb_peer, ep), hmx_send(st, self),
                                      hmx_packet_bytes(q_len[q_send]), cudaMemcpyDeviceToDevice,
                                      stream));
  }
  hmx8_signal_kernel<<<1, 32, 0, stream>>>(hmx_flag(st, pxb_peer, ep, kStageRsPxb), seq);
  hmx8_wait_kernel<<<1, 32, 0, stream>>>(tbl, hmx_flag(st, self, ep, kStageRsPxb), seq);

  if (q_len[q_keep] > 0u) {
    hmx_split_pkt(hmx_rs_pxb(st, self, ep), q_len[q_keep], pq, ps);
    hmx_split_pkt(hmx_send(st, self), q_len[q_keep], sq, ss);
    hmx8_reduce_pxb_final_kernel<T><<<hmx_grid(q_len[q_keep]), kHmxThreadsPerCta, 0, stream>>>(
        st.local_fp32_accum[self], pq, ps, sq, ss, out + q_start[q_keep] * kHmxBlockElems,
        static_cast<int>(q_len[q_keep]));
  }

  if (q_len[q_keep] > 0u) {
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(hmx_ag_pxb(st, pxb_peer, ep), hmx_send(st, self),
                                      hmx_packet_bytes(q_len[q_keep]), cudaMemcpyDeviceToDevice,
                                      stream));
  }
  hmx8_signal_kernel<<<1, 32, 0, stream>>>(hmx_flag(st, pxb_peer, ep, kStageAgPxb), seq);
  hmx8_wait_kernel<<<1, 32, 0, stream>>>(tbl, hmx_flag(st, self, ep, kStageAgPxb), seq);

  const char* src_first = keep_first ? hmx_send(st, self) : hmx_ag_pxb(st, self, ep);
  const char* src_second = keep_first ? hmx_ag_pxb(st, self, ep) : hmx_send(st, self);
  if (q_len[q_first] > 0u) {
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(hmx_ag_pix(st, pix_peer, ep, 0), src_first,
                                      hmx_packet_bytes(q_len[q_first]), cudaMemcpyDeviceToDevice,
                                      stream));
  }
  if (q_len[q_second] > 0u) {
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(hmx_ag_pix(st, pix_peer, ep, 1), src_second,
                                      hmx_packet_bytes(q_len[q_second]), cudaMemcpyDeviceToDevice,
                                      stream));
  }
  hmx8_signal_kernel<<<1, 32, 0, stream>>>(hmx_flag(st, pix_peer, ep, kStageAgPix), seq);

  if (q_len[q_send] > 0u) {
    hmx_split_pkt(hmx_ag_pxb(st, self, ep), q_len[q_send], pq, ps);
    hmx8_decode_kernel<T><<<hmx_grid(q_len[q_send]), kHmxThreadsPerCta, 0, stream>>>(
        pq, ps, out + q_start[q_send] * kHmxBlockElems, static_cast<int>(q_len[q_send]));
  }
  hmx8_wait_kernel<<<1, 32, 0, stream>>>(tbl, hmx_flag(st, self, ep, kStageAgPix), seq);
  if (q_len[peer_q0] > 0u) {
    hmx_split_pkt(hmx_ag_pix(st, self, ep, 0), q_len[peer_q0], pq, ps);
    hmx8_decode_kernel<T><<<hmx_grid(q_len[peer_q0]), kHmxThreadsPerCta, 0, stream>>>(
        pq, ps, out + q_start[peer_q0] * kHmxBlockElems, static_cast<int>(q_len[peer_q0]));
  }
  if (q_len[peer_q1] > 0u) {
    hmx_split_pkt(hmx_ag_pix(st, self, ep, 1), q_len[peer_q1], pq, ps);
    hmx8_decode_kernel<T><<<hmx_grid(q_len[peer_q1]), kHmxThreadsPerCta, 0, stream>>>(
        pq, ps, out + q_start[peer_q1] * kHmxBlockElems, static_cast<int>(q_len[peer_q1]));
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

template <typename T>
OnecatStatus run_hmx8_rs_tp2(P2PGroup& g, int self, const T* inp_base, T* out_base,
                             size_t recv_count, size_t off_blocks, size_t nblk,
                             cudaStream_t stream) {
  Hmx8State& st = g.hmx8;
  const P2PDevTable* tbl = g.dev_tables[self];
  const int lrank = st.logical_rank[self];
  const int pix_peer = st.pix_order[lrank ^ 1];
  const uint32_t seq = ++st.seq[self];
  const int ep = static_cast<int>(seq & 1u);
  const size_t eoff = off_blocks * kHmxBlockElems;
  int8_t *sq = nullptr, *pq = nullptr;
  __half *ss = nullptr, *ps = nullptr;

  hmx_split_pkt(hmx_send(st, self), nblk, sq, ss);
  hmx8_encode_kernel<T><<<hmx_grid(nblk), kHmxThreadsPerCta, 0, stream>>>(
      inp_base + static_cast<size_t>(pix_peer) * recv_count + eoff, sq, ss,
      static_cast<int>(nblk));
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(hmx_rs_pix(st, pix_peer, ep), hmx_send(st, self),
                                    hmx_packet_bytes(nblk), cudaMemcpyDeviceToDevice, stream));
  hmx8_signal_kernel<<<1, 32, 0, stream>>>(hmx_flag(st, pix_peer, ep, kStageRsPix), seq);
  hmx8_wait_kernel<<<1, 32, 0, stream>>>(tbl, hmx_flag(st, self, ep, kStageRsPix), seq);

  hmx_split_pkt(hmx_rs_pix(st, self, ep), nblk, pq, ps);
  hmx8_reduce_tp2_rs_final_kernel<T><<<hmx_grid(nblk), kHmxThreadsPerCta, 0, stream>>>(
      inp_base + static_cast<size_t>(self) * recv_count + eoff, pq, ps, out_base + eoff,
      static_cast<int>(nblk));
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

template <typename T>
OnecatStatus run_hmx8_rs_tp4(P2PGroup& g, int self, const T* inp_base, T* out_base,
                             size_t recv_count, size_t off_blocks, size_t nblk,
                             cudaStream_t stream) {
  Hmx8State& st = g.hmx8;
  const P2PDevTable* tbl = g.dev_tables[self];
  const int lrank = st.logical_rank[self];
  const int pix_peer = st.pix_order[lrank ^ 1];
  const int pxb_peer = st.pix_order[lrank ^ 2];
  const uint32_t seq = ++st.seq[self];
  const int ep = static_cast<int>(seq & 1u);
  const size_t eoff = off_blocks * kHmxBlockElems;

  const int own_h = lrank & 1;
  const int other_h = own_h ^ 1;
  const bool keep_first = lrank < 2;
  // Physical rank pairs sharing `own_h`: (pix_order[own_h], pix_order[own_h + 2]).
  const int own_p0 = st.pix_order[own_h];
  const int own_p1 = st.pix_order[own_h + 2];
  const int oth_p0 = st.pix_order[other_h];
  const int oth_p1 = st.pix_order[other_h + 2];

  int8_t *sq = nullptr, *pq = nullptr;
  __half *ss = nullptr, *ps = nullptr;

  hmx_split_pkt(hmx_send(st, self), 2u * nblk, sq, ss);
  hmx8_encode_2q_kernel<T><<<hmx_grid(2u * nblk), kHmxThreadsPerCta, 0, stream>>>(
      inp_base + static_cast<size_t>(oth_p0) * recv_count + eoff,
      inp_base + static_cast<size_t>(oth_p1) * recv_count + eoff, sq, ss,
      static_cast<int>(nblk));
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(hmx_rs_pix(st, pix_peer, ep), hmx_send(st, self),
                                    hmx_packet_bytes(2u * nblk), cudaMemcpyDeviceToDevice, stream));
  hmx8_signal_kernel<<<1, 32, 0, stream>>>(hmx_flag(st, pix_peer, ep, kStageRsPix), seq);
  hmx8_wait_kernel<<<1, 32, 0, stream>>>(tbl, hmx_flag(st, self, ep, kStageRsPix), seq);

  hmx_split_pkt(hmx_rs_pix(st, self, ep), 2u * nblk, pq, ps);
  hmx_split_pkt(hmx_send(st, self), nblk, sq, ss);
  hmx8_reduce_pix_tp4_rs_kernel<T><<<hmx_grid(2u * nblk), kHmxThreadsPerCta, 0, stream>>>(
      inp_base + static_cast<size_t>(own_p0) * recv_count + eoff,
      inp_base + static_cast<size_t>(own_p1) * recv_count + eoff, pq, ps,
      st.local_fp32_accum[self], sq, ss, static_cast<int>(nblk), keep_first);

  ONECAT_CUDA_CHECK(cudaMemcpyAsync(hmx_rs_pxb(st, pxb_peer, ep), hmx_send(st, self),
                                    hmx_packet_bytes(nblk), cudaMemcpyDeviceToDevice, stream));
  hmx8_signal_kernel<<<1, 32, 0, stream>>>(hmx_flag(st, pxb_peer, ep, kStageRsPxb), seq);
  hmx8_wait_kernel<<<1, 32, 0, stream>>>(tbl, hmx_flag(st, self, ep, kStageRsPxb), seq);

  hmx_split_pkt(hmx_rs_pxb(st, self, ep), nblk, pq, ps);
  hmx8_reduce_pxb_rs_final_kernel<T><<<hmx_grid(nblk), kHmxThreadsPerCta, 0, stream>>>(
      st.local_fp32_accum[self], pq, ps, out_base + eoff, static_cast<int>(nblk));
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // namespace

OnecatStatus p2p_hmx8_init(P2PGroup& g) {
  const int32_t W = g.world_size;
  if (W != 2 && W != 4) return ONECAT_OK;
  Hmx8State& st = g.hmx8;
  st.pix_order[0] = 0;
  if (W == 2) {
    st.pix_order[1] = 1;
  } else {
    int best_peer = 1;
    int best_rank = 1 << 30;
    for (int p = 1; p < 4; ++p) {
      int pr = 0;
      if (cudaDeviceGetP2PAttribute(&pr, cudaDevP2PAttrPerformanceRank, g.device_ids[0],
                                    g.device_ids[p]) == cudaSuccess &&
          pr < best_rank) {
        best_rank = pr;
        best_peer = p;
      } else {
        (void)cudaGetLastError();
      }
    }
    st.pix_order[1] = best_peer;
    int idx = 2;
    for (int p = 1; p < 4; ++p) {
      if (p != best_peer) st.pix_order[idx++] = p;
    }
  }
  for (int i = 0; i < W; ++i) st.logical_rank[st.pix_order[i]] = i;

  for (int r = 0; r < W; ++r) {
    detail::ScopedDevice sd(g.device_ids[r]);
    ONECAT_CUDA_CHECK(sd.err);
    if (cudaMalloc(&st.peer_bases[r], kHmxWorkspaceBytes) != cudaSuccess ||
        cudaMemset(st.peer_bases[r], 0, kHmxOffFlags + kHmxFlagsBytes) != cudaSuccess) {
      (void)cudaGetLastError();
      st.release_all(g.device_ids, W);
      return ONECAT_OK;
    }
    if (W == 4) {
      const size_t acc_bytes = kHmxMaxQuarterBlocks * kHmxBlockElems * sizeof(float);
      if (cudaMalloc(&st.local_fp32_accum[r], acc_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        st.release_all(g.device_ids, W);
        return ONECAT_OK;
      }
    }
  }
  st.enabled = true;
  std::fprintf(stderr,
               "[1cat-comm] TP=%d enabled H-MX8-CE PCIe P2P collectives (pix_order=[%d,%d%s])\n",
               W, st.pix_order[0], st.pix_order[1], W == 4 ? ",..." : "");
  return ONECAT_OK;
}

void preload_comm_hmx8_module() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, hmx8_signal_kernel);
  (void)cudaFuncGetAttributes(&attr, hmx8_wait_kernel);
  (void)cudaFuncGetAttributes(&attr, hmx8_encode_kernel<__half>);
  (void)cudaFuncGetAttributes(&attr, hmx8_decode_kernel<__half>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_tp2_final_kernel<__half>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_pix_tp4_kernel<__half>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_pxb_final_kernel<__half>);
  (void)cudaFuncGetAttributes(&attr, hmx8_encode_kernel<float>);
  (void)cudaFuncGetAttributes(&attr, hmx8_decode_kernel<float>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_tp2_final_kernel<float>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_pix_tp4_kernel<float>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_pxb_final_kernel<float>);
  (void)cudaFuncGetAttributes(&attr, hmx8_encode_local_fp16_kernel);
  (void)cudaFuncGetAttributes(&attr, hmx8_encode_2q_kernel<__half>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_tp2_rs_final_kernel<__half>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_pix_tp4_rs_kernel<__half>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_pxb_rs_final_kernel<__half>);
  (void)cudaFuncGetAttributes(&attr, hmx8_encode_2q_kernel<float>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_tp2_rs_final_kernel<float>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_pix_tp4_rs_kernel<float>);
  (void)cudaFuncGetAttributes(&attr, hmx8_reduce_pxb_rs_final_kernel<float>);
}

bool p2p_hmx8_try_all_reduce(OnecatComm comm, const void* send_buf, void* recv_buf, size_t count,
                             OnecatDtype dtype, OnecatStream stream, OnecatStatus* out_status) {
  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  if (!g.hmx8.enabled || comm->has_nvlink_p2p || (W != 2 && W != 4)) return false;
  if (dtype != ONECAT_DTYPE_FP16 && dtype != ONECAT_DTYPE_FP32) return false;
  const size_t elem_b = (dtype == ONECAT_DTYPE_FP16) ? 2u : 4u;
  if ((count % kHmxBlockElems) != 0u || count * elem_b < kHmxMinBytes) return false;
  const size_t align_mask = (dtype == ONECAT_DTYPE_FP16) ? 3u : 7u;
  if (((reinterpret_cast<uintptr_t>(send_buf) | reinterpret_cast<uintptr_t>(recv_buf)) &
       align_mask) != 0u) {
    return false;
  }
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  const int self = comm->rank;
  const size_t total_blocks = count / kHmxBlockElems;
  OnecatStatus st = ONECAT_OK;
  for (size_t off = 0u; off < total_blocks && st == ONECAT_OK; off += kHmxMaxChunkBlocks) {
    const size_t nblk = std::min(kHmxMaxChunkBlocks, total_blocks - off);
    if (dtype == ONECAT_DTYPE_FP16) {
      const auto* ci = static_cast<const __half*>(send_buf) + off * kHmxBlockElems;
      auto* co = static_cast<__half*>(recv_buf) + off * kHmxBlockElems;
      st = (W == 2) ? run_hmx8_ar_tp2<__half>(g, self, ci, co, nblk, cu_stream)
                    : run_hmx8_ar_tp4<__half>(g, self, ci, co, nblk, cu_stream);
    } else {
      const auto* ci = static_cast<const float*>(send_buf) + off * kHmxBlockElems;
      auto* co = static_cast<float*>(recv_buf) + off * kHmxBlockElems;
      st = (W == 2) ? run_hmx8_ar_tp2<float>(g, self, ci, co, nblk, cu_stream)
                    : run_hmx8_ar_tp4<float>(g, self, ci, co, nblk, cu_stream);
    }
  }
  *out_status = st;
  return true;
}

bool p2p_hmx8_try_all_gather(OnecatComm comm, const void* send_buf, void* recv_buf,
                             size_t send_count, OnecatDtype dtype, OnecatStream stream,
                             OnecatStatus* out_status) {
  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  if (!g.hmx8.enabled || comm->has_nvlink_p2p || (W != 2 && W != 4)) return false;
  if (dtype != ONECAT_DTYPE_FP16 || (send_count % kHmxBlockElems) != 0u ||
      send_count * sizeof(__half) < kHmxMinBytes) {
    return false;
  }
  if (((reinterpret_cast<uintptr_t>(send_buf) | reinterpret_cast<uintptr_t>(recv_buf)) & 3u) !=
      0u) {
    return false;
  }
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  Hmx8State& st = g.hmx8;
  const int self = comm->rank;
  const P2PDevTable* tbl = g.dev_tables[self];
  const int lrank = st.logical_rank[self];
  const int pix_peer = st.pix_order[lrank ^ 1];
  const int pxb_peer = (W == 4) ? st.pix_order[lrank ^ 2] : 0;
  const int diag_peer = (W == 4) ? st.pix_order[lrank ^ 3] : 0;
  const size_t part_blocks = send_count / kHmxBlockElems;
  const size_t step = (W == 2) ? kHmxMaxHalfBlocks : kHmxMaxQuarterBlocks;
  const auto* inp_base = static_cast<const __half*>(send_buf);
  auto* out_base = static_cast<__half*>(recv_buf);

  for (size_t off = 0u; off < part_blocks; off += step) {
    const size_t n = std::min(step, part_blocks - off);
    const size_t eoff = off * kHmxBlockElems;
    const uint32_t seq = ++st.seq[self];
    const int ep = static_cast<int>(seq & 1u);
    int8_t *sq = nullptr, *pq = nullptr;
    __half *ss = nullptr, *ps = nullptr;
    hmx_split_pkt(hmx_send(st, self), n, sq, ss);
    hmx8_encode_local_fp16_kernel<<<hmx_grid(n), kHmxThreadsPerCta, 0, cu_stream>>>(
        inp_base + eoff, sq, ss, out_base + static_cast<size_t>(self) * send_count + eoff,
        static_cast<int>(n));
    if (W == 2) {
      if (cudaMemcpyAsync(hmx_ag_pix(st, pix_peer, ep, 0), hmx_send(st, self),
                          hmx_packet_bytes(n), cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
        *out_status = ONECAT_ERR_CUDA;
        return true;
      }
      hmx8_signal_kernel<<<1, 32, 0, cu_stream>>>(hmx_flag(st, pix_peer, ep, kStageAgPix), seq);
      hmx8_wait_kernel<<<1, 32, 0, cu_stream>>>(tbl, hmx_flag(st, self, ep, kStageAgPix), seq);
      hmx_split_pkt(hmx_ag_pix(st, self, ep, 0), n, pq, ps);
      hmx8_decode_kernel<__half><<<hmx_grid(n), kHmxThreadsPerCta, 0, cu_stream>>>(
          pq, ps, out_base + static_cast<size_t>(pix_peer) * send_count + eoff,
          static_cast<int>(n));
    } else {
      if (cudaMemcpyAsync(hmx_ag_pxb(st, pxb_peer, ep), hmx_send(st, self), hmx_packet_bytes(n),
                          cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
        *out_status = ONECAT_ERR_CUDA;
        return true;
      }
      hmx8_signal_kernel<<<1, 32, 0, cu_stream>>>(hmx_flag(st, pxb_peer, ep, kStageAgPxb), seq);
      hmx8_wait_kernel<<<1, 32, 0, cu_stream>>>(tbl, hmx_flag(st, self, ep, kStageAgPxb), seq);
      if (cudaMemcpyAsync(hmx_ag_pix(st, pix_peer, ep, 0), hmx_send(st, self),
                          hmx_packet_bytes(n), cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess ||
          cudaMemcpyAsync(hmx_ag_pix(st, pix_peer, ep, 1), hmx_ag_pxb(st, self, ep),
                          hmx_packet_bytes(n), cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
        *out_status = ONECAT_ERR_CUDA;
        return true;
      }
      hmx8_signal_kernel<<<1, 32, 0, cu_stream>>>(hmx_flag(st, pix_peer, ep, kStageAgPix), seq);
      hmx_split_pkt(hmx_ag_pxb(st, self, ep), n, pq, ps);
      hmx8_decode_kernel<__half><<<hmx_grid(n), kHmxThreadsPerCta, 0, cu_stream>>>(
          pq, ps, out_base + static_cast<size_t>(pxb_peer) * send_count + eoff,
          static_cast<int>(n));
      hmx8_wait_kernel<<<1, 32, 0, cu_stream>>>(tbl, hmx_flag(st, self, ep, kStageAgPix), seq);
      hmx_split_pkt(hmx_ag_pix(st, self, ep, 0), n, pq, ps);
      hmx8_decode_kernel<__half><<<hmx_grid(n), kHmxThreadsPerCta, 0, cu_stream>>>(
          pq, ps, out_base + static_cast<size_t>(pix_peer) * send_count + eoff,
          static_cast<int>(n));
      hmx_split_pkt(hmx_ag_pix(st, self, ep, 1), n, pq, ps);
      hmx8_decode_kernel<__half><<<hmx_grid(n), kHmxThreadsPerCta, 0, cu_stream>>>(
          pq, ps, out_base + static_cast<size_t>(diag_peer) * send_count + eoff,
          static_cast<int>(n));
    }
  }
  const cudaError_t last_err = cudaGetLastError();
  *out_status = (last_err == cudaSuccess) ? ONECAT_OK : ONECAT_ERR_CUDA;
  return true;
}

bool p2p_hmx8_try_reduce_scatter(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t recv_count, OnecatDtype dtype, OnecatStream stream,
                                 OnecatStatus* out_status) {
  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  if (!g.hmx8.enabled || comm->has_nvlink_p2p || (W != 2 && W != 4)) return false;
  if (dtype != ONECAT_DTYPE_FP16 && dtype != ONECAT_DTYPE_FP32) return false;
  const size_t elem_b = (dtype == ONECAT_DTYPE_FP16) ? 2u : 4u;
  if ((recv_count % kHmxBlockElems) != 0u ||
      recv_count * elem_b * static_cast<size_t>(W) < kHmxMinBytes) {
    return false;
  }
  const size_t align_mask = (dtype == ONECAT_DTYPE_FP16) ? 3u : 7u;
  if (((reinterpret_cast<uintptr_t>(send_buf) | reinterpret_cast<uintptr_t>(recv_buf)) &
       align_mask) != 0u) {
    return false;
  }
  cudaStream_t cu_stream = detail::unwrap_stream(stream);
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cu_stream, &cap_st) == cudaSuccess &&
      cap_st != cudaStreamCaptureStatusNone) {
    return false;
  }
  const int self = comm->rank;
  const size_t part_blocks = recv_count / kHmxBlockElems;
  const size_t step = (W == 2) ? kHmxMaxHalfBlocks : kHmxMaxQuarterBlocks;
  OnecatStatus st = ONECAT_OK;
  for (size_t off = 0u; off < part_blocks && st == ONECAT_OK; off += step) {
    const size_t nblk = std::min(step, part_blocks - off);
    if (dtype == ONECAT_DTYPE_FP16) {
      const auto* ci = static_cast<const __half*>(send_buf);
      auto* co = static_cast<__half*>(recv_buf);
      st = (W == 2) ? run_hmx8_rs_tp2<__half>(g, self, ci, co, recv_count, off, nblk, cu_stream)
                    : run_hmx8_rs_tp4<__half>(g, self, ci, co, recv_count, off, nblk, cu_stream);
    } else {
      const auto* ci = static_cast<const float*>(send_buf);
      auto* co = static_cast<float*>(recv_buf);
      st = (W == 2) ? run_hmx8_rs_tp2<float>(g, self, ci, co, recv_count, off, nblk, cu_stream)
                    : run_hmx8_rs_tp4<float>(g, self, ci, co, recv_count, off, nblk, cu_stream);
    }
  }
  *out_status = st;
  return true;
}

}  // namespace onecat::comm
