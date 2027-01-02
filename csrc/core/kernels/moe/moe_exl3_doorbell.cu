// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Portable CUDA EXL3 Zero-Sync GPU-Doorbell Kernels
// (SM70 / SM80 / SM86, CUDA-Graph capturable, zero Torch / getenv).

#include "kernels/moe/moe_exl3_common.cuh"
#include "onecat/ops_moe_exl3.h"
#include "runtime/internal.hpp"

#include <algorithm>
#include <cstring>

namespace onecat::exl3 {
namespace {

__global__ __launch_bounds__(256) void exl3_doorbell_begin_kernel(
    Exl3RankMailbox* __restrict__ mbx, Exl3DoorbellDesk* __restrict__ desk,
    const Exl3DoorbellColdLayer* __restrict__ cold_layers,
    const half* __restrict__ x_fp16, const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w, const int32_t* __restrict__ slot_map,
    const uint8_t* __restrict__ dead_mask, int n_pad, int layer_id) {
  const int tid = threadIdx.x;
  const int R = n_pad * kDbTopK;

  if (blockIdx.x == 0) {
    __shared__ int s_n_cold_cpu;
    __shared__ uint32_t s_cold_mask;
    __shared__ int16_t s_cidx_to_u[kDbMaxSlots];
    __shared__ int16_t s_all_tok[kDbMaxRoutes];
    __shared__ int16_t s_all_cidx[kDbMaxRoutes];
    __shared__ float s_all_w[kDbMaxRoutes];
    __shared__ int16_t s_route_next[kDbMaxRoutes];
    __shared__ int16_t s_u_cidx[kDbMaxRoutes];
    __shared__ int16_t s_u_head[kDbMaxRoutes];
    __shared__ uint8_t s_u_cnt[kDbMaxRoutes];
    __shared__ uint8_t s_u_order[kDbMaxRoutes];
    __shared__ int8_t s_u_gblks[kDbMaxRoutes];

    s_cidx_to_u[tid] = -1;
    s_cidx_to_u[tid + 256] = -1;
    __syncthreads();

    if (tid == 0) {
      if (layer_id == 0) {
        desk->round_idx += 1u;
      }
      const uint32_t r_seq = desk->round_idx;
      const uint32_t r_slot = r_seq & (kDbSeenRing - 1);
      int16_t* seen_dst = &mbx->seen_eids[r_slot][layer_id][0];

      int n_seen = 0;
      int n_hot_seen = 0;
      int nc_all = 0;
      int u_cold = 0;

      for (int r = 0; r < R; ++r) {
        const int t = r / kDbTopK;
        if (dead_mask != nullptr && dead_mask[t] != 0) continue;
        const int eid = topk_ids[r];
        if (eid < 0) continue;
        const int s_live = slot_map[eid];
        seen_dst[n_seen++] = static_cast<int16_t>(eid);
        if (s_live >= 0) {
          ++n_hot_seen;
        } else {
          const int cidx = -(s_live + 1);
          s_all_tok[nc_all] = static_cast<int16_t>(t);
          s_all_cidx[nc_all] = static_cast<int16_t>(cidx);
          s_all_w[nc_all] = topk_w[r];

          int u = -1;
          if (cidx >= 0 && cidx < kDbMaxSlots) {
            u = s_cidx_to_u[cidx];
          } else {
            for (int k = 0; k < u_cold; ++k) {
              if (s_u_cidx[k] == cidx) {
                u = k;
                break;
              }
            }
          }
          if (u < 0) {
            u = u_cold++;
            if (cidx >= 0 && cidx < kDbMaxSlots) {
              s_cidx_to_u[cidx] = static_cast<int16_t>(u);
            }
            s_u_cidx[u] = static_cast<int16_t>(cidx);
            s_u_cnt[u] = 1;
            s_u_head[u] = static_cast<int16_t>(nc_all);
            s_route_next[nc_all] = -1;
          } else {
            s_u_cnt[u] = static_cast<uint8_t>(s_u_cnt[u] + 1);
            s_route_next[nc_all] = s_u_head[u];
            s_u_head[u] = static_cast<int16_t>(nc_all);
          }
          ++nc_all;
        }
      }
      mbx->seen_counts[r_slot][layer_id] = static_cast<uint16_t>(n_seen);
      mbx->seen_hot_counts[r_slot][layer_id] = static_cast<uint16_t>(n_hot_seen);
      if (layer_id == 0) {
        mbx->seen_round_seq = r_seq;
      }

      if (nc_all == 0) {
        desk->n_cold_gpu = 0;
        desk->n_cold_gpu_tiles = 0;
        desk->share_kind = -1;
        s_n_cold_cpu = 0;
        s_cold_mask = 0u;
      } else {
        const int32_t smode = mbx->share_mode;
        const bool layer_mapped =
            (cold_layers != nullptr) &&
            (cold_layers[layer_id].cold_base_dev != nullptr) &&
            (cold_layers[layer_id].num_h128_blks > 0);
        const int B = layer_mapped ? cold_layers[layer_id].num_h128_blks : 0;
        int total_gpu_blks = 0;
        int share_kind = -1;

        if (layer_mapped && smode != 0) {
          const int total_blks = u_cold * B;
          share_kind = exl3_share_kind_of(u_cold, nc_all);
          if (smode == 1) {
            const int q = static_cast<int>(mbx->share_q16[share_kind]);
            if (q > 0) {
              total_gpu_blks = (q * total_blks + 8) / 16;
              if (total_gpu_blks < 1) total_gpu_blks = 1;
              if (total_blks > 1 && total_gpu_blks >= total_blks) {
                total_gpu_blks = total_blks - 1;
              }
            }
          } else if (smode == 2) {
            const int pct = mbx->share_fixed_pct;
            if (pct > 0) {
              total_gpu_blks = (pct * total_blks + 50) / 100;
              if (total_gpu_blks > total_blks) total_gpu_blks = total_blks;
            }
          }
        }

        // Order unique cold experts descending by token multiplicity (most rows first)
        // so GPU PCIe trellis fetches amortize over the widest batch first.
        for (int k = 0; k < u_cold; ++k) {
          s_u_order[k] = static_cast<uint8_t>(k);
        }
        if (total_gpu_blks > 0) {
          for (int i = 1; i < u_cold; ++i) {
            const uint8_t key = s_u_order[i];
            const uint8_t key_cnt = s_u_cnt[key];
            int j = i - 1;
            while (j >= 0 && s_u_cnt[s_u_order[j]] < key_cnt) {
              s_u_order[j + 1] = s_u_order[j];
              --j;
            }
            s_u_order[j + 1] = key;
          }
        }

        int rem_gpu = total_gpu_blks;
        for (int k = 0; k < u_cold; ++k) {
          const int u = s_u_order[k];
          const int g = (rem_gpu >= B) ? B : rem_gpu;
          s_u_gblks[u] = static_cast<int8_t>(g);
          rem_gpu -= g;
        }

        int ng = 0;
        int nt_cold = 0;
        int nc_cpu = 0;
        uint32_t cmask = 0u;

        for (int k = 0; k < u_cold; ++k) {
          const int u = s_u_order[k];
          const int cidx = s_u_cidx[u];
          const int g_blks = static_cast<int>(s_u_gblks[u]);
          const bool need_gpu = (g_blks > 0);
          const bool need_cpu = (!layer_mapped || B == 0 || g_blks < B);

          int cur_tile = -1;
          for (int idx = s_u_head[u]; idx >= 0; idx = s_route_next[idx]) {
            const int tok = s_all_tok[idx];
            const float rw = s_all_w[idx];
            if (need_gpu) {
              desk->cold_gpu_tok[ng] = static_cast<int64_t>(tok);
              desk->cold_gpu_w[ng] = rw;
              desk->cold_gpu_cidx[ng] = cidx;
              desk->cold_gpu_blks[ng] = g_blks;
              if (cur_tile < 0 || desk->cold_tile_m[cur_tile] >= 4) {
                cur_tile = nt_cold++;
                desk->cold_tile_cidx[cur_tile] = cidx;
                desk->cold_tile_blks[cur_tile] = g_blks;
                desk->cold_tile_m[cur_tile] = 1;
                desk->cold_tile_routes[cur_tile * 4 + 0] = ng;
                desk->cold_tile_routes[cur_tile * 4 + 1] = 0;
                desk->cold_tile_routes[cur_tile * 4 + 2] = 0;
                desk->cold_tile_routes[cur_tile * 4 + 3] = 0;
              } else {
                const int m = desk->cold_tile_m[cur_tile];
                desk->cold_tile_routes[cur_tile * 4 + m] = ng;
                desk->cold_tile_m[cur_tile] = m + 1;
              }
              ++ng;
            }
            if (need_cpu) {
              mbx->cold_tok[nc_cpu] = tok;
              mbx->cold_cidx[nc_cpu] = cidx;
              mbx->cold_w[nc_cpu] = rw;
              mbx->cold_blk_start[nc_cpu] = static_cast<int8_t>(g_blks);
              cmask |= (1u << tok);
              ++nc_cpu;
            }
          }
        }

        desk->n_cold_gpu = ng;
        desk->n_cold_gpu_tiles = nt_cold;
        desk->share_kind = share_kind;
        s_n_cold_cpu = nc_cpu;
        s_cold_mask = cmask;
      }
    }
    __syncthreads();

    const int nc = s_n_cold_cpu;
    const uint32_t cmask = s_cold_mask;
    if (nc > 0) {
      constexpr int kVec4PerRow = (kDbHidden * 2) / 16;  // 640 uint4s
      for (int t = 0; t < n_pad; ++t) {
        if (((cmask >> t) & 1u) == 0u) continue;
        const uint4* src4 = reinterpret_cast<const uint4*>(
            x_fp16 + static_cast<int64_t>(t) * kDbHidden);
        uint4* dst4 = reinterpret_cast<uint4*>(&mbx->x_fp16[t][0]);
        for (int i = tid; i < kVec4PerRow; i += 256) {
          dst4[i] = src4[i];
        }
      }
      __syncthreads();
      if (tid == 0) {
        const uint32_t next_turn = desk->turn + 1u;
        desk->turn = next_turn;
        desk->asked = next_turn;
        desk->lost = 0u;
        desk->cold_tok_mask = cmask;
        mbx->layer_id = layer_id;
        mbx->n_tok = n_pad;
        mbx->n_cold_routes = nc;
        mbx->cold_tok_mask = cmask;
        asm volatile("membar.sys;" ::: "memory");
        asm volatile("st.volatile.global.u32 [%0], %1;"
                     :
                     : "l"(&mbx->req_turn), "r"(next_turn)
                     : "memory");
      }
    } else if (tid == 0) {
      desk->asked = 0u;
      desk->lost = 0u;
      desk->cold_tok_mask = 0u;
    }
    return;
  }

  __shared__ int16_t s_slot_tile[kDbMaxSlots];
  s_slot_tile[tid] = -1;
  s_slot_tile[tid + 256] = -1;
  __syncthreads();

  if (tid == 0) {
    int nh = 0;
    int nt = 0;
    for (int r = 0; r < R; ++r) {
      const int t = r / kDbTopK;
      if (dead_mask != nullptr && dead_mask[t] != 0) continue;
      const int eid = topk_ids[r];
      if (eid < 0) continue;
      const int s_live = slot_map[eid];
      if (s_live < 0) continue;

      desk->hot_tok[nh] = static_cast<int64_t>(t);
      desk->hot_w[nh] = topk_w[r];
      desk->hot_slot[nh] = s_live;

      if (s_live < kDbMaxSlots) {
        const int ti = s_slot_tile[s_live];
        if (ti >= 0 && desk->tile_m[ti] < 4) {
          const int m = desk->tile_m[ti];
          desk->tile_routes[ti * 4 + m] = nh;
          desk->tile_m[ti] = m + 1;
        } else {
          const int new_ti = nt++;
          desk->tile_slot[new_ti] = s_live;
          desk->tile_m[new_ti] = 1;
          desk->tile_routes[new_ti * 4 + 0] = nh;
          desk->tile_routes[new_ti * 4 + 1] = 0;
          desk->tile_routes[new_ti * 4 + 2] = 0;
          desk->tile_routes[new_ti * 4 + 3] = 0;
          s_slot_tile[s_live] = static_cast<int16_t>(new_ti);
        }
      } else {
        const int new_ti = nt++;
        desk->tile_slot[new_ti] = s_live;
        desk->tile_m[new_ti] = 1;
        desk->tile_routes[new_ti * 4 + 0] = nh;
        desk->tile_routes[new_ti * 4 + 1] = 0;
        desk->tile_routes[new_ti * 4 + 2] = 0;
        desk->tile_routes[new_ti * 4 + 3] = 0;
      }
      ++nh;
    }
    desk->n_hot = nh;
    desk->n_tiles = nt;
  }
}

__global__ void had128_pre_w13_doorbell_kernel(
    half* __restrict__ x_rot, const half* __restrict__ x,
    const half* __restrict__ w13_suh,
    const Exl3DoorbellDesk* __restrict__ desk, int num_projs, int K_in) {
  const int route = blockIdx.z;
  if (route >= desk->n_hot) return;
  const int blk128 = blockIdx.x;
  const int proj = blockIdx.y;
  const int lane = threadIdx.x;
  const int base = blk128 * 128 + lane;
  const int slot = desk->hot_slot[route];
  const int64_t tok = desk->hot_tok[route];

  const half* x_ptr = x + tok * K_in;
  const half* suh_ptr =
      w13_suh + (static_cast<int64_t>(slot) * num_projs + proj) * K_in;

  float v0 = __half2float(x_ptr[base]) * __half2float(suh_ptr[base]);
  float v1 = __half2float(x_ptr[base + 32]) * __half2float(suh_ptr[base + 32]);
  float v2 = __half2float(x_ptr[base + 64]) * __half2float(suh_ptr[base + 64]);
  float v3 = __half2float(x_ptr[base + 96]) * __half2float(suh_ptr[base + 96]);

  fwht128_warp_4elem(v0, v1, v2, v3, lane);

  half* out_ptr =
      x_rot + (static_cast<int64_t>(route) * num_projs + proj) * K_in;
  out_ptr[base] = __float2half(v0);
  out_ptr[base + 32] = __float2half(v1);
  out_ptr[base + 64] = __float2half(v2);
  out_ptr[base + 96] = __float2half(v3);
}

template <int K2, int MAX_M>
__global__ __launch_bounds__(256, 2) void w13_decode_grouped_splitk_doorbell_kernel(
    float* __restrict__ partial_f32, const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const Exl3DoorbellDesk* __restrict__ desk, int max_routes,
    int num_suh_projs, int kb, int nb, int split_k) {
  constexpr int WORDS = 4 * K2;
  constexpr int W_U16 = 8 * K2;
  constexpr int KB_TILE = 32;
  constexpr int TILE_H2 = KB_TILE * 8;

  const int z = blockIdx.z;
  const int sk = z % split_k;
  const int tile_idx = z / split_k;
  if (tile_idx >= desk->n_tiles) return;

  const int kb_chunk = (kb + split_k - 1) / split_k;
  const int bk_start = sk * kb_chunk;
  const int bk_end = (bk_start + kb_chunk < kb) ? (bk_start + kb_chunk) : kb;
  if (bk_end <= bk_start) return;

  const int blk128 = blockIdx.x;
  const int proj = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int slot = desk->tile_slot[tile_idx];
  const int m = desk->tile_m[tile_idx];
  const int K_in = kb * 16;
  const int N_out = nb * 16;
  const int x_proj = (num_suh_projs == 1) ? 0 : proj;

  int r_idx[MAX_M];
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    r_idx[g] = (g < m) ? desk->tile_routes[tile_idx * 4 + g] : 0;
  }

  extern __shared__ uint8_t smem_raw[];
  half2* s_x2 = reinterpret_cast<half2*>(smem_raw);
  uint32_t* s_packed = reinterpret_cast<uint32_t*>(s_x2 + MAX_M * TILE_H2);

  const int bn = blk128 * 8 + warp_id;
  const int64_t base_tile_u16 =
      ((static_cast<int64_t>(slot) * 2 + proj) * kb + bk_start) * nb * W_U16 +
      static_cast<int64_t>(bn) * W_U16;
  const int64_t row_stride_u32 = static_cast<int64_t>(nb) * WORDS;
  const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(trellis + base_tile_u16);
  uint32_t* my_packed = s_packed + warp_id * WORDS;

  const DqLaneMeta<K2> meta(lane);
  const int d = lane & 3;
  float acc0[MAX_M];
  float acc1[MAX_M];
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    acc0[g] = 0.0f;
    acc1[g] = 0.0f;
  }

  for (int bk0 = bk_start; bk0 < bk_end; bk0 += KB_TILE) {
    const int bk_cnt = (bk_end - bk0 < KB_TILE) ? (bk_end - bk0) : KB_TILE;
    const int chunk_h2 = bk_cnt * 8;
    const int base_h2 = bk0 * 8;
    if (tid < chunk_h2) {
#pragma unroll
      for (int g = 0; g < MAX_M; ++g) {
        if (g < m) {
          const half2* xg_src = reinterpret_cast<const half2*>(
              x_rot + (static_cast<int64_t>(r_idx[g]) * num_suh_projs + x_proj) * K_in);
          s_x2[g * TILE_H2 + tid] = xg_src[base_h2 + tid];
        }
      }
    }
    __syncthreads();

    for (int db = 0; db < bk_cnt; ++db) {
#pragma unroll
      for (int i = lane; i < WORDS; i += 32) {
        my_packed[i] = __ldg(tile_u32 + i);
      }
      __syncwarp();
      tile_u32 += row_stride_u32;

      half2 f00, f01, f10, f11;
      dq8_mul1<K2>(my_packed, meta, f00, f01, f10, f11);
      const float2 w00 = __half22float2(f00);
      const float2 w01 = __half22float2(f01);
      const float2 w10 = __half22float2(f10);
      const float2 w11 = __half22float2(f11);

#pragma unroll
      for (int g = 0; g < MAX_M; ++g) {
        if (g < m) {
          const half2* xg = s_x2 + g * TILE_H2 + db * 8 + d;
          const float2 x_lo = __half22float2(xg[0]);
          const float2 x_hi = __half22float2(xg[4]);
          acc0[g] = fmaf(w00.x, x_lo.x, acc0[g]);
          acc0[g] = fmaf(w00.y, x_lo.y, acc0[g]);
          acc0[g] = fmaf(w01.x, x_hi.x, acc0[g]);
          acc0[g] = fmaf(w01.y, x_hi.y, acc0[g]);
          acc1[g] = fmaf(w10.x, x_lo.x, acc1[g]);
          acc1[g] = fmaf(w10.y, x_lo.y, acc1[g]);
          acc1[g] = fmaf(w11.x, x_hi.x, acc1[g]);
          acc1[g] = fmaf(w11.y, x_hi.y, acc1[g]);
        }
      }
    }
    if (bk0 + KB_TILE < bk_end) __syncthreads();
  }

  const int col = blk128 * 128 + warp_id * 16 + (lane >> 2);
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    if (g < m) {
      float a0 = acc0[g];
      float a1 = acc1[g];
      a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
      a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
      a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
      a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
      if (d == 0) {
        float* dst = partial_f32 +
                     ((static_cast<int64_t>(sk) * max_routes + r_idx[g]) * 2 + proj) * N_out;
        dst[col] = a0;
        dst[col + 8] = a1;
      }
    }
  }
}

__global__ void swiglu_w2_in_doorbell_splitk_kernel(
    half* __restrict__ inter_rot, const float* __restrict__ partial_f32,
    const half* __restrict__ w13_svh, const half* __restrict__ w2_suh,
    const Exl3DoorbellDesk* __restrict__ desk, float swiglu_limit,
    int max_routes, int M, int split_k) {
  const int route = blockIdx.y;
  if (route >= desk->n_hot) return;
  const int blk128 = blockIdx.x;
  const int lane = threadIdx.x;
  const int base = blk128 * 128 + lane;
  const int slot = desk->hot_slot[route];
  const float rw = desk->hot_w[route];

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  const int64_t stride_sk = static_cast<int64_t>(max_routes) * 2 * M;
  const float* p_g = partial_f32 + static_cast<int64_t>(route) * 2 * M + base;
  const float* p_u = p_g + M;
  for (int sk = 0; sk < split_k; ++sk) {
    g0 += p_g[0];
    g1 += p_g[32];
    g2 += p_g[64];
    g3 += p_g[96];
    u0 += p_u[0];
    u1 += p_u[32];
    u2 += p_u[64];
    u3 += p_u[96];
    p_g += stride_sk;
    p_u += stride_sk;
  }

  const half* svh_g = w13_svh + static_cast<int64_t>(slot) * 2 * M;
  const half* svh_u = svh_g + M;
  fwht128_warp_4elem(g0, g1, g2, g3, lane);
  g0 *= __half2float(svh_g[base]);
  g1 *= __half2float(svh_g[base + 32]);
  g2 *= __half2float(svh_g[base + 64]);
  g3 *= __half2float(svh_g[base + 96]);

  fwht128_warp_4elem(u0, u1, u2, u3, lane);
  u0 *= __half2float(svh_u[base]);
  u1 *= __half2float(svh_u[base + 32]);
  u2 *= __half2float(svh_u[base + 64]);
  u3 *= __half2float(svh_u[base + 96]);

  const half* suh_ptr = w2_suh + static_cast<int64_t>(slot) * M;
  float gv[4] = {g0, g1, g2, g3};
  float uv[4] = {u0, u1, u2, u3};
  float ov[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float g = gv[j];
    float u = uv[j];
    if (swiglu_limit > 0.0f) {
      g = fminf(g, swiglu_limit);
      u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    ov[j] = (g / (1.0f + __expf(-g))) * u * rw * __half2float(suh_ptr[base + j * 32]);
  }

  fwht128_warp_4elem(ov[0], ov[1], ov[2], ov[3], lane);

  half* out_ptr = inter_rot + static_cast<int64_t>(route) * M;
  out_ptr[base] = __float2half(ov[0]);
  out_ptr[base + 32] = __float2half(ov[1]);
  out_ptr[base + 64] = __float2half(ov[2]);
  out_ptr[base + 96] = __float2half(ov[3]);
}

template <int K2, int MAX_M>
__global__ __launch_bounds__(256, 2) void w2_decode_grouped_accum_doorbell_kernel(
    float* __restrict__ out_fp32, const half* __restrict__ inter_rot,
    const uint16_t* __restrict__ trellis, const half* __restrict__ w2_svh,
    const Exl3DoorbellDesk* __restrict__ desk, int kb, int nb) {
  constexpr int WORDS = 4 * K2;
  constexpr int W_U16 = 8 * K2;

  const int tile_idx = blockIdx.y;
  if (tile_idx >= desk->n_tiles) return;

  const int blk128 = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int slot = desk->tile_slot[tile_idx];
  const int m = desk->tile_m[tile_idx];

  int r_idx[MAX_M];
  int64_t t_idx[MAX_M];
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    r_idx[g] = (g < m) ? desk->tile_routes[tile_idx * 4 + g] : 0;
    t_idx[g] = (g < m) ? desk->hot_tok[r_idx[g]] : 0;
  }

  const int K_in = kb * 16;
  const int N_out = nb * 16;
  const int k_h2 = K_in >> 1;

  extern __shared__ uint8_t smem_raw[];
  half2* s_x2 = reinterpret_cast<half2*>(smem_raw);
  uint32_t* s_packed = reinterpret_cast<uint32_t*>(s_x2 + MAX_M * k_h2);
  float* s_acc = reinterpret_cast<float*>(s_packed + 8 * WORDS);

#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    if (g < m) {
      const half2* x2_src = reinterpret_cast<const half2*>(
          inter_rot + static_cast<int64_t>(r_idx[g]) * K_in);
      half2* x2_dst = s_x2 + g * k_h2;
      for (int i = tid; i < k_h2; i += 256) {
        x2_dst[i] = x2_src[i];
      }
    }
  }
  __syncthreads();

  const int bn = blk128 * 8 + warp_id;
  const int64_t base_tile_u16 =
      static_cast<int64_t>(slot) * kb * nb * W_U16 + static_cast<int64_t>(bn) * W_U16;
  const int64_t row_stride_u32 = static_cast<int64_t>(nb) * WORDS;
  const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(trellis + base_tile_u16);
  uint32_t* my_packed = s_packed + warp_id * WORDS;

  const DqLaneMeta<K2> meta(lane);
  const int d = lane & 3;
  float acc0[MAX_M];
  float acc1[MAX_M];
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    acc0[g] = 0.0f;
    acc1[g] = 0.0f;
  }

  for (int bk = 0; bk < kb; ++bk) {
#pragma unroll
    for (int i = lane; i < WORDS; i += 32) {
      my_packed[i] = __ldg(tile_u32 + i);
    }
    __syncwarp();
    tile_u32 += row_stride_u32;

    half2 f00, f01, f10, f11;
    dq8_mul1<K2>(my_packed, meta, f00, f01, f10, f11);
    const float2 w00 = __half22float2(f00);
    const float2 w01 = __half22float2(f01);
    const float2 w10 = __half22float2(f10);
    const float2 w11 = __half22float2(f11);

#pragma unroll
    for (int g = 0; g < MAX_M; ++g) {
      if (g < m) {
        const half2* xg = s_x2 + g * k_h2 + bk * 8 + d;
        const float2 x_lo = __half22float2(xg[0]);
        const float2 x_hi = __half22float2(xg[4]);
        acc0[g] = fmaf(w00.x, x_lo.x, acc0[g]);
        acc0[g] = fmaf(w00.y, x_lo.y, acc0[g]);
        acc0[g] = fmaf(w01.x, x_hi.x, acc0[g]);
        acc0[g] = fmaf(w01.y, x_hi.y, acc0[g]);
        acc1[g] = fmaf(w10.x, x_lo.x, acc1[g]);
        acc1[g] = fmaf(w10.y, x_lo.y, acc1[g]);
        acc1[g] = fmaf(w11.x, x_hi.x, acc1[g]);
        acc1[g] = fmaf(w11.y, x_hi.y, acc1[g]);
      }
    }
  }

  const int c0 = blk128 * 128 + lane;
  float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, sv3 = 0.0f;
  if (warp_id == 0) {
    const half* svh_ptr = w2_svh + static_cast<int64_t>(slot) * N_out;
    sv0 = __half2float(svh_ptr[c0]);
    sv1 = __half2float(svh_ptr[c0 + 32]);
    sv2 = __half2float(svh_ptr[c0 + 64]);
    sv3 = __half2float(svh_ptr[c0 + 96]);
  }

#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    if (g >= m) break;
    float a0 = acc0[g];
    float a1 = acc1[g];
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    if (d == 0) {
      const int col0 = lane >> 2;
      s_acc[warp_id * 16 + col0] = a0;
      s_acc[warp_id * 16 + col0 + 8] = a1;
    }
    __syncthreads();
    if (warp_id == 0) {
      float v0 = s_acc[lane];
      float v1 = s_acc[lane + 32];
      float v2 = s_acc[lane + 64];
      float v3 = s_acc[lane + 96];
      fwht128_warp_4elem(v0, v1, v2, v3, lane);
      float* dst = out_fp32 + t_idx[g] * N_out;
      atomicAdd(dst + c0, v0 * sv0);
      atomicAdd(dst + c0 + 32, v1 * sv1);
      atomicAdd(dst + c0 + 64, v2 * sv2);
      atomicAdd(dst + c0 + 96, v3 * sv3);
    }
    if (g + 1 < m) __syncthreads();
  }
}

__global__ void had128_pre_w13_doorbell_cold_kernel(
    half* __restrict__ x_rot, const half* __restrict__ x,
    const Exl3DoorbellColdLayer* __restrict__ cold_layers,
    const Exl3DoorbellDesk* __restrict__ desk, int layer_id, int num_projs,
    int K_in) {
  const int route = blockIdx.z;
  if (route >= desk->n_cold_gpu) return;
  const Exl3DoorbellColdLayer cl = cold_layers[layer_id];
  if (cl.cold_base_dev == nullptr) return;
  const int blk128 = blockIdx.x;
  const int proj = blockIdx.y;
  const int lane = threadIdx.x;
  const int base = blk128 * 128 + lane;
  const int cidx = desk->cold_gpu_cidx[route];
  const int64_t tok = desk->cold_gpu_tok[route];

  const half* x_ptr = x + tok * K_in;
  const uint8_t* slab = cl.cold_base_dev + static_cast<int64_t>(cidx) * cl.slab_bytes;
  const half* suh_ptr =
      reinterpret_cast<const half*>(slab + cl.off2) + static_cast<int64_t>(proj) * K_in;

  float v0 = __half2float(x_ptr[base]) * __half2float(__ldg(&suh_ptr[base]));
  float v1 = __half2float(x_ptr[base + 32]) * __half2float(__ldg(&suh_ptr[base + 32]));
  float v2 = __half2float(x_ptr[base + 64]) * __half2float(__ldg(&suh_ptr[base + 64]));
  float v3 = __half2float(x_ptr[base + 96]) * __half2float(__ldg(&suh_ptr[base + 96]));

  fwht128_warp_4elem(v0, v1, v2, v3, lane);

  half* out_ptr =
      x_rot + (static_cast<int64_t>(route) * num_projs + proj) * K_in;
  out_ptr[base] = __float2half(v0);
  out_ptr[base + 32] = __float2half(v1);
  out_ptr[base + 64] = __float2half(v2);
  out_ptr[base + 96] = __float2half(v3);
}

template <int K2, int MAX_M>
__global__ __launch_bounds__(256, 2) void w13_decode_grouped_splitk_doorbell_cold_kernel(
    float* __restrict__ partial_f32, const half* __restrict__ x_rot,
    const Exl3DoorbellColdLayer* __restrict__ cold_layers,
    const Exl3DoorbellDesk* __restrict__ desk, int layer_id, int max_routes,
    int num_suh_projs, int kb, int nb, int split_k) {
  constexpr int WORDS = 4 * K2;
  constexpr int W_U16 = 8 * K2;
  constexpr int KB_TILE = 32;
  constexpr int TILE_H2 = KB_TILE * 8;

  const int z = blockIdx.z;
  const int sk = z % split_k;
  const int tile_idx = z / split_k;
  if (tile_idx >= desk->n_cold_gpu_tiles) return;

  const int blk128 = blockIdx.x;
  if (blk128 >= desk->cold_tile_blks[tile_idx]) return;

  const Exl3DoorbellColdLayer cl = cold_layers[layer_id];
  if (cl.cold_base_dev == nullptr) return;

  const int kb_chunk = (kb + split_k - 1) / split_k;
  const int bk_start = sk * kb_chunk;
  const int bk_end = (bk_start + kb_chunk < kb) ? (bk_start + kb_chunk) : kb;
  if (bk_end <= bk_start) return;

  const int proj = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int cidx = desk->cold_tile_cidx[tile_idx];
  const int m = desk->cold_tile_m[tile_idx];
  const int K_in = kb * 16;
  const int N_out = nb * 16;
  const int x_proj = (num_suh_projs == 1) ? 0 : proj;

  int r_idx[MAX_M];
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    r_idx[g] = (g < m) ? desk->cold_tile_routes[tile_idx * 4 + g] : 0;
  }

  extern __shared__ uint8_t smem_raw[];
  half2* s_x2 = reinterpret_cast<half2*>(smem_raw);
  uint32_t* s_packed = reinterpret_cast<uint32_t*>(s_x2 + MAX_M * TILE_H2);

  const uint8_t* slab = cl.cold_base_dev + static_cast<int64_t>(cidx) * cl.slab_bytes;
  const uint16_t* trellis = reinterpret_cast<const uint16_t*>(slab + cl.off0);
  const int bn = blk128 * 8 + warp_id;
  const int64_t base_tile_u16 =
      (static_cast<int64_t>(proj) * kb + bk_start) * nb * W_U16 +
      static_cast<int64_t>(bn) * W_U16;
  const int64_t row_stride_u32 = static_cast<int64_t>(nb) * WORDS;
  const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(trellis + base_tile_u16);
  uint32_t* my_packed = s_packed + warp_id * WORDS;

  const DqLaneMeta<K2> meta(lane);
  const int d = lane & 3;
  float acc0[MAX_M];
  float acc1[MAX_M];
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    acc0[g] = 0.0f;
    acc1[g] = 0.0f;
  }

  for (int bk0 = bk_start; bk0 < bk_end; bk0 += KB_TILE) {
    const int bk_cnt = (bk_end - bk0 < KB_TILE) ? (bk_end - bk0) : KB_TILE;
    const int chunk_h2 = bk_cnt * 8;
    const int base_h2 = bk0 * 8;
    if (tid < chunk_h2) {
#pragma unroll
      for (int g = 0; g < MAX_M; ++g) {
        if (g < m) {
          const half2* xg_src = reinterpret_cast<const half2*>(
              x_rot + (static_cast<int64_t>(r_idx[g]) * num_suh_projs + x_proj) * K_in);
          s_x2[g * TILE_H2 + tid] = xg_src[base_h2 + tid];
        }
      }
    }
    __syncthreads();

    for (int db = 0; db < bk_cnt; ++db) {
#pragma unroll
      for (int i = lane; i < WORDS; i += 32) {
        my_packed[i] = __ldg(tile_u32 + i);
      }
      __syncwarp();
      tile_u32 += row_stride_u32;

      half2 f00, f01, f10, f11;
      dq8_mul1<K2>(my_packed, meta, f00, f01, f10, f11);
      const float2 w00 = __half22float2(f00);
      const float2 w01 = __half22float2(f01);
      const float2 w10 = __half22float2(f10);
      const float2 w11 = __half22float2(f11);

#pragma unroll
      for (int g = 0; g < MAX_M; ++g) {
        if (g < m) {
          const half2* xg = s_x2 + g * TILE_H2 + db * 8 + d;
          const float2 x_lo = __half22float2(xg[0]);
          const float2 x_hi = __half22float2(xg[4]);
          acc0[g] = fmaf(w00.x, x_lo.x, acc0[g]);
          acc0[g] = fmaf(w00.y, x_lo.y, acc0[g]);
          acc0[g] = fmaf(w01.x, x_hi.x, acc0[g]);
          acc0[g] = fmaf(w01.y, x_hi.y, acc0[g]);
          acc1[g] = fmaf(w10.x, x_lo.x, acc1[g]);
          acc1[g] = fmaf(w10.y, x_lo.y, acc1[g]);
          acc1[g] = fmaf(w11.x, x_hi.x, acc1[g]);
          acc1[g] = fmaf(w11.y, x_hi.y, acc1[g]);
        }
      }
    }
    if (bk0 + KB_TILE < bk_end) __syncthreads();
  }

  const int col = blk128 * 128 + warp_id * 16 + (lane >> 2);
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    if (g < m) {
      float a0 = acc0[g];
      float a1 = acc1[g];
      a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
      a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
      a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
      a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
      if (d == 0) {
        float* dst = partial_f32 +
                     ((static_cast<int64_t>(sk) * max_routes + r_idx[g]) * 2 + proj) * N_out;
        dst[col] = a0;
        dst[col + 8] = a1;
      }
    }
  }
}

__global__ void swiglu_w2_in_doorbell_splitk_cold_kernel(
    half* __restrict__ inter_rot, const float* __restrict__ partial_f32,
    const Exl3DoorbellColdLayer* __restrict__ cold_layers,
    const Exl3DoorbellDesk* __restrict__ desk, int layer_id,
    float swiglu_limit, int max_routes, int M, int split_k) {
  const int route = blockIdx.y;
  if (route >= desk->n_cold_gpu) return;
  const int blk128 = blockIdx.x;
  if (blk128 >= desk->cold_gpu_blks[route]) return;
  const Exl3DoorbellColdLayer cl = cold_layers[layer_id];
  if (cl.cold_base_dev == nullptr) return;

  const int lane = threadIdx.x;
  const int base = blk128 * 128 + lane;
  const int cidx = desk->cold_gpu_cidx[route];
  const float rw = desk->cold_gpu_w[route];

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  const int64_t stride_sk = static_cast<int64_t>(max_routes) * 2 * M;
  const float* p_g = partial_f32 + static_cast<int64_t>(route) * 2 * M + base;
  const float* p_u = p_g + M;
  for (int sk = 0; sk < split_k; ++sk) {
    g0 += p_g[0];
    g1 += p_g[32];
    g2 += p_g[64];
    g3 += p_g[96];
    u0 += p_u[0];
    u1 += p_u[32];
    u2 += p_u[64];
    u3 += p_u[96];
    p_g += stride_sk;
    p_u += stride_sk;
  }

  const uint8_t* slab = cl.cold_base_dev + static_cast<int64_t>(cidx) * cl.slab_bytes;
  const half* svh_g = reinterpret_cast<const half*>(slab + cl.off3);
  const half* svh_u = svh_g + M;
  fwht128_warp_4elem(g0, g1, g2, g3, lane);
  g0 *= __half2float(__ldg(&svh_g[base]));
  g1 *= __half2float(__ldg(&svh_g[base + 32]));
  g2 *= __half2float(__ldg(&svh_g[base + 64]));
  g3 *= __half2float(__ldg(&svh_g[base + 96]));

  fwht128_warp_4elem(u0, u1, u2, u3, lane);
  u0 *= __half2float(__ldg(&svh_u[base]));
  u1 *= __half2float(__ldg(&svh_u[base + 32]));
  u2 *= __half2float(__ldg(&svh_u[base + 64]));
  u3 *= __half2float(__ldg(&svh_u[base + 96]));

  const half* suh_ptr = reinterpret_cast<const half*>(slab + cl.off4);
  float gv[4] = {g0, g1, g2, g3};
  float uv[4] = {u0, u1, u2, u3};
  float ov[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float g = gv[j];
    float u = uv[j];
    if (swiglu_limit > 0.0f) {
      g = fminf(g, swiglu_limit);
      u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    ov[j] = (g / (1.0f + __expf(-g))) * u * rw *
            __half2float(__ldg(&suh_ptr[base + j * 32]));
  }

  fwht128_warp_4elem(ov[0], ov[1], ov[2], ov[3], lane);

  half* out_ptr = inter_rot + static_cast<int64_t>(route) * M;
  out_ptr[base] = __float2half(ov[0]);
  out_ptr[base + 32] = __float2half(ov[1]);
  out_ptr[base + 64] = __float2half(ov[2]);
  out_ptr[base + 96] = __float2half(ov[3]);
}

template <int K2, int MAX_M>
__global__ __launch_bounds__(256, 2) void w2_decode_grouped_accum_doorbell_cold_kernel(
    float* __restrict__ out_fp32, const half* __restrict__ inter_rot,
    const Exl3DoorbellColdLayer* __restrict__ cold_layers,
    const Exl3DoorbellDesk* __restrict__ desk, int layer_id, int kb, int nb) {
  constexpr int WORDS = 4 * K2;
  constexpr int W_U16 = 8 * K2;

  const int tile_idx = blockIdx.y;
  if (tile_idx >= desk->n_cold_gpu_tiles) return;
  const int g_blks = desk->cold_tile_blks[tile_idx];
  if (g_blks <= 0) return;

  const Exl3DoorbellColdLayer cl = cold_layers[layer_id];
  if (cl.cold_base_dev == nullptr) return;

  const int blk128 = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int cidx = desk->cold_tile_cidx[tile_idx];
  const int m = desk->cold_tile_m[tile_idx];

  int r_idx[MAX_M];
  int64_t t_idx[MAX_M];
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    r_idx[g] = (g < m) ? desk->cold_tile_routes[tile_idx * 4 + g] : 0;
    t_idx[g] = (g < m) ? desk->cold_gpu_tok[r_idx[g]] : 0;
  }

  const int full_K_in = kb * 16;
  const int full_k_h2 = full_K_in >> 1;
  const int active_kb = g_blks * 8;
  const int active_k_h2 = (g_blks * 128) >> 1;
  const int N_out = nb * 16;

  extern __shared__ uint8_t smem_raw[];
  half2* s_x2 = reinterpret_cast<half2*>(smem_raw);
  uint32_t* s_packed = reinterpret_cast<uint32_t*>(s_x2 + MAX_M * full_k_h2);
  float* s_acc = reinterpret_cast<float*>(s_packed + 8 * WORDS);

#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    if (g < m) {
      const half2* x2_src = reinterpret_cast<const half2*>(
          inter_rot + static_cast<int64_t>(r_idx[g]) * full_K_in);
      half2* x2_dst = s_x2 + g * full_k_h2;
      for (int i = tid; i < active_k_h2; i += 256) {
        x2_dst[i] = x2_src[i];
      }
    }
  }
  __syncthreads();

  const uint8_t* slab = cl.cold_base_dev + static_cast<int64_t>(cidx) * cl.slab_bytes;
  const uint16_t* trellis = reinterpret_cast<const uint16_t*>(slab + cl.off1);
  const int bn = blk128 * 8 + warp_id;
  const int64_t base_tile_u16 = static_cast<int64_t>(bn) * W_U16;
  const int64_t row_stride_u32 = static_cast<int64_t>(nb) * WORDS;
  const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(trellis + base_tile_u16);
  uint32_t* my_packed = s_packed + warp_id * WORDS;

  const DqLaneMeta<K2> meta(lane);
  const int d = lane & 3;
  float acc0[MAX_M];
  float acc1[MAX_M];
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    acc0[g] = 0.0f;
    acc1[g] = 0.0f;
  }

  for (int bk = 0; bk < active_kb; ++bk) {
#pragma unroll
    for (int i = lane; i < WORDS; i += 32) {
      my_packed[i] = __ldg(tile_u32 + i);
    }
    __syncwarp();
    tile_u32 += row_stride_u32;

    half2 f00, f01, f10, f11;
    dq8_mul1<K2>(my_packed, meta, f00, f01, f10, f11);
    const float2 w00 = __half22float2(f00);
    const float2 w01 = __half22float2(f01);
    const float2 w10 = __half22float2(f10);
    const float2 w11 = __half22float2(f11);

#pragma unroll
    for (int g = 0; g < MAX_M; ++g) {
      if (g < m) {
        const half2* xg = s_x2 + g * full_k_h2 + bk * 8 + d;
        const float2 x_lo = __half22float2(xg[0]);
        const float2 x_hi = __half22float2(xg[4]);
        acc0[g] = fmaf(w00.x, x_lo.x, acc0[g]);
        acc0[g] = fmaf(w00.y, x_lo.y, acc0[g]);
        acc0[g] = fmaf(w01.x, x_hi.x, acc0[g]);
        acc0[g] = fmaf(w01.y, x_hi.y, acc0[g]);
        acc1[g] = fmaf(w10.x, x_lo.x, acc1[g]);
        acc1[g] = fmaf(w10.y, x_lo.y, acc1[g]);
        acc1[g] = fmaf(w11.x, x_hi.x, acc1[g]);
        acc1[g] = fmaf(w11.y, x_hi.y, acc1[g]);
      }
    }
  }

  const int c0 = blk128 * 128 + lane;
  float sv0 = 0.0f, sv1 = 0.0f, sv2 = 0.0f, sv3 = 0.0f;
  if (warp_id == 0) {
    const half* svh_ptr = reinterpret_cast<const half*>(slab + cl.off5);
    sv0 = __half2float(__ldg(&svh_ptr[c0]));
    sv1 = __half2float(__ldg(&svh_ptr[c0 + 32]));
    sv2 = __half2float(__ldg(&svh_ptr[c0 + 64]));
    sv3 = __half2float(__ldg(&svh_ptr[c0 + 96]));
  }

#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    if (g >= m) break;
    float a0 = acc0[g];
    float a1 = acc1[g];
    a0 += __shfl_xor_sync(0xffffffffu, a0, 1);
    a0 += __shfl_xor_sync(0xffffffffu, a0, 2);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 1);
    a1 += __shfl_xor_sync(0xffffffffu, a1, 2);
    if (d == 0) {
      const int col0 = lane >> 2;
      s_acc[warp_id * 16 + col0] = a0;
      s_acc[warp_id * 16 + col0 + 8] = a1;
    }
    __syncthreads();
    if (warp_id == 0) {
      float v0 = s_acc[lane];
      float v1 = s_acc[lane + 32];
      float v2 = s_acc[lane + 64];
      float v3 = s_acc[lane + 96];
      fwht128_warp_4elem(v0, v1, v2, v3, lane);
      float* dst = out_fp32 + t_idx[g] * N_out;
      atomicAdd(dst + c0, v0 * sv0);
      atomicAdd(dst + c0 + 32, v1 * sv1);
      atomicAdd(dst + c0 + 64, v2 * sv2);
      atomicAdd(dst + c0 + 96, v3 * sv3);
    }
    if (g + 1 < m) __syncthreads();
  }
}

__global__ void exl3_doorbell_wait_kernel(
    Exl3RankMailbox* __restrict__ mbx, Exl3DoorbellDesk* __restrict__ desk,
    int layer_id, uint64_t timeout_cycles) {
  const uint32_t ask = desk->asked;
  if (ask == 0u) return;
  const uint64_t t0 = clock64();
  const uint64_t until = t0 + timeout_cycles;
  int it = 0;
  for (;;) {
    uint32_t done;
    asm volatile("ld.volatile.global.u32 %0, [%1];"
                 : "=r"(done)
                 : "l"(&mbx->done_turn)
                 : "memory");
    if (done == ask) {
      const int skind = desk->share_kind;
      if (skind >= 0) {
        const uint64_t waited = (it == 0) ? 0ULL : (clock64() - t0);
        mbx->last_gpu_waited =
            (waited > 0xFFFFFFFFULL) ? 0xFFFFFFFFu : static_cast<uint32_t>(waited);
        mbx->last_share_kind = skind;
        asm volatile("membar.sys;" ::: "memory");
        asm volatile("st.volatile.global.u32 [%0], %1;"
                     :
                     : "l"(&mbx->last_share_turn), "r"(ask)
                     : "memory");
      } else {
        asm volatile("membar.sys;" ::: "memory");
      }
      return;
    }
    if ((++it & 63) == 0 && clock64() > until) {
      mbx->fault_layer = static_cast<uint32_t>(layer_id);
      mbx->fault_turn = ask;
      asm volatile("membar.sys;" ::: "memory");
      asm volatile("st.volatile.global.u32 [%0], %1;"
                   :
                   : "l"(&mbx->fault), "r"(1u)
                   : "memory");
      desk->lost = 1u;
      return;
    }
  }
}

__global__ void exl3_doorbell_add_kernel(
    float* __restrict__ out_fp32, const Exl3RankMailbox* __restrict__ mbx,
    const Exl3DoorbellDesk* __restrict__ desk, int n_pad) {
  if (desk->asked == 0u || desk->lost != 0u) return;
  const int tok = blockIdx.y;
  if (tok >= n_pad) return;
  if (((desk->cold_tok_mask >> tok) & 1u) == 0u) return;

  const int col4 = blockIdx.x * 128 + threadIdx.x;
  const uint4* src4 = reinterpret_cast<const uint4*>(&mbx->y_fp32[tok][0]) + col4;
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src4));
  float* dst = out_fp32 + static_cast<int64_t>(tok) * kDbHidden + col4 * 4;
  dst[0] += __uint_as_float(v.x);
  dst[1] += __uint_as_float(v.y);
  dst[2] += __uint_as_float(v.z);
  dst[3] += __uint_as_float(v.w);
}

template <int K2>
static OnecatStatus launch_doorbell_hot(
    OnecatMoeExl3DoorbellImpl* db, const OnecatMoeExl3DoorbellExecDesc* d,
    cudaStream_t cs) {
  constexpr int WORDS = 4 * K2;
  const int max_routes = d->n_pad * kDbTopK;
  const int max_tiles = max_routes;
  const int kb_w13 = d->hidden_size / 16;
  const int nb_w13 = d->inter_size / 16;
  const int kb_w2 = d->inter_size / 16;
  const int nb_w2 = d->hidden_size / 16;
  const int split_k = (d->split_k > 0) ? d->split_k : 1;
  const bool single_tok = (d->n_pad == 1);

  {
    dim3 grid_w13(nb_w13 / 8, 2, max_tiles * split_k);
    if (single_tok) {
      const size_t smem = 1u * 256u * sizeof(half2) + 8u * WORDS * sizeof(uint32_t);
      w13_decode_grouped_splitk_doorbell_kernel<K2, 1><<<grid_w13, 256, smem, cs>>>(
          d->ws_partial_fp32, reinterpret_cast<const half*>(d->ws_x_rot_fp16),
          d->w13_trellis, db->desk_dev, max_routes, d->num_suh_projs, kb_w13,
          nb_w13, split_k);
    } else {
      const size_t smem = 4u * 256u * sizeof(half2) + 8u * WORDS * sizeof(uint32_t);
      w13_decode_grouped_splitk_doorbell_kernel<K2, 4><<<grid_w13, 256, smem, cs>>>(
          d->ws_partial_fp32, reinterpret_cast<const half*>(d->ws_x_rot_fp16),
          d->w13_trellis, db->desk_dev, max_routes, d->num_suh_projs, kb_w13,
          nb_w13, split_k);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }

  {
    dim3 grid_sw(d->inter_size / 128, max_routes);
    swiglu_w2_in_doorbell_splitk_kernel<<<grid_sw, 32, 0, cs>>>(
        reinterpret_cast<half*>(d->ws_inter_rot_fp16), d->ws_partial_fp32,
        reinterpret_cast<const half*>(d->w13_svh_fp16),
        reinterpret_cast<const half*>(d->w2_suh_fp16), db->desk_dev,
        d->swiglu_limit, max_routes, d->inter_size, split_k);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }

  {
    const size_t k_h2 = static_cast<size_t>(d->inter_size >> 1);
    dim3 grid_w2(nb_w2 / 8, max_tiles);
    if (single_tok) {
      const size_t smem =
          1u * k_h2 * sizeof(half2) + 8u * WORDS * sizeof(uint32_t) + 128u * sizeof(float);
      w2_decode_grouped_accum_doorbell_kernel<K2, 1><<<grid_w2, 256, smem, cs>>>(
          d->out_fp32, reinterpret_cast<const half*>(d->ws_inter_rot_fp16),
          d->w2_trellis, reinterpret_cast<const half*>(d->w2_svh_fp16),
          db->desk_dev, kb_w2, nb_w2);
    } else {
      const size_t smem =
          4u * k_h2 * sizeof(half2) + 8u * WORDS * sizeof(uint32_t) + 128u * sizeof(float);
      w2_decode_grouped_accum_doorbell_kernel<K2, 4><<<grid_w2, 256, smem, cs>>>(
          d->out_fp32, reinterpret_cast<const half*>(d->ws_inter_rot_fp16),
          d->w2_trellis, reinterpret_cast<const half*>(d->w2_svh_fp16),
          db->desk_dev, kb_w2, nb_w2);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  return ONECAT_OK;
}

template <int K2>
static OnecatStatus launch_doorbell_cold(
    OnecatMoeExl3DoorbellImpl* db, const OnecatMoeExl3DoorbellExecDesc* d,
    cudaStream_t cs) {
  constexpr int WORDS = 4 * K2;
  const int max_routes = d->n_pad * kDbTopK;
  const int max_tiles = max_routes;
  const int kb_w13 = d->hidden_size / 16;
  const int nb_w13 = d->inter_size / 16;
  const int kb_w2 = d->inter_size / 16;
  const int nb_w2 = d->hidden_size / 16;
  const int split_k = (d->split_k > 0) ? d->split_k : 1;
  const bool single_tok = (d->n_pad == 1);

  {
    dim3 grid(d->hidden_size / 128, d->num_suh_projs, max_routes);
    had128_pre_w13_doorbell_cold_kernel<<<grid, 32, 0, cs>>>(
        reinterpret_cast<half*>(d->ws_x_rot_fp16),
        reinterpret_cast<const half*>(d->x_fp16), db->cold_layers_dev,
        db->desk_dev, d->layer_id, d->num_suh_projs, d->hidden_size);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }

  {
    dim3 grid_w13(nb_w13 / 8, 2, max_tiles * split_k);
    if (single_tok) {
      const size_t smem = 1u * 256u * sizeof(half2) + 8u * WORDS * sizeof(uint32_t);
      w13_decode_grouped_splitk_doorbell_cold_kernel<K2, 1><<<grid_w13, 256, smem, cs>>>(
          d->ws_partial_fp32, reinterpret_cast<const half*>(d->ws_x_rot_fp16),
          db->cold_layers_dev, db->desk_dev, d->layer_id, max_routes,
          d->num_suh_projs, kb_w13, nb_w13, split_k);
    } else {
      const size_t smem = 4u * 256u * sizeof(half2) + 8u * WORDS * sizeof(uint32_t);
      w13_decode_grouped_splitk_doorbell_cold_kernel<K2, 4><<<grid_w13, 256, smem, cs>>>(
          d->ws_partial_fp32, reinterpret_cast<const half*>(d->ws_x_rot_fp16),
          db->cold_layers_dev, db->desk_dev, d->layer_id, max_routes,
          d->num_suh_projs, kb_w13, nb_w13, split_k);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }

  {
    dim3 grid_sw(d->inter_size / 128, max_routes);
    swiglu_w2_in_doorbell_splitk_cold_kernel<<<grid_sw, 32, 0, cs>>>(
        reinterpret_cast<half*>(d->ws_inter_rot_fp16), d->ws_partial_fp32,
        db->cold_layers_dev, db->desk_dev, d->layer_id, d->swiglu_limit,
        max_routes, d->inter_size, split_k);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }

  {
    const size_t k_h2 = static_cast<size_t>(d->inter_size >> 1);
    dim3 grid_w2(nb_w2 / 8, max_tiles);
    if (single_tok) {
      const size_t smem =
          1u * k_h2 * sizeof(half2) + 8u * WORDS * sizeof(uint32_t) + 128u * sizeof(float);
      w2_decode_grouped_accum_doorbell_cold_kernel<K2, 1><<<grid_w2, 256, smem, cs>>>(
          d->out_fp32, reinterpret_cast<const half*>(d->ws_inter_rot_fp16),
          db->cold_layers_dev, db->desk_dev, d->layer_id, kb_w2, nb_w2);
    } else {
      const size_t smem =
          4u * k_h2 * sizeof(half2) + 8u * WORDS * sizeof(uint32_t) + 128u * sizeof(float);
      w2_decode_grouped_accum_doorbell_cold_kernel<K2, 4><<<grid_w2, 256, smem, cs>>>(
          d->out_fp32, reinterpret_cast<const half*>(d->ws_inter_rot_fp16),
          db->cold_layers_dev, db->desk_dev, d->layer_id, kb_w2, nb_w2);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  return ONECAT_OK;
}

}  // namespace
}  // namespace onecat::exl3

extern "C" {

OnecatStatus onecat_moe_exl3_doorbell_create(
    OnecatSession sess, OnecatMoeExl3Doorbell* out_db) {
  if (!sess || !out_db) {
    onecat::detail::set_last_error("onecat_moe_exl3_doorbell_create: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_db = nullptr;
  const int dev = onecat::detail::unwrap_device(sess);
  onecat::detail::ScopedDevice sd(dev);
  ONECAT_CUDA_CHECK(sd.err);

  void* mbx_host = nullptr;
  cudaError_t err = cudaHostAlloc(
      &mbx_host, sizeof(onecat::exl3::Exl3RankMailbox), cudaHostAllocMapped);
  if (err != cudaSuccess) {
    return onecat::detail::check_cuda_pinned_alloc(
        err, "onecat_moe_exl3_doorbell_create",
        sizeof(onecat::exl3::Exl3RankMailbox));
  }
  std::memset(mbx_host, 0, sizeof(onecat::exl3::Exl3RankMailbox));

  void* mbx_dev = nullptr;
  err = cudaHostGetDevicePointer(&mbx_dev, mbx_host, 0);
  if (err != cudaSuccess) {
    (void)cudaFreeHost(mbx_host);
    return onecat::detail::check_cuda(err, __FILE__, __LINE__);
  }

  void* desk_dev = nullptr;
  err = cudaMalloc(&desk_dev, sizeof(onecat::exl3::Exl3DoorbellDesk));
  if (err != cudaSuccess) {
    (void)cudaFreeHost(mbx_host);
    return onecat::detail::check_cuda(err, __FILE__, __LINE__);
  }
  err = cudaMemset(desk_dev, 0, sizeof(onecat::exl3::Exl3DoorbellDesk));
  if (err != cudaSuccess) {
    (void)cudaFree(desk_dev);
    (void)cudaFreeHost(mbx_host);
    return onecat::detail::check_cuda(err, __FILE__, __LINE__);
  }

  void* cold_layers_dev = nullptr;
  const size_t cl_bytes =
      sizeof(onecat::exl3::Exl3DoorbellColdLayer) * onecat::exl3::kDbMaxLayers;
  err = cudaMalloc(&cold_layers_dev, cl_bytes);
  if (err != cudaSuccess) {
    (void)cudaFree(desk_dev);
    (void)cudaFreeHost(mbx_host);
    return onecat::detail::check_cuda(err, __FILE__, __LINE__);
  }
  err = cudaMemset(cold_layers_dev, 0, cl_bytes);
  if (err != cudaSuccess) {
    (void)cudaFree(cold_layers_dev);
    (void)cudaFree(desk_dev);
    (void)cudaFreeHost(mbx_host);
    return onecat::detail::check_cuda(err, __FILE__, __LINE__);
  }

  auto* impl = new OnecatMoeExl3DoorbellImpl();
  impl->device_id = dev;
  impl->mbx_host = static_cast<onecat::exl3::Exl3RankMailbox*>(mbx_host);
  impl->mbx_dev = static_cast<onecat::exl3::Exl3RankMailbox*>(mbx_dev);
  impl->desk_dev = static_cast<onecat::exl3::Exl3DoorbellDesk*>(desk_dev);
  impl->cold_layers_dev =
      static_cast<onecat::exl3::Exl3DoorbellColdLayer*>(cold_layers_dev);
  *out_db = impl;
  return ONECAT_OK;
}

void onecat_moe_exl3_doorbell_destroy(OnecatMoeExl3Doorbell db) {
  if (!db) return;
  onecat::detail::ScopedDevice sd(db->device_id);
  if (db->cold_layers_dev) (void)cudaFree(db->cold_layers_dev);
  if (db->desk_dev) (void)cudaFree(db->desk_dev);
  if (db->mbx_host) (void)cudaFreeHost(db->mbx_host);
  delete db;
}

OnecatStatus onecat_moe_exl3_doorbell_register_cold_layer(
    OnecatMoeExl3Doorbell db, const OnecatMoeExl3DoorbellColdLayerDesc* desc,
    bool* out_uva_mapped) {
  if (out_uva_mapped) *out_uva_mapped = false;
  if (!db || !desc || !desc->cold_packed || desc->layer_id < 0 ||
      desc->layer_id >= onecat::exl3::kDbMaxLayers || desc->num_cold <= 0 ||
      desc->slab_bytes == 0 || desc->inter_size <= 0 ||
      (desc->inter_size % 128) != 0) {
    onecat::detail::set_last_error(
        "onecat_moe_exl3_doorbell_register_cold_layer: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(db->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  void* dev_ptr = nullptr;
  cudaError_t err = cudaHostGetDevicePointer(
      &dev_ptr, const_cast<uint8_t*>(desc->cold_packed), 0);
  onecat::exl3::Exl3DoorbellColdLayer cl{};
  if (err == cudaSuccess && dev_ptr != nullptr) {
    cl.cold_base_dev = static_cast<const uint8_t*>(dev_ptr);
    cl.slab_bytes = static_cast<int64_t>(desc->slab_bytes);
    cl.off0 = static_cast<int64_t>(desc->off0_w13_tr);
    cl.off1 = static_cast<int64_t>(desc->off1_w2_tr);
    cl.off2 = static_cast<int64_t>(desc->off2_w13_suh);
    cl.off3 = static_cast<int64_t>(desc->off3_w13_svh);
    cl.off4 = static_cast<int64_t>(desc->off4_w2_suh);
    cl.off5 = static_cast<int64_t>(desc->off5_w2_svh);
    cl.num_cold = desc->num_cold;
    cl.num_h128_blks = desc->inter_size / 128;
    db->has_any_cold_layer = true;
    if (out_uva_mapped) *out_uva_mapped = true;
  } else {
    (void)cudaGetLastError();
  }
  db->cold_layers_host[desc->layer_id] = cl;
  ONECAT_CUDA_CHECK(cudaMemcpy(
      db->cold_layers_dev + desc->layer_id, &cl, sizeof(cl),
      cudaMemcpyHostToDevice));
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_doorbell_set_gpu_share(
    OnecatMoeExl3Doorbell db, int32_t mode, int32_t fixed_pct) {
  if (!db || !db->mbx_host || mode < ONECAT_EXL3_DOORBELL_SHARE_OFF ||
      mode > ONECAT_EXL3_DOORBELL_SHARE_FIXED) {
    onecat::detail::set_last_error(
        "onecat_moe_exl3_doorbell_set_gpu_share: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  auto* mbx = db->mbx_host;
  const int32_t clamped_pct = std::max(0, std::min(100, fixed_pct));
  __atomic_store_n(&mbx->share_fixed_pct, clamped_pct, __ATOMIC_RELAXED);
  if (mode == ONECAT_EXL3_DOORBELL_SHARE_LEARN) {
    for (int k = 0; k < onecat::exl3::kDbShareKinds; ++k) {
      __atomic_store_n(&mbx->share_q16[k], static_cast<uint8_t>(4u),
                       __ATOMIC_RELAXED);
    }
  }
  __atomic_store_n(&mbx->share_mode, mode, __ATOMIC_RELEASE);
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_doorbell_begin(
    OnecatMoeExl3Doorbell db, const OnecatMoeExl3DoorbellBeginDesc* desc,
    OnecatStream stream) {
  if (!db || !desc || !desc->x_fp16 || !desc->topk_ids || !desc->topk_weights ||
      !desc->slot_map || desc->n_pad < 1 ||
      desc->n_pad > onecat::exl3::kDbMaxTok || desc->layer_id < 0 ||
      desc->layer_id >= onecat::exl3::kDbMaxLayers) {
    onecat::detail::set_last_error("onecat_moe_exl3_doorbell_begin: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  onecat::exl3::exl3_doorbell_begin_kernel<<<2, 256, 0, cs>>>(
      db->mbx_dev, db->desk_dev, db->cold_layers_dev,
      reinterpret_cast<const half*>(desc->x_fp16), desc->topk_ids,
      desc->topk_weights, desc->slot_map, desc->dead_mask, desc->n_pad,
      desc->layer_id);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_doorbell_hot_wait_add(
    OnecatMoeExl3Doorbell db, const OnecatMoeExl3DoorbellExecDesc* desc,
    OnecatStream stream) {
  if (!db || !desc || !desc->out_fp32 || !desc->x_fp16 || !desc->w13_trellis ||
      !desc->w13_suh_fp16 || !desc->w13_svh_fp16 || !desc->w2_trellis ||
      !desc->w2_suh_fp16 || !desc->w2_svh_fp16 || !desc->ws_x_rot_fp16 ||
      !desc->ws_partial_fp32 || !desc->ws_inter_rot_fp16 || desc->n_pad < 1 ||
      desc->n_pad > onecat::exl3::kDbMaxTok ||
      desc->hidden_size != onecat::exl3::kDbHidden || desc->inter_size <= 0 ||
      (desc->inter_size % 128) != 0 ||
      (desc->num_suh_projs != 1 && desc->num_suh_projs != 2)) {
    onecat::detail::set_last_error(
        "onecat_moe_exl3_doorbell_hot_wait_add: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);

  ONECAT_CUDA_CHECK(cudaMemsetAsync(
      desc->out_fp32, 0,
      static_cast<size_t>(desc->n_pad) * static_cast<size_t>(desc->hidden_size) *
          sizeof(float),
      cs));

  {
    const int max_routes = desc->n_pad * onecat::exl3::kDbTopK;
    dim3 grid(desc->hidden_size / 128, desc->num_suh_projs, max_routes);
    onecat::exl3::had128_pre_w13_doorbell_kernel<<<grid, 32, 0, cs>>>(
        reinterpret_cast<half*>(desc->ws_x_rot_fp16),
        reinterpret_cast<const half*>(desc->x_fp16),
        reinterpret_cast<const half*>(desc->w13_suh_fp16), db->desk_dev,
        desc->num_suh_projs, desc->hidden_size);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }

  OnecatStatus st = ONECAT_OK;
  switch (desc->k2) {
    case 2: st = onecat::exl3::launch_doorbell_hot<2>(db, desc, cs); break;
    case 3: st = onecat::exl3::launch_doorbell_hot<3>(db, desc, cs); break;
    case 4: st = onecat::exl3::launch_doorbell_hot<4>(db, desc, cs); break;
    case 5: st = onecat::exl3::launch_doorbell_hot<5>(db, desc, cs); break;
    case 6: st = onecat::exl3::launch_doorbell_hot<6>(db, desc, cs); break;
    case 7: st = onecat::exl3::launch_doorbell_hot<7>(db, desc, cs); break;
    case 8: st = onecat::exl3::launch_doorbell_hot<8>(db, desc, cs); break;
    case 10: st = onecat::exl3::launch_doorbell_hot<10>(db, desc, cs); break;
    case 12: st = onecat::exl3::launch_doorbell_hot<12>(db, desc, cs); break;
    default:
      onecat::detail::set_last_error(
          "onecat_moe_exl3_doorbell_hot_wait_add: unsupported k2=%d", desc->k2);
      return ONECAT_ERR_UNSUPPORTED;
  }
  if (st != ONECAT_OK) return st;

  const bool run_cold_share =
      db->has_any_cold_layer && db->mbx_host != nullptr &&
      __atomic_load_n(&db->mbx_host->share_mode, __ATOMIC_RELAXED) !=
          ONECAT_EXL3_DOORBELL_SHARE_OFF &&
      desc->layer_id >= 0 && desc->layer_id < onecat::exl3::kDbMaxLayers &&
      db->cold_layers_host[desc->layer_id].cold_base_dev != nullptr;
  if (run_cold_share) {
    switch (desc->k2) {
      case 2: st = onecat::exl3::launch_doorbell_cold<2>(db, desc, cs); break;
      case 3: st = onecat::exl3::launch_doorbell_cold<3>(db, desc, cs); break;
      case 4: st = onecat::exl3::launch_doorbell_cold<4>(db, desc, cs); break;
      case 5: st = onecat::exl3::launch_doorbell_cold<5>(db, desc, cs); break;
      case 6: st = onecat::exl3::launch_doorbell_cold<6>(db, desc, cs); break;
      case 7: st = onecat::exl3::launch_doorbell_cold<7>(db, desc, cs); break;
      case 8: st = onecat::exl3::launch_doorbell_cold<8>(db, desc, cs); break;
      case 10: st = onecat::exl3::launch_doorbell_cold<10>(db, desc, cs); break;
      case 12: st = onecat::exl3::launch_doorbell_cold<12>(db, desc, cs); break;
      default:
        onecat::detail::set_last_error(
            "onecat_moe_exl3_doorbell_hot_wait_add: unsupported k2=%d", desc->k2);
        return ONECAT_ERR_UNSUPPORTED;
    }
    if (st != ONECAT_OK) return st;
  }

  const uint64_t timeout_cycles =
      static_cast<uint64_t>(std::max<int32_t>(100, desc->timeout_ms)) *
      1500000ULL;
  onecat::exl3::exl3_doorbell_wait_kernel<<<1, 1, 0, cs>>>(
      db->mbx_dev, db->desk_dev, desc->layer_id, timeout_cycles);
  ONECAT_CUDA_CHECK(cudaGetLastError());

  {
    dim3 grid_add(onecat::exl3::kDbHidden / (128 * 4), desc->n_pad);
    onecat::exl3::exl3_doorbell_add_kernel<<<grid_add, 128, 0, cs>>>(
        desc->out_fp32, db->mbx_dev, db->desk_dev, desc->n_pad);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_doorbell_poll_status(
    OnecatMoeExl3Doorbell db, uint32_t* out_fault, uint32_t* out_fault_layer,
    uint32_t* out_fault_turn, uint32_t* out_seen_round_seq) {
  if (!db || !db->mbx_host) {
    onecat::detail::set_last_error("onecat_moe_exl3_doorbell_poll_status: invalid db");
    return ONECAT_ERR_INVALID_ARG;
  }
  auto* mbx = db->mbx_host;
  if (out_fault) *out_fault = __atomic_load_n(&mbx->fault, __ATOMIC_ACQUIRE);
  if (out_fault_layer) *out_fault_layer = mbx->fault_layer;
  if (out_fault_turn) *out_fault_turn = mbx->fault_turn;
  if (out_seen_round_seq) {
    *out_seen_round_seq = __atomic_load_n(&mbx->seen_round_seq, __ATOMIC_ACQUIRE);
  }
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_doorbell_copy_seen(
    OnecatMoeExl3Doorbell db, uint32_t round_seq, int32_t layer_id,
    int32_t* out_eids, int32_t cap, int32_t* out_n_seen, int32_t* out_n_hot) {
  if (!db || !db->mbx_host || layer_id < 0 ||
      layer_id >= onecat::exl3::kDbMaxLayers || cap < 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_doorbell_copy_seen: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  auto* mbx = db->mbx_host;
  const uint32_t rslot = round_seq & (onecat::exl3::kDbSeenRing - 1);
  const int32_t n_seen = static_cast<int32_t>(mbx->seen_counts[rslot][layer_id]);
  const int32_t n_hot = static_cast<int32_t>(mbx->seen_hot_counts[rslot][layer_id]);
  const int32_t n_copy = std::min(n_seen, cap);
  if (out_eids && n_copy > 0) {
    const int16_t* src = &mbx->seen_eids[rslot][layer_id][0];
    for (int32_t i = 0; i < n_copy; ++i) {
      out_eids[i] = static_cast<int32_t>(src[i]);
    }
  }
  if (out_n_seen) *out_n_seen = n_copy;
  if (out_n_hot) *out_n_hot = n_hot;
  return ONECAT_OK;
}

}  // extern "C"
