// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Portable CUDA EXL3 (mul1 codebook, Block-H128) Decode, Prefill,
// Weight Reconstruction & Async Slab Transfer Kernels (SM70 / SM80 / SM86).
// STRICT HYGIENE: Zero Torch / Python / getenv / local-memory spills.

#include "kernels/moe/moe_exl3_common.cuh"
#include "onecat/ops_moe_exl3.h"
#include "runtime/internal.hpp"

#include <cstring>

namespace onecat::exl3 {
namespace {

__global__ void had128_lastdim_scale_kernel(
    half* __restrict__ out, const half* __restrict__ inp,
    const half* __restrict__ pre_scale, const half* __restrict__ post_scale,
    int R, int C) {
  const int blk128 = blockIdx.x;
  const int row = blockIdx.y;
  if (row >= R) return;

  const int lane = threadIdx.x;
  const int base = blk128 * 128 + lane;
  const half* row_in = inp + static_cast<int64_t>(row) * C;

  float v0 = __half2float(row_in[base]);
  float v1 = __half2float(row_in[base + 32]);
  float v2 = __half2float(row_in[base + 64]);
  float v3 = __half2float(row_in[base + 96]);

  if (pre_scale != nullptr) {
    v0 *= __half2float(pre_scale[base]);
    v1 *= __half2float(pre_scale[base + 32]);
    v2 *= __half2float(pre_scale[base + 64]);
    v3 *= __half2float(pre_scale[base + 96]);
  }

  fwht128_warp_4elem(v0, v1, v2, v3, lane);

  if (post_scale != nullptr) {
    v0 *= __half2float(post_scale[base]);
    v1 *= __half2float(post_scale[base + 32]);
    v2 *= __half2float(post_scale[base + 64]);
    v3 *= __half2float(post_scale[base + 96]);
  }

  half* row_out = out + static_cast<int64_t>(row) * C;
  row_out[base] = __float2half(v0);
  row_out[base + 32] = __float2half(v1);
  row_out[base + 64] = __float2half(v2);
  row_out[base + 96] = __float2half(v3);
}

__global__ void had128_pre_w13_grouped_kernel(
    half* __restrict__ x_rot, const half* __restrict__ x,
    const half* __restrict__ w13_suh, const half* __restrict__ ovf_suh,
    const int32_t* __restrict__ slots, const int64_t* __restrict__ r_tok,
    int num_routes, int num_projs, int K_in) {
  const int blk128 = blockIdx.x;
  const int proj = blockIdx.y;
  const int route = blockIdx.z;
  if (route >= num_routes) return;

  const int lane = threadIdx.x;
  const int base = blk128 * 128 + lane;
  const int raw_slot = slots[route];
  const half* suh_bank = (raw_slot >= 0) ? w13_suh : ovf_suh;
  const int slot = (raw_slot >= 0) ? raw_slot : -(raw_slot + 1);
  const int64_t tok = r_tok[route];

  const half* x_ptr = x + tok * K_in;
  const half* suh_ptr =
      suh_bank + (static_cast<int64_t>(slot) * num_projs + proj) * K_in;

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

__global__ void prefill_gather_had128_w13_kernel(
    half* __restrict__ x_rot, const half* __restrict__ x_full,
    const int64_t* __restrict__ t_idx, const half* __restrict__ w13_suh,
    int n_tok, int num_projs, int K_in) {
  const int blk128 = blockIdx.x;
  const int proj = blockIdx.y;
  const int r = blockIdx.z;
  if (r >= n_tok) return;

  const int lane = threadIdx.x;
  const int base = blk128 * 128 + lane;
  const half* x_ptr = x_full + t_idx[r] * K_in;
  const half* suh_ptr = w13_suh + static_cast<int64_t>(proj) * K_in;

  float v0 = __half2float(x_ptr[base]) * __half2float(suh_ptr[base]);
  float v1 = __half2float(x_ptr[base + 32]) * __half2float(suh_ptr[base + 32]);
  float v2 = __half2float(x_ptr[base + 64]) * __half2float(suh_ptr[base + 64]);
  float v3 = __half2float(x_ptr[base + 96]) * __half2float(suh_ptr[base + 96]);

  fwht128_warp_4elem(v0, v1, v2, v3, lane);

  half* out_ptr = x_rot + (static_cast<int64_t>(proj) * n_tok + r) * K_in;
  out_ptr[base] = __float2half(v0);
  out_ptr[base + 32] = __float2half(v1);
  out_ptr[base + 64] = __float2half(v2);
  out_ptr[base + 96] = __float2half(v3);
}

template <int K2>
__global__ __launch_bounds__(256) void reconstruct_inner_fp16_kernel(
    half* __restrict__ out_fp16, const uint16_t* __restrict__ trellis, int kb,
    int nb_out, int nb_full, int nb_offset) {
  constexpr int WORDS = 4 * K2;
  constexpr int W_U16 = 8 * K2;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int bk = blockIdx.y;
  const int bn_base = blockIdx.x * 8;
  const int bn = bn_base + warp_id;

  __shared__ uint32_t s_packed[8][WORDS];
  __shared__ half2 s_tile_t[8][16][8];

  if (bn < nb_out) {
    const uint16_t* tile_u16 =
        trellis + (static_cast<int64_t>(bk) * nb_full + (nb_offset + bn)) * W_U16;
    const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(tile_u16);
#pragma unroll
    for (int i = lane; i < WORDS; i += 32) {
      s_packed[warp_id][i] = __ldg(tile_u32 + i);
    }
    __syncwarp();

    const DqLaneMeta<K2> meta(lane);
    half2 f00, f01, f10, f11;
    dq8_mul1<K2>(s_packed[warp_id], meta, f00, f01, f10, f11);

    const int col0 = lane >> 2;
    const int col1 = col0 + 8;
    const int r2 = lane & 3;
    s_tile_t[warp_id][col0][r2] = f00;
    s_tile_t[warp_id][col0][r2 + 4] = f01;
    s_tile_t[warp_id][col1][r2] = f10;
    s_tile_t[warp_id][col1][r2 + 4] = f11;
    __syncwarp();

    const int col = lane >> 1;
    const int half_k = lane & 1;
    const int4 val = reinterpret_cast<const int4*>(&s_tile_t[warp_id][col][half_k * 4])[0];
    int4* dst_i4 = reinterpret_cast<int4*>(out_fp16) +
                   (static_cast<int64_t>(bn * 16 + col) * kb + bk) * 2 + half_k;
    *dst_i4 = val;
  }
}

template <int K2>
__global__ __launch_bounds__(256) void reconstruct_expert_fp16_kernel(
    half* __restrict__ w1_out, half* __restrict__ w3_out,
    half* __restrict__ w2_out, const uint16_t* __restrict__ w1_tr,
    const uint16_t* __restrict__ w3_tr, const uint16_t* __restrict__ w2_tr,
    int kb_w13, int nb_w13, int x13, int n13_blocks, int x2) {
  constexpr int WORDS = 4 * K2;
  constexpr int W_U16 = 8 * K2;

  const int bid = blockIdx.x;
  half* out_fp16;
  const uint16_t* trellis;
  int kb;
  int nb;
  int bk;
  int bn_base;
  if (bid < n13_blocks) {
    out_fp16 = w1_out;
    trellis = w1_tr;
    kb = kb_w13;
    nb = nb_w13;
    bk = bid / x13;
    bn_base = (bid - bk * x13) * 8;
  } else if (bid < 2 * n13_blocks) {
    const int local = bid - n13_blocks;
    out_fp16 = w3_out;
    trellis = w3_tr;
    kb = kb_w13;
    nb = nb_w13;
    bk = local / x13;
    bn_base = (local - bk * x13) * 8;
  } else {
    const int local = bid - 2 * n13_blocks;
    out_fp16 = w2_out;
    trellis = w2_tr;
    kb = nb_w13;
    nb = kb_w13;
    bk = local / x2;
    bn_base = (local - bk * x2) * 8;
  }

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int bn = bn_base + warp_id;

  __shared__ uint32_t s_packed[8][WORDS];
  __shared__ half2 s_tile_t[8][16][8];

  if (bn < nb) {
    const uint16_t* tile_u16 =
        trellis + (static_cast<int64_t>(bk) * nb + bn) * W_U16;
    const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(tile_u16);
#pragma unroll
    for (int i = lane; i < WORDS; i += 32) {
      s_packed[warp_id][i] = __ldg(tile_u32 + i);
    }
    __syncwarp();

    const DqLaneMeta<K2> meta(lane);
    half2 f00, f01, f10, f11;
    dq8_mul1<K2>(s_packed[warp_id], meta, f00, f01, f10, f11);

    const int col0 = lane >> 2;
    const int col1 = col0 + 8;
    const int r2 = lane & 3;
    s_tile_t[warp_id][col0][r2] = f00;
    s_tile_t[warp_id][col0][r2 + 4] = f01;
    s_tile_t[warp_id][col1][r2] = f10;
    s_tile_t[warp_id][col1][r2 + 4] = f11;
    __syncwarp();

    const int col = lane >> 1;
    const int half_k = lane & 1;
    const int4 val = reinterpret_cast<const int4*>(&s_tile_t[warp_id][col][half_k * 4])[0];
    int4* dst_i4 = reinterpret_cast<int4*>(out_fp16) +
                   (static_cast<int64_t>(bn * 16 + col) * kb + bk) * 2 + half_k;
    *dst_i4 = val;
  }
}

__global__ void prefill_w13_epilogue_swiglu_w2_in_kernel(
    half* __restrict__ inter_rot, const half* __restrict__ g_rot,
    const half* __restrict__ u_rot, const float* __restrict__ w_e,
    const half* __restrict__ w13_svh, const half* __restrict__ w2_suh,
    float swiglu_limit, int n_tok, int M, int stride_gu) {
  const int blk128 = blockIdx.x;
  const int r = blockIdx.y;
  if (r >= n_tok) return;

  const int lane = threadIdx.x;
  const int base = blk128 * 128 + lane;

  const half* row_g = g_rot + static_cast<int64_t>(r) * stride_gu;
  const half* row_u = u_rot + static_cast<int64_t>(r) * stride_gu;
  const half* svh_g = w13_svh;
  const half* svh_u = w13_svh + M;

  float g0 = __half2float(row_g[base]);
  float g1 = __half2float(row_g[base + 32]);
  float g2 = __half2float(row_g[base + 64]);
  float g3 = __half2float(row_g[base + 96]);
  fwht128_warp_4elem(g0, g1, g2, g3, lane);
  g0 *= __half2float(svh_g[base]);
  g1 *= __half2float(svh_g[base + 32]);
  g2 *= __half2float(svh_g[base + 64]);
  g3 *= __half2float(svh_g[base + 96]);

  float u0 = __half2float(row_u[base]);
  float u1 = __half2float(row_u[base + 32]);
  float u2 = __half2float(row_u[base + 64]);
  float u3 = __half2float(row_u[base + 96]);
  fwht128_warp_4elem(u0, u1, u2, u3, lane);
  u0 *= __half2float(svh_u[base]);
  u1 *= __half2float(svh_u[base + 32]);
  u2 *= __half2float(svh_u[base + 64]);
  u3 *= __half2float(svh_u[base + 96]);

  const float rw = w_e[r];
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
    ov[j] = (g / (1.0f + __expf(-g))) * u * rw * __half2float(w2_suh[base + j * 32]);
  }

  fwht128_warp_4elem(ov[0], ov[1], ov[2], ov[3], lane);

  half* dst = inter_rot + static_cast<int64_t>(r) * M;
  dst[base] = __float2half(ov[0]);
  dst[base + 32] = __float2half(ov[1]);
  dst[base + 64] = __float2half(ov[2]);
  dst[base + 96] = __float2half(ov[3]);
}

__global__ void prefill_w2_epilogue_scatter_add_kernel(
    float* __restrict__ out_acc, const half* __restrict__ y_rot,
    const int64_t* __restrict__ t_idx, const half* __restrict__ w2_svh,
    int n_tok, int N_out) {
  const int blk128 = blockIdx.x;
  const int r = blockIdx.y;
  if (r >= n_tok) return;

  const int lane = threadIdx.x;
  const int base = blk128 * 128 + lane;
  const half* src = y_rot + static_cast<int64_t>(r) * N_out;

  float v0 = __half2float(src[base]);
  float v1 = __half2float(src[base + 32]);
  float v2 = __half2float(src[base + 64]);
  float v3 = __half2float(src[base + 96]);

  fwht128_warp_4elem(v0, v1, v2, v3, lane);

  v0 *= __half2float(w2_svh[base]);
  v1 *= __half2float(w2_svh[base + 32]);
  v2 *= __half2float(w2_svh[base + 64]);
  v3 *= __half2float(w2_svh[base + 96]);

  float* dst = out_acc + t_idx[r] * N_out;
  dst[base] += v0;
  dst[base + 32] += v1;
  dst[base + 64] += v2;
  dst[base + 96] += v3;
}

template <int K2, int MAX_M>
__global__ __launch_bounds__(256, 2) void w13_decode_grouped_splitk_kernel(
    float* __restrict__ partial_f32, const half* __restrict__ x_rot,
    const uint16_t* __restrict__ trellis,
    const uint16_t* __restrict__ ovf_trellis,
    const int32_t* __restrict__ tile_slot, const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ tile_routes, int num_tiles, int num_routes,
    int num_suh_projs, int kb, int nb, int split_k) {
  constexpr int WORDS = 4 * K2;
  constexpr int W_U16 = 8 * K2;
  constexpr int KB_TILE = 32;
  constexpr int TILE_H2 = KB_TILE * 8;

  const int blk128 = blockIdx.x;
  const int proj = blockIdx.y;
  const int z = blockIdx.z;
  const int sk = z % split_k;
  const int tile_idx = z / split_k;
  if (tile_idx >= num_tiles) return;

  const int kb_chunk = (kb + split_k - 1) / split_k;
  const int bk_start = sk * kb_chunk;
  const int bk_end = (bk_start + kb_chunk < kb) ? (bk_start + kb_chunk) : kb;
  if (bk_end <= bk_start) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int raw_slot = tile_slot[tile_idx];
  const uint16_t* tr_bank = (raw_slot >= 0) ? trellis : ovf_trellis;
  const int slot = (raw_slot >= 0) ? raw_slot : -(raw_slot + 1);
  const int m = tile_m[tile_idx];

  const int K_in = kb * 16;
  const int N_out = nb * 16;
  const int x_proj = (num_suh_projs == 1) ? 0 : proj;

  int r_idx[MAX_M];
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    r_idx[g] = (g < m) ? tile_routes[tile_idx * 4 + g] : 0;
  }

  extern __shared__ uint8_t smem_raw[];
  half2* s_x2 = reinterpret_cast<half2*>(smem_raw);
  uint32_t* s_packed = reinterpret_cast<uint32_t*>(s_x2 + MAX_M * TILE_H2);

  const int bn = blk128 * 8 + warp_id;
  const int64_t base_tile_u16 =
      ((static_cast<int64_t>(slot) * 2 + proj) * kb + bk_start) * nb * W_U16 +
      static_cast<int64_t>(bn) * W_U16;
  const int64_t row_stride_u32 = static_cast<int64_t>(nb) * WORDS;
  const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(tr_bank + base_tile_u16);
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
                     ((static_cast<int64_t>(sk) * num_routes + r_idx[g]) * 2 + proj) * N_out;
        dst[col] = a0;
        dst[col + 8] = a1;
      }
    }
  }
}

__global__ void swiglu_w2_in_decode_splitk_kernel(
    half* __restrict__ inter_rot, const float* __restrict__ partial_f32,
    const float* __restrict__ route_w, const half* __restrict__ w13_svh,
    const half* __restrict__ w2_suh, const half* __restrict__ ovf_w13_svh,
    const half* __restrict__ ovf_w2_suh, const int32_t* __restrict__ slot_ids,
    float swiglu_limit, int num_routes, int M, int split_k) {
  const int blk128 = blockIdx.x;
  const int route = blockIdx.y;
  if (route >= num_routes) return;

  const int lane = threadIdx.x;
  const int base = blk128 * 128 + lane;
  const int raw_slot = slot_ids[route];
  const half* svh_bank = (raw_slot >= 0) ? w13_svh : ovf_w13_svh;
  const half* suh_bank = (raw_slot >= 0) ? w2_suh : ovf_w2_suh;
  const int slot = (raw_slot >= 0) ? raw_slot : -(raw_slot + 1);
  const float rw = route_w[route];

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  const int64_t stride_sk = static_cast<int64_t>(num_routes) * 2 * M;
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

  const half* svh_g = svh_bank + static_cast<int64_t>(slot) * 2 * M;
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

  const half* suh_ptr = suh_bank + static_cast<int64_t>(slot) * M;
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
__global__ __launch_bounds__(256, 2) void w2_decode_grouped_accum_kernel(
    float* __restrict__ out_fp32, const half* __restrict__ inter_rot,
    const uint16_t* __restrict__ trellis, const half* __restrict__ w2_svh,
    const uint16_t* __restrict__ ovf_trellis, const half* __restrict__ ovf_w2_svh,
    const int32_t* __restrict__ tile_slot, const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ tile_routes, const int64_t* __restrict__ route_tok,
    int num_tiles, int kb, int nb) {
  constexpr int WORDS = 4 * K2;
  constexpr int W_U16 = 8 * K2;

  const int blk128 = blockIdx.x;
  const int tile_idx = blockIdx.y;
  if (tile_idx >= num_tiles) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const int raw_slot = tile_slot[tile_idx];
  const uint16_t* tr_bank = (raw_slot >= 0) ? trellis : ovf_trellis;
  const half* svh_bank = (raw_slot >= 0) ? w2_svh : ovf_w2_svh;
  const int slot = (raw_slot >= 0) ? raw_slot : -(raw_slot + 1);
  const int m = tile_m[tile_idx];

  int r_idx[MAX_M];
  int64_t t_idx[MAX_M];
#pragma unroll
  for (int g = 0; g < MAX_M; ++g) {
    r_idx[g] = (g < m) ? tile_routes[tile_idx * 4 + g] : 0;
    t_idx[g] = (g < m) ? route_tok[r_idx[g]] : 0;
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
  const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(tr_bank + base_tile_u16);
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
    const half* svh_ptr = svh_bank + static_cast<int64_t>(slot) * N_out;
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

static inline size_t align_up_256(size_t x) {
  return (x + 255u) & ~size_t{255};
}

template <int K2>
static OnecatStatus launch_grouped_w13_w2(
    const OnecatMoeExl3DecodeGroupedDesc* d, cudaStream_t cs) {
  constexpr int WORDS = 4 * K2;
  const int kb_w13 = d->hidden_size / 16;
  const int nb_w13 = d->inter_size / 16;
  const int kb_w2 = d->inter_size / 16;
  const int nb_w2 = d->hidden_size / 16;
  const int split_k = (d->split_k > 0) ? d->split_k : 1;
  const int max_m = (d->max_m <= 1) ? 1 : (d->max_m == 2 ? 2 : 4);

  {
    dim3 grid_w13(nb_w13 / 8, 2, d->num_tiles * split_k);
    if (max_m == 1) {
      const size_t smem = 1u * 256u * sizeof(half2) + 8u * WORDS * sizeof(uint32_t);
      w13_decode_grouped_splitk_kernel<K2, 1><<<grid_w13, 256, smem, cs>>>(
          d->ws_partial_fp32, reinterpret_cast<const half*>(d->ws_x_rot_fp16),
          d->w13_trellis, d->ovf_w13_trellis, d->tile_slot, d->tile_m,
          d->tile_routes, d->num_tiles, d->num_routes, d->num_suh_projs,
          kb_w13, nb_w13, split_k);
    } else if (max_m == 2) {
      const size_t smem = 2u * 256u * sizeof(half2) + 8u * WORDS * sizeof(uint32_t);
      w13_decode_grouped_splitk_kernel<K2, 2><<<grid_w13, 256, smem, cs>>>(
          d->ws_partial_fp32, reinterpret_cast<const half*>(d->ws_x_rot_fp16),
          d->w13_trellis, d->ovf_w13_trellis, d->tile_slot, d->tile_m,
          d->tile_routes, d->num_tiles, d->num_routes, d->num_suh_projs,
          kb_w13, nb_w13, split_k);
    } else {
      const size_t smem = 4u * 256u * sizeof(half2) + 8u * WORDS * sizeof(uint32_t);
      w13_decode_grouped_splitk_kernel<K2, 4><<<grid_w13, 256, smem, cs>>>(
          d->ws_partial_fp32, reinterpret_cast<const half*>(d->ws_x_rot_fp16),
          d->w13_trellis, d->ovf_w13_trellis, d->tile_slot, d->tile_m,
          d->tile_routes, d->num_tiles, d->num_routes, d->num_suh_projs,
          kb_w13, nb_w13, split_k);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }

  {
    dim3 grid_sw(d->inter_size / 128, d->num_routes);
    swiglu_w2_in_decode_splitk_kernel<<<grid_sw, 32, 0, cs>>>(
        reinterpret_cast<half*>(d->ws_inter_rot_fp16), d->ws_partial_fp32,
        d->route_weights, reinterpret_cast<const half*>(d->w13_svh_fp16),
        reinterpret_cast<const half*>(d->w2_suh_fp16),
        reinterpret_cast<const half*>(d->ovf_w13_svh_fp16),
        reinterpret_cast<const half*>(d->ovf_w2_suh_fp16), d->route_slots,
        d->swiglu_limit, d->num_routes, d->inter_size, split_k);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }

  {
    const size_t k_h2 = static_cast<size_t>(d->inter_size >> 1);
    dim3 grid_w2(nb_w2 / 8, d->num_tiles);
    if (max_m == 1) {
      const size_t smem =
          1u * k_h2 * sizeof(half2) + 8u * WORDS * sizeof(uint32_t) + 128u * sizeof(float);
      w2_decode_grouped_accum_kernel<K2, 1><<<grid_w2, 256, smem, cs>>>(
          d->out_fp32, reinterpret_cast<const half*>(d->ws_inter_rot_fp16),
          d->w2_trellis, reinterpret_cast<const half*>(d->w2_svh_fp16),
          d->ovf_w2_trellis, reinterpret_cast<const half*>(d->ovf_w2_svh_fp16),
          d->tile_slot, d->tile_m, d->tile_routes, d->route_tokens,
          d->num_tiles, kb_w2, nb_w2);
    } else if (max_m == 2) {
      const size_t smem =
          2u * k_h2 * sizeof(half2) + 8u * WORDS * sizeof(uint32_t) + 128u * sizeof(float);
      w2_decode_grouped_accum_kernel<K2, 2><<<grid_w2, 256, smem, cs>>>(
          d->out_fp32, reinterpret_cast<const half*>(d->ws_inter_rot_fp16),
          d->w2_trellis, reinterpret_cast<const half*>(d->w2_svh_fp16),
          d->ovf_w2_trellis, reinterpret_cast<const half*>(d->ovf_w2_svh_fp16),
          d->tile_slot, d->tile_m, d->tile_routes, d->route_tokens,
          d->num_tiles, kb_w2, nb_w2);
    } else {
      const size_t smem =
          4u * k_h2 * sizeof(half2) + 8u * WORDS * sizeof(uint32_t) + 128u * sizeof(float);
      w2_decode_grouped_accum_kernel<K2, 4><<<grid_w2, 256, smem, cs>>>(
          d->out_fp32, reinterpret_cast<const half*>(d->ws_inter_rot_fp16),
          d->w2_trellis, reinterpret_cast<const half*>(d->w2_svh_fp16),
          d->ovf_w2_trellis, reinterpret_cast<const half*>(d->ovf_w2_svh_fp16),
          d->tile_slot, d->tile_m, d->tile_routes, d->route_tokens,
          d->num_tiles, kb_w2, nb_w2);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  return ONECAT_OK;
}

}  // namespace
}  // namespace onecat::exl3

extern "C" {

OnecatStatus onecat_moe_exl3_had128_scale(const OnecatMoeExl3Had128Desc* desc,
                                          OnecatStream stream) {
  if (!desc || !desc->out_fp16 || !desc->in_fp16 || desc->rows < 0 ||
      desc->cols <= 0 || (desc->cols % 128) != 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_had128_scale: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->rows == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  dim3 grid(desc->cols / 128, desc->rows);
  onecat::exl3::had128_lastdim_scale_kernel<<<grid, 32, 0, cs>>>(
      reinterpret_cast<half*>(desc->out_fp16),
      reinterpret_cast<const half*>(desc->in_fp16),
      reinterpret_cast<const half*>(desc->pre_scale_fp16),
      reinterpret_cast<const half*>(desc->post_scale_fp16), desc->rows,
      desc->cols);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_reconstruct_fp16(
    const OnecatMoeExl3ReconstructDesc* desc, OnecatStream stream) {
  if (!desc || !desc->out_fp16 || !desc->trellis || desc->kb <= 0 ||
      desc->nb_out <= 0 || desc->nb_full < desc->nb_offset + desc->nb_out ||
      desc->nb_offset < 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_reconstruct_fp16: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  dim3 grid((desc->nb_out + 7) / 8, desc->kb);
  auto* out = reinterpret_cast<half*>(desc->out_fp16);
  switch (desc->k2) {
    case 2:
      onecat::exl3::reconstruct_inner_fp16_kernel<2><<<grid, 256, 0, cs>>>(
          out, desc->trellis, desc->kb, desc->nb_out, desc->nb_full, desc->nb_offset);
      break;
    case 3:
      onecat::exl3::reconstruct_inner_fp16_kernel<3><<<grid, 256, 0, cs>>>(
          out, desc->trellis, desc->kb, desc->nb_out, desc->nb_full, desc->nb_offset);
      break;
    case 4:
      onecat::exl3::reconstruct_inner_fp16_kernel<4><<<grid, 256, 0, cs>>>(
          out, desc->trellis, desc->kb, desc->nb_out, desc->nb_full, desc->nb_offset);
      break;
    case 5:
      onecat::exl3::reconstruct_inner_fp16_kernel<5><<<grid, 256, 0, cs>>>(
          out, desc->trellis, desc->kb, desc->nb_out, desc->nb_full, desc->nb_offset);
      break;
    case 6:
      onecat::exl3::reconstruct_inner_fp16_kernel<6><<<grid, 256, 0, cs>>>(
          out, desc->trellis, desc->kb, desc->nb_out, desc->nb_full, desc->nb_offset);
      break;
    case 7:
      onecat::exl3::reconstruct_inner_fp16_kernel<7><<<grid, 256, 0, cs>>>(
          out, desc->trellis, desc->kb, desc->nb_out, desc->nb_full, desc->nb_offset);
      break;
    case 8:
      onecat::exl3::reconstruct_inner_fp16_kernel<8><<<grid, 256, 0, cs>>>(
          out, desc->trellis, desc->kb, desc->nb_out, desc->nb_full, desc->nb_offset);
      break;
    case 10:
      onecat::exl3::reconstruct_inner_fp16_kernel<10><<<grid, 256, 0, cs>>>(
          out, desc->trellis, desc->kb, desc->nb_out, desc->nb_full, desc->nb_offset);
      break;
    case 12:
      onecat::exl3::reconstruct_inner_fp16_kernel<12><<<grid, 256, 0, cs>>>(
          out, desc->trellis, desc->kb, desc->nb_out, desc->nb_full, desc->nb_offset);
      break;
    default:
      onecat::detail::set_last_error(
          "onecat_moe_exl3_reconstruct_fp16: unsupported k2=%d", desc->k2);
      return ONECAT_ERR_UNSUPPORTED;
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_reconstruct_expert_fp16(
    const OnecatMoeExl3ReconstructExpertDesc* desc, OnecatStream stream) {
  if (!desc || !desc->w1_out_fp16 || !desc->w3_out_fp16 || !desc->w2_out_fp16 ||
      !desc->w1_trellis || !desc->w3_trellis || !desc->w2_trellis ||
      desc->kb_w13 <= 0 || desc->nb_w13 <= 0) {
    onecat::detail::set_last_error(
        "onecat_moe_exl3_reconstruct_expert_fp16: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const int x13 = (desc->nb_w13 + 7) / 8;
  const int n13 = x13 * desc->kb_w13;
  const int x2 = (desc->kb_w13 + 7) / 8;
  const int n2 = x2 * desc->nb_w13;
  dim3 grid(2 * n13 + n2, 1, 1);
  auto* w1 = reinterpret_cast<half*>(desc->w1_out_fp16);
  auto* w3 = reinterpret_cast<half*>(desc->w3_out_fp16);
  auto* w2 = reinterpret_cast<half*>(desc->w2_out_fp16);
  auto launch = [&]<int K2>() {
    onecat::exl3::reconstruct_expert_fp16_kernel<K2><<<grid, 256, 0, cs>>>(
        w1, w3, w2, desc->w1_trellis, desc->w3_trellis, desc->w2_trellis,
        desc->kb_w13, desc->nb_w13, x13, n13, x2);
  };
  switch (desc->k2) {
    case 2: launch.template operator()<2>(); break;
    case 3: launch.template operator()<3>(); break;
    case 4: launch.template operator()<4>(); break;
    case 5: launch.template operator()<5>(); break;
    case 6: launch.template operator()<6>(); break;
    case 7: launch.template operator()<7>(); break;
    case 8: launch.template operator()<8>(); break;
    case 10: launch.template operator()<10>(); break;
    case 12: launch.template operator()<12>(); break;
    default:
      onecat::detail::set_last_error(
          "onecat_moe_exl3_reconstruct_expert_fp16: unsupported k2=%d", desc->k2);
      return ONECAT_ERR_UNSUPPORTED;
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_prefill_gather_had128(
    const OnecatMoeExl3PrefillGatherDesc* desc, OnecatStream stream) {
  if (!desc || !desc->x_rot_fp16 || !desc->x_full_fp16 || !desc->token_indices ||
      !desc->w13_suh_fp16 || desc->num_tokens < 0 ||
      (desc->num_projs != 1 && desc->num_projs != 2) ||
      desc->hidden_size <= 0 || (desc->hidden_size % 128) != 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_prefill_gather_had128: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  dim3 grid(desc->hidden_size / 128, desc->num_projs, desc->num_tokens);
  onecat::exl3::prefill_gather_had128_w13_kernel<<<grid, 32, 0, cs>>>(
      reinterpret_cast<half*>(desc->x_rot_fp16),
      reinterpret_cast<const half*>(desc->x_full_fp16), desc->token_indices,
      reinterpret_cast<const half*>(desc->w13_suh_fp16), desc->num_tokens,
      desc->num_projs, desc->hidden_size);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_prefill_w13_epilogue(
    const OnecatMoeExl3PrefillEpilogueDesc* desc, OnecatStream stream) {
  if (!desc || !desc->inter_rot_fp16 || !desc->g_rot_fp16 || !desc->u_rot_fp16 ||
      !desc->route_weights || !desc->w13_svh_fp16 || !desc->w2_suh_fp16 ||
      desc->num_tokens < 0 || desc->inter_size <= 0 ||
      (desc->inter_size % 128) != 0 || desc->stride_gu < desc->inter_size) {
    onecat::detail::set_last_error("onecat_moe_exl3_prefill_w13_epilogue: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  dim3 grid(desc->inter_size / 128, desc->num_tokens);
  onecat::exl3::prefill_w13_epilogue_swiglu_w2_in_kernel<<<grid, 32, 0, cs>>>(
      reinterpret_cast<half*>(desc->inter_rot_fp16),
      reinterpret_cast<const half*>(desc->g_rot_fp16),
      reinterpret_cast<const half*>(desc->u_rot_fp16), desc->route_weights,
      reinterpret_cast<const half*>(desc->w13_svh_fp16),
      reinterpret_cast<const half*>(desc->w2_suh_fp16), desc->swiglu_limit,
      desc->num_tokens, desc->inter_size, desc->stride_gu);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_prefill_w2_scatter_add(
    const OnecatMoeExl3PrefillScatterDesc* desc, OnecatStream stream) {
  if (!desc || !desc->out_acc_fp32 || !desc->y_rot_fp16 || !desc->token_indices ||
      !desc->w2_svh_fp16 || desc->num_tokens < 0 || desc->hidden_size <= 0 ||
      (desc->hidden_size % 128) != 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_prefill_w2_scatter_add: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  dim3 grid(desc->hidden_size / 128, desc->num_tokens);
  onecat::exl3::prefill_w2_epilogue_scatter_add_kernel<<<grid, 32, 0, cs>>>(
      desc->out_acc_fp32, reinterpret_cast<const half*>(desc->y_rot_fp16),
      desc->token_indices, reinterpret_cast<const half*>(desc->w2_svh_fp16),
      desc->num_tokens, desc->hidden_size);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_moe_exl3_decode_grouped_forward(
    const OnecatMoeExl3DecodeGroupedDesc* desc, OnecatStream stream) {
  if (!desc || !desc->out_fp32 || !desc->x_fp16 || !desc->w13_trellis ||
      !desc->w13_suh_fp16 || !desc->w13_svh_fp16 || !desc->w2_trellis ||
      !desc->w2_suh_fp16 || !desc->w2_svh_fp16 || !desc->route_slots ||
      !desc->route_tokens || !desc->route_weights || !desc->tile_slot ||
      !desc->tile_m || !desc->tile_routes || !desc->ws_x_rot_fp16 ||
      !desc->ws_partial_fp32 || !desc->ws_inter_rot_fp16 ||
      desc->num_routes < 0 || desc->num_tiles < 0 ||
      (desc->num_suh_projs != 1 && desc->num_suh_projs != 2) ||
      desc->hidden_size <= 0 || (desc->hidden_size % 128) != 0 ||
      desc->inter_size <= 0 || (desc->inter_size % 128) != 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_decode_grouped_forward: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_routes == 0 || desc->num_tiles == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);

  {
    dim3 grid_pre(desc->hidden_size / 128, desc->num_suh_projs, desc->num_routes);
    onecat::exl3::had128_pre_w13_grouped_kernel<<<grid_pre, 32, 0, cs>>>(
        reinterpret_cast<half*>(desc->ws_x_rot_fp16),
        reinterpret_cast<const half*>(desc->x_fp16),
        reinterpret_cast<const half*>(desc->w13_suh_fp16),
        reinterpret_cast<const half*>(desc->ovf_w13_suh_fp16),
        desc->route_slots, desc->route_tokens, desc->num_routes,
        desc->num_suh_projs, desc->hidden_size);
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }

  switch (desc->k2) {
    case 2: return onecat::exl3::launch_grouped_w13_w2<2>(desc, cs);
    case 3: return onecat::exl3::launch_grouped_w13_w2<3>(desc, cs);
    case 4: return onecat::exl3::launch_grouped_w13_w2<4>(desc, cs);
    case 5: return onecat::exl3::launch_grouped_w13_w2<5>(desc, cs);
    case 6: return onecat::exl3::launch_grouped_w13_w2<6>(desc, cs);
    case 7: return onecat::exl3::launch_grouped_w13_w2<7>(desc, cs);
    case 8: return onecat::exl3::launch_grouped_w13_w2<8>(desc, cs);
    case 10: return onecat::exl3::launch_grouped_w13_w2<10>(desc, cs);
    case 12: return onecat::exl3::launch_grouped_w13_w2<12>(desc, cs);
    default:
      onecat::detail::set_last_error(
          "onecat_moe_exl3_decode_grouped_forward: unsupported k2=%d", desc->k2);
      return ONECAT_ERR_UNSUPPORTED;
  }
}

OnecatStatus onecat_moe_exl3_stage_slab_h2d(
    const OnecatMoeExl3SlabTransferDesc* desc, OnecatStream stream) {
  if (!desc || !desc->host_slab || !desc->gpu_bounce || !desc->w13_trellis ||
      !desc->w2_trellis || !desc->w13_suh || !desc->w13_svh || !desc->w2_suh ||
      !desc->w2_svh || desc->slot < 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_stage_slab_h2d: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t off0 = 0;
  const size_t off1 = onecat::exl3::align_up_256(off0 + desc->b0_w13_tr);
  const size_t off2 = onecat::exl3::align_up_256(off1 + desc->b1_w2_tr);
  const size_t off3 = onecat::exl3::align_up_256(off2 + desc->b2_w13_suh);
  const size_t off4 = onecat::exl3::align_up_256(off3 + desc->b3_w13_svh);
  const size_t off5 = onecat::exl3::align_up_256(off4 + desc->b4_w2_suh);
  const size_t total = off5 + desc->b5_w2_svh;

  const void* dma_src = desc->host_slab;
  if (desc->host_pin_bounce != nullptr) {
    std::memcpy(desc->host_pin_bounce, dma_src, total);
    dma_src = desc->host_pin_bounce;
  }

  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  auto* g_ptr = static_cast<uint8_t*>(desc->gpu_bounce);
  ONECAT_CUDA_CHECK(cudaMemcpyAsync(g_ptr, dma_src, total, cudaMemcpyHostToDevice, cs));

  const size_t slot = static_cast<size_t>(desc->slot);
  auto d2d = [&](void* dst, size_t off, size_t sz) -> OnecatStatus {
    auto* d_ptr = static_cast<uint8_t*>(dst) + slot * sz;
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(d_ptr, g_ptr + off, sz, cudaMemcpyDeviceToDevice, cs));
    return ONECAT_OK;
  };
  OnecatStatus st = d2d(desc->w13_trellis, off0, desc->b0_w13_tr);
  if (st != ONECAT_OK) return st;
  st = d2d(desc->w2_trellis, off1, desc->b1_w2_tr);
  if (st != ONECAT_OK) return st;
  st = d2d(desc->w13_suh, off2, desc->b2_w13_suh);
  if (st != ONECAT_OK) return st;
  st = d2d(desc->w13_svh, off3, desc->b3_w13_svh);
  if (st != ONECAT_OK) return st;
  st = d2d(desc->w2_suh, off4, desc->b4_w2_suh);
  if (st != ONECAT_OK) return st;
  return d2d(desc->w2_svh, off5, desc->b5_w2_svh);
}

OnecatStatus onecat_moe_exl3_pack_slab_d2h(
    const OnecatMoeExl3SlabTransferDesc* desc, OnecatStream stream) {
  if (!desc || !desc->host_slab || !desc->gpu_bounce || !desc->w13_trellis ||
      !desc->w2_trellis || !desc->w13_suh || !desc->w13_svh || !desc->w2_suh ||
      !desc->w2_svh || desc->slot < 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_pack_slab_d2h: invalid descriptor");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t off0 = 0;
  const size_t off1 = onecat::exl3::align_up_256(off0 + desc->b0_w13_tr);
  const size_t off2 = onecat::exl3::align_up_256(off1 + desc->b1_w2_tr);
  const size_t off3 = onecat::exl3::align_up_256(off2 + desc->b2_w13_suh);
  const size_t off4 = onecat::exl3::align_up_256(off3 + desc->b3_w13_svh);
  const size_t off5 = onecat::exl3::align_up_256(off4 + desc->b4_w2_suh);
  const size_t total = off5 + desc->b5_w2_svh;

  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  auto* g_ptr = static_cast<uint8_t*>(desc->gpu_bounce);
  const size_t slot = static_cast<size_t>(desc->slot);

  auto d2d = [&](const void* src, size_t off, size_t sz) -> OnecatStatus {
    const auto* s_ptr = static_cast<const uint8_t*>(src) + slot * sz;
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(g_ptr + off, s_ptr, sz, cudaMemcpyDeviceToDevice, cs));
    return ONECAT_OK;
  };
  OnecatStatus st = d2d(desc->w13_trellis, off0, desc->b0_w13_tr);
  if (st != ONECAT_OK) return st;
  st = d2d(desc->w2_trellis, off1, desc->b1_w2_tr);
  if (st != ONECAT_OK) return st;
  st = d2d(desc->w13_suh, off2, desc->b2_w13_suh);
  if (st != ONECAT_OK) return st;
  st = d2d(desc->w13_svh, off3, desc->b3_w13_svh);
  if (st != ONECAT_OK) return st;
  st = d2d(desc->w2_suh, off4, desc->b4_w2_suh);
  if (st != ONECAT_OK) return st;
  st = d2d(desc->w2_svh, off5, desc->b5_w2_svh);
  if (st != ONECAT_OK) return st;

  ONECAT_CUDA_CHECK(cudaMemcpyAsync(desc->host_slab, g_ptr, total, cudaMemcpyDeviceToHost, cs));
  return ONECAT_OK;
}

__global__ void exl3_add_fp32_inplace_kernel(
    float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] += src[idx];
  }
}

OnecatStatus onecat_moe_exl3_add_fp32_inplace(
    float* dst_fp32, const float* src_fp32, int64_t num_elems,
    OnecatStream stream) {
  if (num_elems <= 0) return ONECAT_OK;
  if (!dst_fp32 || !src_fp32) {
    onecat::detail::set_last_error("onecat_moe_exl3_add_fp32_inplace: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  constexpr int kThreads = 256;
  const int blocks = static_cast<int>((num_elems + kThreads - 1) / kThreads);
  exl3_add_fp32_inplace_kernel<<<blocks, kThreads, 0, cs>>>(dst_fp32, src_fp32, num_elems);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

__global__ void exl3_scatter_add_rows_fp32_vec4_kernel(
    float* __restrict__ out_fp32, const float* __restrict__ compact_fp32,
    const int32_t* __restrict__ row_ids, int32_t num_rows, int32_t cols4) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t c4 = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_rows || c4 >= cols4) return;
  const int32_t dst_row = row_ids[r];
  if (dst_row < 0) return;
  const int64_t dst_off = static_cast<int64_t>(dst_row) * cols4 + c4;
  const int64_t src_off = static_cast<int64_t>(r) * cols4 + c4;
  float4 d = reinterpret_cast<float4*>(out_fp32)[dst_off];
  const float4 s = reinterpret_cast<const float4*>(compact_fp32)[src_off];
  d.x += s.x;
  d.y += s.y;
  d.z += s.z;
  d.w += s.w;
  reinterpret_cast<float4*>(out_fp32)[dst_off] = d;
}

__global__ void exl3_scatter_add_rows_fp32_scalar_kernel(
    float* __restrict__ out_fp32, const float* __restrict__ compact_fp32,
    const int32_t* __restrict__ row_ids, int32_t num_rows, int32_t hidden_size) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t c = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= num_rows || c >= hidden_size) return;
  const int32_t dst_row = row_ids[r];
  if (dst_row < 0) return;
  out_fp32[static_cast<int64_t>(dst_row) * hidden_size + c] +=
      compact_fp32[static_cast<int64_t>(r) * hidden_size + c];
}

OnecatStatus onecat_moe_exl3_scatter_add_rows_fp32(
    float* out_fp32, const float* compact_fp32, const int32_t* row_ids,
    int32_t num_rows, int32_t hidden_size, OnecatStream stream) {
  if (num_rows < 0 || hidden_size <= 0) {
    onecat::detail::set_last_error("onecat_moe_exl3_scatter_add_rows_fp32: invalid dims");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_rows == 0) return ONECAT_OK;
  if (!out_fp32 || !compact_fp32 || !row_ids) {
    onecat::detail::set_last_error("onecat_moe_exl3_scatter_add_rows_fp32: null pointer");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(onecat::detail::unwrap_stream_device(stream));
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  constexpr int kThreads = 256;
  const bool aligned16 =
      ((reinterpret_cast<uintptr_t>(out_fp32) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(compact_fp32) & 15u) == 0u) &&
      ((hidden_size & 3) == 0);
  if (aligned16) {
    const int32_t cols4 = hidden_size >> 2;
    dim3 grid(static_cast<unsigned>((cols4 + kThreads - 1) / kThreads),
              static_cast<unsigned>(num_rows));
    exl3_scatter_add_rows_fp32_vec4_kernel<<<grid, kThreads, 0, cs>>>(
        out_fp32, compact_fp32, row_ids, num_rows, cols4);
  } else {
    dim3 grid(static_cast<unsigned>((hidden_size + kThreads - 1) / kThreads),
              static_cast<unsigned>(num_rows));
    exl3_scatter_add_rows_fp32_scalar_kernel<<<grid, kThreads, 0, cs>>>(
        out_fp32, compact_fp32, row_ids, num_rows, hidden_size);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // extern "C"
