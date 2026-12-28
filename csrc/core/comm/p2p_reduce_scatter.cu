// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Local P2P ReduceScatter (H-MX8-CE PCIe fast path + NVLink/P2P chunked fallback).
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#include "comm/nvlink_comm_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace onecat::comm {

namespace {

template <int WORLD_SIZE, bool IS_FP16>
__global__ __launch_bounds__(kThreadsPerBlock, 4) void p2p_rs_chunked_kernel(
    const P2PDevTable* __restrict__ tbl, const void* __restrict__ send_buf,
    void* __restrict__ recv_buf, size_t recv_count, size_t step_elems, int self,
    int world_size) {
  const int W = (WORLD_SIZE > 0) ? WORLD_SIZE : world_size;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t cur_gen = ld_global_cv_u32(tbl->local_gen);

  for (size_t off = 0u; off < recv_count; off += step_elems) {
    ++cur_gen;
    const uint32_t slot = cur_gen & 1u;
    const size_t chunk = (recv_count - off < step_elems) ? (recv_count - off) : step_elems;

    if constexpr (IS_FP16) {
      const auto* sb = static_cast<const uint16_t*>(send_buf);
      auto* rb = static_cast<__half*>(recv_buf) + off;
      auto* my_stage = static_cast<uint16_t*>(tbl->stage_in[slot][self]);
      for (int p = 0; p < W; ++p) {
        if (p == self) continue;
        const uint16_t* s_slice = sb + static_cast<size_t>(p) * recv_count + off;
        uint16_t* d_slice = my_stage + static_cast<size_t>(p) * chunk;
        for (size_t i = tid; i < chunk; i += stride) {
          d_slice[i] = s_slice[i];
        }
      }
      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, W, cur_gen);

      const uint16_t* own_slice = sb + static_cast<size_t>(self) * recv_count + off;
      for (size_t i = tid; i < chunk; i += stride) {
        float acc = __half2float(u16_to_half(own_slice[i]));
        for (int p = 0; p < W; ++p) {
          if (p == self) continue;
          const uint16_t* peer_slice =
              static_cast<const uint16_t*>(tbl->stage_in[slot][p]) +
              static_cast<size_t>(self) * chunk;
          acc += __half2float(u16_to_half(ld_global_cv_u16(peer_slice + i)));
        }
        rb[i] = __float2half_rn(acc);
      }
      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->gather_flags[slot], self, W, cur_gen);
    } else {
      const auto* sb = static_cast<const float*>(send_buf);
      auto* rb = static_cast<float*>(recv_buf) + off;
      auto* my_stage = static_cast<float*>(tbl->stage_in[slot][self]);
      for (int p = 0; p < W; ++p) {
        if (p == self) continue;
        const float* s_slice = sb + static_cast<size_t>(p) * recv_count + off;
        float* d_slice = my_stage + static_cast<size_t>(p) * chunk;
        for (size_t i = tid; i < chunk; i += stride) {
          d_slice[i] = s_slice[i];
        }
      }
      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->ready_flags[slot], self, W, cur_gen);

      const float* own_slice = sb + static_cast<size_t>(self) * recv_count + off;
      for (size_t i = tid; i < chunk; i += stride) {
        float acc = own_slice[i];
        for (int p = 0; p < W; ++p) {
          if (p == self) continue;
          const uint32_t* peer_slice =
              static_cast<const uint32_t*>(tbl->stage_in[slot][p]) +
              static_cast<size_t>(self) * chunk;
          acc += __uint_as_float(ld_global_cv_u32(peer_slice + i));
        }
        rb[i] = acc;
      }
      p2p_block_barrier<WORLD_SIZE>(tbl, tbl->gather_flags[slot], self, W, cur_gen);
    }
  }
  p2p_commit_generation(tbl, cur_gen);
}

template <bool IS_FP16>
__global__ __launch_bounds__(kThreadsPerBlock, 4) void p2p_rs_add_inplace_kernel(
    void* __restrict__ dst, const void* __restrict__ src, size_t n) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  if constexpr (IS_FP16) {
    auto* d = static_cast<__half*>(dst);
    const auto* s = static_cast<const __half*>(src);
    d[idx] = __float2half_rn(__half2float(d[idx]) + __half2float(s[idx]));
  } else {
    auto* d = static_cast<float*>(dst);
    const auto* s = static_cast<const float*>(src);
    d[idx] += s[idx];
  }
}

template <bool IS_FP16>
void launch_p2p_rs_chunked(int world_size, int blocks, cudaStream_t cs,
                           const P2PDevTable* tbl, const void* send_buf,
                           void* recv_buf, size_t recv_count, size_t step_elems,
                           int self) {
  if (world_size == 2) {
    p2p_rs_chunked_kernel<2, IS_FP16><<<blocks, kThreadsPerBlock, 0, cs>>>(
        tbl, send_buf, recv_buf, recv_count, step_elems, self, 2);
  } else if (world_size == 4) {
    p2p_rs_chunked_kernel<4, IS_FP16><<<blocks, kThreadsPerBlock, 0, cs>>>(
        tbl, send_buf, recv_buf, recv_count, step_elems, self, 4);
  } else if (world_size == 8) {
    p2p_rs_chunked_kernel<8, IS_FP16><<<blocks, kThreadsPerBlock, 0, cs>>>(
        tbl, send_buf, recv_buf, recv_count, step_elems, self, 8);
  } else {
    p2p_rs_chunked_kernel<0, IS_FP16><<<blocks, kThreadsPerBlock, 0, cs>>>(
        tbl, send_buf, recv_buf, recv_count, step_elems, self, world_size);
  }
}

}  // namespace

OnecatStatus p2p_reduce_scatter(OnecatComm comm, const void* send_buf,
                                void* recv_buf, size_t recv_count,
                                OnecatDtype dtype, OnecatStream stream) {
  if (recv_count == 0) {
    return ONECAT_OK;
  }
  if (dtype != ONECAT_DTYPE_FP16 && dtype != ONECAT_DTYPE_FP32) {
    detail::set_last_error("onecat_comm_reduce_scatter: unsupported dtype %d",
                           static_cast<int>(dtype));
    return ONECAT_ERR_UNSUPPORTED;
  }

  auto& g = *comm->p2p_group;
  const int32_t W = g.world_size;
  const int32_t self = comm->rank;
  const size_t elem_bytes = (dtype == ONECAT_DTYPE_FP16) ? 2u : 4u;
  cudaStream_t cu_stream = detail::unwrap_stream(stream);

  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);

  OnecatStatus hmx_st = ONECAT_OK;
  if (p2p_hmx8_try_reduce_scatter(comm, send_buf, recv_buf, recv_count, dtype,
                                  stream, &hmx_st)) {
    return hmx_st;
  }

  if (g.has_device_comm()) {
    int32_t stream_sms = 0;
    if (const OnecatStatus sms_st =
            query_onecat_stream_sm_count(comm->device_id, stream, &stream_sms);
        sms_st != ONECAT_OK) {
      return sms_st;
    }
    const size_t step_elems =
        std::max<size_t>(1u, (kStageSlotBytes / static_cast<size_t>(W)) / elem_bytes);
    const int blocks = choose_ar_blocks_for_sms(
        std::min(recv_count, step_elems), 4, stream_sms);
    const P2PDevTable* tbl = g.dev_tables[self];
    if (dtype == ONECAT_DTYPE_FP16) {
      launch_p2p_rs_chunked<true>(W, blocks, cu_stream, tbl, send_buf, recv_buf,
                                  recv_count, step_elems, self);
    } else {
      launch_p2p_rs_chunked<false>(W, blocks, cu_stream, tbl, send_buf, recv_buf,
                                   recv_count, step_elems, self);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
    return ONECAT_OK;
  }

  // Host-coordinated peer-copy fallback (for groups without device comm tables).
  void* scratch = g.stage_in[0][self];
  if (!scratch) {
    detail::set_last_error("p2p_reduce_scatter: no staging buffer for host fallback");
    return ONECAT_ERR_UNSUPPORTED;
  }
  uint64_t ggen = 0;
  if (!g.gather_barrier.arrive_and_wait(W, &ggen)) return ONECAT_ERR_COMM;
  const int ev_slot = static_cast<int>(ggen & 1u);
  g.gather_send_ptrs[self] = send_buf;
  ONECAT_CUDA_CHECK(cudaEventRecord(g.gather_ready_ev[ev_slot][self], cu_stream));
  if (!g.gather_barrier.arrive_and_wait(W)) return ONECAT_ERR_COMM;

  const size_t slice_bytes = recv_count * elem_bytes;
  const auto* own_src = static_cast<const uint8_t*>(send_buf) +
                        static_cast<size_t>(self) * slice_bytes;
  if (own_src != recv_buf) {
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(recv_buf, own_src, slice_bytes,
                                      cudaMemcpyDeviceToDevice, cu_stream));
  }
  const size_t max_chunk = kStageSlotBytes / elem_bytes;
  for (int32_t p = 0; p < W; ++p) {
    if (p == self) continue;
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, g.gather_ready_ev[ev_slot][p], 0));
    const auto* peer_slice = static_cast<const uint8_t*>(g.gather_send_ptrs[p]) +
                             static_cast<size_t>(self) * slice_bytes;
    for (size_t off = 0u; off < recv_count; off += max_chunk) {
      const size_t c = std::min(max_chunk, recv_count - off);
      ONECAT_CUDA_CHECK(cudaMemcpyPeerAsync(
          scratch, comm->device_id, peer_slice + off * elem_bytes, g.device_ids[p],
          c * elem_bytes, cu_stream));
      const int blocks =
          static_cast<int>((c + kThreadsPerBlock - 1u) / kThreadsPerBlock);
      auto* dst_c = static_cast<uint8_t*>(recv_buf) + off * elem_bytes;
      if (dtype == ONECAT_DTYPE_FP16) {
        p2p_rs_add_inplace_kernel<true><<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
            dst_c, scratch, c);
      } else {
        p2p_rs_add_inplace_kernel<false><<<blocks, kThreadsPerBlock, 0, cu_stream>>>(
            dst_c, scratch, c);
      }
    }
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  ONECAT_CUDA_CHECK(cudaEventRecord(g.gather_done_ev[ev_slot][self], cu_stream));
  if (!g.gather_barrier.arrive_and_wait(W)) return ONECAT_ERR_COMM;
  for (int32_t p = 0; p < W; ++p) {
    if (p != self) {
      ONECAT_CUDA_CHECK(cudaStreamWaitEvent(cu_stream, g.gather_done_ev[ev_slot][p], 0));
    }
  }
  return ONECAT_OK;
}

void preload_comm_reduce_scatter_module(int world_size) {
  cudaFuncAttributes attr{};
  auto touch = [&]<int W>() {
    (void)cudaFuncGetAttributes(&attr, p2p_rs_chunked_kernel<W, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_rs_chunked_kernel<W, false>);
  };
  if (world_size == 2) {
    touch.template operator()<2>();
  } else if (world_size == 4) {
    touch.template operator()<4>();
  } else if (world_size == 8) {
    touch.template operator()<8>();
  } else {
    touch.template operator()<0>();
  }
  (void)cudaFuncGetAttributes(&attr, p2p_rs_add_inplace_kernel<true>);
  (void)cudaFuncGetAttributes(&attr, p2p_rs_add_inplace_kernel<false>);
}

}  // namespace onecat::comm
