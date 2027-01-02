// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Internal shared types for EXL3 Host Cold-Expert CPU Pool
// (Runtime-dispatched AVX-512F/VNNI/VBMI2/BF16 + Portable Scalar Fallback).
// STRICT HYGIENE: Pure C++20. Zero CUDA / Torch / Python / getenv.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace onecat::exl3_cpu {

static constexpr float kExl3InvSqrt128 = 0.08838834764831845f;
static constexpr float kExl3Mul1Scale = 0.00676727294921875f;  // exact FP16 0x1eee
static constexpr float kExl3Mul1Bias = -3.453125f;             // exact 1024 * 0x1eee + 0xc931
static constexpr float kExl3Center = 510.0f;
static constexpr float kExl3CenteredBias = kExl3Mul1Bias + kExl3Center * kExl3Mul1Scale;
static constexpr int kExl3Bf16MinM = 4;

struct ExpertGroup {
  int32_t cold_idx = 0;
  int32_t m = 0;
  int32_t tok_off = 0;
  int32_t blk_start = 0;
  int32_t blk_end = 0;
  int32_t w13_task_off = 0;
  int64_t xrot_off = 0;
  int64_t gu_off = 0;
  int64_t inter_off = 0;
};

struct ColdMoeJob {
  float* out_fp32 = nullptr;
  const uint16_t* x_fp16 = nullptr;
  const uint8_t* cold_packed = nullptr;
  int64_t slab_bytes = 0;
  int64_t off0 = 0;
  int64_t off1 = 0;
  int64_t off2 = 0;
  int64_t off3 = 0;
  int64_t off4 = 0;
  int64_t off5 = 0;
  int M = 0;
  int K2 = 6;
  int num_suh_projs = 1;
  int hidden_size = 5120;
  int inter_local = 640;
  int total_w13_tasks = 0;
  float swiglu_limit = 10.0f;
  uint32_t tok_mask = 0;

  std::vector<ExpertGroup> groups;
  std::vector<int32_t> toks;
  std::vector<float> rws;
  std::vector<float> x_pack_buf;
  std::vector<float> x_sum_buf;
  std::vector<float> gu_buf;
  std::vector<float> inter_pack_buf;
  std::vector<float> inter_sum_buf;
};

struct DoorbellLayerDesc {
  const uint8_t* cold_packed = nullptr;
  int64_t slab_bytes = 0;
  int n_cold = 0;
  int K2 = 6;
  int num_suh_projs = 1;
  int hidden_size = 5120;
  int inter_local = 640;
  int64_t off0 = 0;
  int64_t off1 = 0;
  int64_t off2 = 0;
  int64_t off3 = 0;
  int64_t off4 = 0;
  int64_t off5 = 0;
  float swiglu_limit = 10.0f;
  bool valid = false;
};

struct CpuKernelOps {
  void (*prep_slice)(ColdMoeJob& job, int tid, int n_threads);
  void (*w13_slice)(ColdMoeJob& job, int tid, int n_threads);
  void (*w13_epilogue_slice)(ColdMoeJob& job, int tid, int n_threads);
  void (*w2_slice)(ColdMoeJob& job, int tid, int n_threads);
  bool has_avx512_bf16;
  int32_t isa_id;  // 1=avx512_bf16, 2=avx2_fma, 3=scalar
};

#if defined(__x86_64__) || defined(_M_X64)
const CpuKernelOps* get_avx512_bf16_ops() noexcept;
const CpuKernelOps* get_avx2_fma_ops() noexcept;
#endif

}  // namespace onecat::exl3_cpu
