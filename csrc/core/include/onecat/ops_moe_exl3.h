// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — L2 EXL3 (mul1 codebook, 2-sided Block-H128) Tiered Hybrid MoE,
// GPU-Doorbell, and Host AVX-512 Cold-Expert Pool C ABI.
// STRICT HYGIENE: 100% pure C. Zero CUDA / cuBLAS / NCCL / Torch / Python headers.
#pragma once

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Family 4b: EXL3 (mul1 codebook, Block-H128) GPU + Doorbell + CPU Pool Ops
// ============================================================================

typedef struct OnecatMoeExl3DoorbellImpl* OnecatMoeExl3Doorbell;
typedef struct OnecatMoeExl3CpuPoolImpl* OnecatMoeExl3CpuPool;

typedef struct OnecatMoeExl3Had128Desc {
  void* out_fp16;             // [rows, cols] FP16
  const void* in_fp16;        // [rows, cols] FP16
  const void* pre_scale_fp16; // Optional [cols] FP16 (NULL disables)
  const void* post_scale_fp16;// Optional [cols] FP16 (NULL disables)
  int32_t rows;
  int32_t cols;               // Must be divisible by 128
} OnecatMoeExl3Had128Desc;

OnecatStatus onecat_moe_exl3_had128_scale(const OnecatMoeExl3Had128Desc* desc,
                                          OnecatStream stream);

typedef struct OnecatMoeExl3ReconstructDesc {
  void* out_fp16;             // [nb_out * 16, kb * 16] FP16 row-major ([N_out, K])
  const uint16_t* trellis;    // [kb, nb_full, 8 * k2] uint16
  int32_t kb;
  int32_t nb_out;
  int32_t nb_full;
  int32_t nb_offset;
  int32_t k2;                 // 2*bpw in {2,3,4,5,6,7,8,10,12}
} OnecatMoeExl3ReconstructDesc;

OnecatStatus onecat_moe_exl3_reconstruct_fp16(
    const OnecatMoeExl3ReconstructDesc* desc, OnecatStream stream);

typedef struct OnecatMoeExl3ReconstructExpertDesc {
  void* w1_out_fp16;          // [nb_w13 * 16, kb_w13 * 16] FP16 row-major
  void* w3_out_fp16;          // [nb_w13 * 16, kb_w13 * 16] FP16 row-major
  void* w2_out_fp16;          // [kb_w13 * 16, nb_w13 * 16] FP16 row-major
  const uint16_t* w1_trellis; // [kb_w13, nb_w13, 8 * k2] uint16
  const uint16_t* w3_trellis; // [kb_w13, nb_w13, 8 * k2] uint16
  const uint16_t* w2_trellis; // [nb_w13, kb_w13, 8 * k2] uint16
  int32_t kb_w13;             // hidden_size / 16
  int32_t nb_w13;             // inter_size / 16
  int32_t k2;                 // 2*bpw in {2,3,4,5,6,7,8,10,12}
} OnecatMoeExl3ReconstructExpertDesc;

OnecatStatus onecat_moe_exl3_reconstruct_expert_fp16(
    const OnecatMoeExl3ReconstructExpertDesc* desc, OnecatStream stream);

typedef struct OnecatMoeExl3PrefillGatherDesc {
  void* x_rot_fp16;             // [num_projs, num_tokens, hidden_size] FP16
  const void* x_full_fp16;      // [total_tokens, hidden_size] FP16
  const int64_t* token_indices; // [num_tokens]
  const void* w13_suh_fp16;     // [num_projs, hidden_size] FP16
  int32_t num_tokens;
  int32_t num_projs;            // 1 or 2
  int32_t hidden_size;          // Divisible by 128
} OnecatMoeExl3PrefillGatherDesc;

OnecatStatus onecat_moe_exl3_prefill_gather_had128(
    const OnecatMoeExl3PrefillGatherDesc* desc, OnecatStream stream);

typedef struct OnecatMoeExl3PrefillEpilogueDesc {
  void* inter_rot_fp16;       // [num_tokens, inter_size] FP16
  const void* g_rot_fp16;     // [num_tokens, stride_gu] FP16
  const void* u_rot_fp16;     // [num_tokens, stride_gu] FP16
  const float* route_weights; // [num_tokens] FP32
  const void* w13_svh_fp16;   // [2, inter_size] FP16
  const void* w2_suh_fp16;    // [inter_size] FP16
  float swiglu_limit;         // <= 0 disables clamp
  int32_t num_tokens;
  int32_t inter_size;         // Divisible by 128
  int32_t stride_gu;          // Row stride in half elements (>= inter_size)
} OnecatMoeExl3PrefillEpilogueDesc;

OnecatStatus onecat_moe_exl3_prefill_w13_epilogue(
    const OnecatMoeExl3PrefillEpilogueDesc* desc, OnecatStream stream);

typedef struct OnecatMoeExl3PrefillScatterDesc {
  float* out_acc_fp32;          // [total_tokens, hidden_size] FP32
  const void* y_rot_fp16;       // [num_tokens, hidden_size] FP16
  const int64_t* token_indices; // [num_tokens]
  const void* w2_svh_fp16;      // [hidden_size] FP16
  int32_t num_tokens;
  int32_t hidden_size;          // Divisible by 128
} OnecatMoeExl3PrefillScatterDesc;

OnecatStatus onecat_moe_exl3_prefill_w2_scatter_add(
    const OnecatMoeExl3PrefillScatterDesc* desc, OnecatStream stream);

typedef struct OnecatMoeExl3DecodeGroupedDesc {
  float* out_fp32;                // [num_tokens, hidden_size] FP32 (accumulated)
  const void* x_fp16;             // [num_tokens, hidden_size] FP16
  const uint16_t* w13_trellis;    // [E_slots, 2, kb_w13, nb_w13, 8 * k2]
  const void* w13_suh_fp16;       // [E_slots, num_suh_projs, hidden_size]
  const void* w13_svh_fp16;       // [E_slots, 2, inter_size]
  const uint16_t* w2_trellis;     // [E_slots, kb_w2, nb_w2, 8 * k2]
  const void* w2_suh_fp16;        // [E_slots, inter_size]
  const void* w2_svh_fp16;        // [E_slots, hidden_size]
  const uint16_t* ovf_w13_trellis;// Optional overflow bank (NULL if unused)
  const void* ovf_w13_suh_fp16;
  const void* ovf_w13_svh_fp16;
  const uint16_t* ovf_w2_trellis;
  const void* ovf_w2_suh_fp16;
  const void* ovf_w2_svh_fp16;
  const int32_t* route_slots;     // [num_routes] (>=0 hot/LRU, <0 overflow)
  const int64_t* route_tokens;    // [num_routes]
  const float* route_weights;     // [num_routes]
  const int32_t* tile_slot;       // [num_tiles]
  const int32_t* tile_m;          // [num_tiles] (1..4)
  const int32_t* tile_routes;     // [num_tiles, 4]
  void* ws_x_rot_fp16;            // [num_routes, num_suh_projs, hidden_size] FP16
  float* ws_partial_fp32;         // [split_k, num_routes, 2, inter_size] FP32
  void* ws_inter_rot_fp16;        // [num_routes, inter_size] FP16
  int32_t num_routes;
  int32_t num_tiles;
  int32_t max_m;                  // 1..4
  int32_t num_suh_projs;          // 1 or 2
  int32_t hidden_size;            // Divisible by 128
  int32_t inter_size;             // Divisible by 128
  int32_t k2;                     // 2*bpw in {2,3,4,5,6,7,8,10,12}
  int32_t split_k;                // >= 1 (1 uses non-split-K, >1 uses split-K)
  float swiglu_limit;
} OnecatMoeExl3DecodeGroupedDesc;

OnecatStatus onecat_moe_exl3_decode_grouped_forward(
    const OnecatMoeExl3DecodeGroupedDesc* desc, OnecatStream stream);

typedef struct OnecatMoeExl3SlabTransferDesc {
  void* host_slab;        // Host contiguous packed slab (src for H2D, dst for D2H)
  void* host_pin_bounce;  // Optional pinned host staging for unpinned H2D (NULL if pinned)
  void* gpu_bounce;       // Contiguous GPU staging buffer (>= total aligned slab bytes)
  void* w13_trellis;      // [E_slots, ...] GPU bank
  void* w2_trellis;
  void* w13_suh;
  void* w13_svh;
  void* w2_suh;
  void* w2_svh;
  size_t b0_w13_tr;       // Per-slot byte sizes
  size_t b1_w2_tr;
  size_t b2_w13_suh;
  size_t b3_w13_svh;
  size_t b4_w2_suh;
  size_t b5_w2_svh;
  int32_t slot;
} OnecatMoeExl3SlabTransferDesc;

OnecatStatus onecat_moe_exl3_stage_slab_h2d(
    const OnecatMoeExl3SlabTransferDesc* desc, OnecatStream stream);

OnecatStatus onecat_moe_exl3_pack_slab_d2h(
    const OnecatMoeExl3SlabTransferDesc* desc, OnecatStream stream);

OnecatStatus onecat_moe_exl3_add_fp32_inplace(
    float* dst_fp32, const float* src_fp32, int64_t num_elems,
    OnecatStream stream);

OnecatStatus onecat_moe_exl3_scatter_add_rows_fp32(
    float* out_fp32, const float* compact_fp32, const int32_t* row_ids,
    int32_t num_rows, int32_t hidden_size, OnecatStream stream);

// ---- Zero-Sync GPU-Doorbell (CUDA-Graph Capturable Cold-Expert Overlap) ----

OnecatStatus onecat_moe_exl3_doorbell_create(
    OnecatSession sess, OnecatMoeExl3Doorbell* out_db);

void onecat_moe_exl3_doorbell_destroy(OnecatMoeExl3Doorbell db);

typedef struct OnecatMoeExl3DoorbellBeginDesc {
  const void* x_fp16;        // [n_pad, hidden_size] FP16
  const int32_t* topk_ids;   // [n_pad, top_k]
  const float* topk_weights; // [n_pad, top_k]
  const int32_t* slot_map;   // [num_experts] (>=0 hot slot, <0 -(cold_idx+1))
  const uint8_t* dead_mask;  // Optional [n_pad] (non-zero skips padded row)
  int32_t n_pad;             // 1..24
  int32_t layer_id;          // 0..39
} OnecatMoeExl3DoorbellBeginDesc;

OnecatStatus onecat_moe_exl3_doorbell_begin(
    OnecatMoeExl3Doorbell db, const OnecatMoeExl3DoorbellBeginDesc* desc,
    OnecatStream stream);

typedef struct OnecatMoeExl3DoorbellExecDesc {
  float* out_fp32;             // [n_pad, hidden_size] FP32 (zeroed internally)
  const void* x_fp16;          // [n_pad, hidden_size] FP16
  const uint16_t* w13_trellis; // [E_slots, 2, kb_w13, nb_w13, 8 * k2]
  const void* w13_suh_fp16;    // [E_slots, num_suh_projs, hidden_size]
  const void* w13_svh_fp16;    // [E_slots, 2, inter_size]
  const uint16_t* w2_trellis;  // [E_slots, kb_w2, nb_w2, 8 * k2]
  const void* w2_suh_fp16;     // [E_slots, inter_size]
  const void* w2_svh_fp16;     // [E_slots, hidden_size]
  void* ws_x_rot_fp16;         // [n_pad * 6, num_suh_projs, hidden_size] FP16
  float* ws_partial_fp32;      // [split_k, n_pad * 6, 2, inter_size] FP32
  void* ws_inter_rot_fp16;     // [n_pad * 6, inter_size] FP16
  int32_t n_pad;               // 1..24
  int32_t num_suh_projs;       // 1 or 2
  int32_t hidden_size;         // 5120
  int32_t inter_size;          // Divisible by 128
  int32_t k2;                  // 2*bpw in {2,3,4,5,6,7,8,10,12}
  int32_t split_k;             // >= 1
  float swiglu_limit;
  int32_t layer_id;
  int32_t timeout_ms;
} OnecatMoeExl3DoorbellExecDesc;

OnecatStatus onecat_moe_exl3_doorbell_hot_wait_add(
    OnecatMoeExl3Doorbell db, const OnecatMoeExl3DoorbellExecDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_moe_exl3_doorbell_poll_status(
    OnecatMoeExl3Doorbell db, uint32_t* out_fault, uint32_t* out_fault_layer,
    uint32_t* out_fault_turn, uint32_t* out_seen_round_seq);

OnecatStatus onecat_moe_exl3_doorbell_copy_seen(
    OnecatMoeExl3Doorbell db, uint32_t round_seq, int32_t layer_id,
    int32_t* out_eids, int32_t cap, int32_t* out_n_seen, int32_t* out_n_hot);

enum {
  ONECAT_EXL3_DOORBELL_SHARE_OFF = 0,
  ONECAT_EXL3_DOORBELL_SHARE_LEARN = 1,
  ONECAT_EXL3_DOORBELL_SHARE_FIXED = 2,
};

typedef struct OnecatMoeExl3DoorbellColdLayerDesc {
  int32_t layer_id;
  const uint8_t* cold_packed; // Host pinned+mapped [num_cold, slab_bytes]
  size_t slab_bytes;
  int32_t num_cold;
  int32_t inter_size;         // Divisible by 128
  size_t off0_w13_tr;
  size_t off1_w2_tr;
  size_t off2_w13_suh;
  size_t off3_w13_svh;
  size_t off4_w2_suh;
  size_t off5_w2_svh;
} OnecatMoeExl3DoorbellColdLayerDesc;

OnecatStatus onecat_moe_exl3_doorbell_register_cold_layer(
    OnecatMoeExl3Doorbell db, const OnecatMoeExl3DoorbellColdLayerDesc* desc,
    bool* out_uva_mapped);

OnecatStatus onecat_moe_exl3_doorbell_set_gpu_share(
    OnecatMoeExl3Doorbell db, int32_t mode, int32_t fixed_pct);

// ---- Per-Rank Host AVX-512 / BF16 Cold-Expert Worker Pool ----

typedef struct OnecatMoeExl3CpuPoolConfigDesc {
  int32_t num_threads;
  int32_t decode_threads; // <= 0 uses num_threads
  const int32_t* cpu_ids; // Optional [num_cpu_ids] core affinity map
  int32_t num_cpu_ids;
} OnecatMoeExl3CpuPoolConfigDesc;

enum {
  ONECAT_EXL3_CPU_ISA_AUTO = 0,
  ONECAT_EXL3_CPU_ISA_AVX512_BF16 = 1,
  ONECAT_EXL3_CPU_ISA_AVX2_FMA = 2,
  ONECAT_EXL3_CPU_ISA_SCALAR = 3,
};

OnecatStatus onecat_moe_exl3_cpu_pool_create(
    const OnecatMoeExl3CpuPoolConfigDesc* cfg,
    OnecatMoeExl3CpuPool* out_pool);

OnecatStatus onecat_moe_exl3_cpu_pool_create_with_isa(
    const OnecatMoeExl3CpuPoolConfigDesc* cfg,
    int32_t isa_mode,
    OnecatMoeExl3CpuPool* out_pool);

int32_t onecat_moe_exl3_cpu_pool_isa(OnecatMoeExl3CpuPool pool);

void onecat_moe_exl3_cpu_pool_destroy(OnecatMoeExl3CpuPool pool);

typedef struct OnecatMoeExl3CpuLayerDesc {
  int32_t layer_id;
  const uint8_t* cold_packed; // [num_cold, slab_bytes] host memory
  size_t slab_bytes;
  int32_t num_cold;
  int32_t k2;
  int32_t num_suh_projs;
  int32_t hidden_size;
  int32_t inter_size;
  size_t off0_w13_tr;
  size_t off1_w2_tr;
  size_t off2_w13_suh;
  size_t off3_w13_svh;
  size_t off4_w2_suh;
  size_t off5_w2_svh;
  float swiglu_limit;
} OnecatMoeExl3CpuLayerDesc;

OnecatStatus onecat_moe_exl3_cpu_pool_register_layer(
    OnecatMoeExl3CpuPool pool, const OnecatMoeExl3CpuLayerDesc* desc);

typedef struct OnecatMoeExl3CpuJobDesc {
  float* out_fp32;               // [num_tokens, hidden_size] FP32 host
  const void* x_fp16;            // [num_tokens, hidden_size] FP16 host
  const int32_t* route_tok_idx;  // [num_routes]
  const int32_t* route_cold_idx; // [num_routes]
  const float* route_weights;    // [num_routes]
  const uint8_t* cold_packed;    // [num_cold, slab_bytes] host memory
  size_t slab_bytes;
  int32_t num_tokens;
  int32_t num_routes;
  int32_t num_cold;
  int32_t k2;
  int32_t num_suh_projs;
  int32_t hidden_size;
  int32_t inter_size;
  size_t off0_w13_tr;
  size_t off1_w2_tr;
  size_t off2_w13_suh;
  size_t off3_w13_svh;
  size_t off4_w2_suh;
  size_t off5_w2_svh;
  float swiglu_limit;
} OnecatMoeExl3CpuJobDesc;

OnecatStatus onecat_moe_exl3_cpu_pool_submit(
    OnecatMoeExl3CpuPool pool, const OnecatMoeExl3CpuJobDesc* desc);

OnecatStatus onecat_moe_exl3_cpu_pool_wait(OnecatMoeExl3CpuPool pool,
                                           double* out_last_ms);

OnecatStatus onecat_moe_exl3_cpu_pool_attach_doorbell(
    OnecatMoeExl3CpuPool pool, OnecatMoeExl3Doorbell db, int64_t spin_us);

OnecatStatus onecat_moe_exl3_cpu_pool_set_doorbell_armed(
    OnecatMoeExl3CpuPool pool, bool armed);

bool onecat_moe_exl3_cpu_has_avx512_bf16(void);

#ifdef __cplusplus
}
#endif
