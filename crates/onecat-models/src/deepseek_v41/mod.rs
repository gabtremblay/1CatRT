// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1-Flash-1017 Exact Architecture Recipe & PP4 x TP4 Runner.
//
// Exact numerical parity with DeepSeek-V4.1-Flash-1017:
//   - Delayed-pre-mix FP32 4-stream mHC Hyper-Connections (20-iter Sinkhorn, eps=1e-20/1e-6)
//   - Dual-table interleaved tail-64 RoPE (window base=10k on layers 0..1; YaRN base=160k on 2..39)
//     + inverse RoPE prior to grouped wo_a -> wo_b output projection
//   - Multi-Head Latent Attention (head_dim=512, K==V, sliding_window=128 + ratio-2/ratio-1
//     compressed KV + TP4-AllReduced causal MLA Indexer top-512 + per-head FP32 attn_sink)
//   - 384-choose-6 MXFP4 UE8M0 MoE (FP32 router logits, sqrtsoftplus + e_score_bias, scale=1.5,
//     swiglu_limit=10.0, FP32 routed sum) + async-overlapped FP8 Shared Expert + TP4 FP32 AllReduce
//   - Node-shared CPU Engram 264B-row pread + GPU FP8 wkv + TP4 AllGather + FP32 4-stream gate
//     on layers 1 (Stage 0) and 14 (Stage 1)
//   - Rank-0 IB NCCL PP4 boundary transfer + local NVLink P2P broadcast (supports both 8,12,12,8
//     KV-boundary-aligned and 10,10,10,10 packs) and per-stage CUDA Graph decode/verify capture.

mod dspark;
mod dspark_ctx;
mod dspark_load;
mod engram;
mod engram_host;
mod engram_io;
mod engram_mflashkv;
mod engram_peer;
mod exl3_bank;
mod exl3_loader;
mod exl3_moe;
mod exl3_prefill;
mod exl3_prefill_cpu;
mod exl3_strata;
mod forward;
mod hc_sp;
mod init;
mod mla;
mod mla_dcp;
mod mla_proj;
mod moe;
mod pd_kv;
mod pp_io;
mod runner;
mod spec_single;
mod types;
mod verify;
mod weights;

#[cfg(test)]
mod tests;

use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, PinnedBuf, Stream};
use onecat_plan::AccelerationProfile;
use onecat_weights::WeightArena;

use crate::blocks::{StepDeviceStaging, UnifiedLmHead};

pub use pd_kv::{PdCompCacheView, PdStageKvView};
pub use types::{
    DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K, DsparkDraftTicket, PP_ASYNC_MAX_TOKENS, PP_RING_SLOTS,
    PipelineStageConfig,
};

use engram_host::{EngramDmaRing, EngramTicket, SharedEngramHost};
use types::{DeepseekV41Layer, DsparkDrafter};

/// Each Engram layer owns its input and outstanding transfer, even when
/// a single pipeline stage spans both layers. Scratch tensors are reused.
struct EngramChannel {
    layer: usize,
    host: Arc<SharedEngramHost>,
    raw: DeviceBuffer,
    pending: Mutex<Option<EngramTicket>>,
    dma_ring: EngramDmaRing,
}

/// Maximum KV blocks packed/unpacked in a single fused `onecat_tiered_kv_pack_segments` launch.
pub(super) const DSV41_SEGMENT_PACK_MAX_BATCH: usize = 256;

/// Pre-uploaded GPU segment descriptors for 1-launch fused packing/unpacking of DeepSeek-V4.1's
/// heterogeneous multi-ratio compressed KV caches (84 segments) and 40x sliding-window ring +
/// 3x C2 partial-state prefix snapshots (43 segments).
pub(super) struct Dsv41SegmentPacker {
    pub(super) max_kv_batch: usize,
    pub(super) kv_block_bytes: usize,
    pub(super) num_kv_segments: usize,
    pub(super) d_kv_seg_ptrs: DeviceBuffer,
    pub(super) d_kv_seg_bytes: DeviceBuffer,
    pub(super) d_kv_seg_offsets: DeviceBuffer,
    pub(super) d_kv_item_ids: DeviceBuffer,
    pub(super) state_slot_bytes: usize,
    pub(super) num_state_segments: usize,
    pub(super) d_state_seg_ptrs: DeviceBuffer,
    pub(super) d_state_seg_bytes: DeviceBuffer,
    pub(super) d_state_seg_offsets: DeviceBuffer,
    pub(super) d_state_item_ids: DeviceBuffer,
    pub(super) d_state_bounce: Option<DeviceBuffer>,
}

pub struct DeepseekV41Rank {
    _arena: WeightArena,
    rank: usize,
    tp_size: usize,
    dcp_size: usize,
    dcp_rank: usize,
    pp_stage: usize,
    pp_size: usize,
    start_layer: usize,
    end_layer: usize,
    pp_recv_comm: Option<Comm>,
    pp_send_comm: Option<Comm>,
    dcp_comm: Option<Comm>,
    pp_recv_peer: i32,
    pp_send_peer: i32,
    pp_external_io: bool,
    accel: AccelerationProfile,

    // Cross-stage KV mirror, topk, & Layer-20 candidate-block handoff descriptors
    import_kv_source: Option<(usize, i32, usize, usize)>, // (src_layer, ratio, comp_slot, idx_slot)
    import_topk: bool,
    import_cand_blocks: bool,
    export_kv_source: Option<(usize, i32)>, // (src_layer, ratio)
    export_topk: bool,
    export_cand_blocks: bool,

    vocab_size: i32,
    hidden_size: i32,
    hc_count: i32,
    q_lora_rank: i32,
    local_q_heads: i32,
    head_dim: i32,
    o_lora_rank: i32,
    local_o_groups: i32,
    wo_a_in_dim: i32,
    wo_a_out_dim: i32,
    local_idx_heads: i32,
    idx_dim: i32,
    idx_topk: i32,

    num_experts: i32,
    top_k: i32,
    moe_inter_local: i32,
    shared_inter_local: i32,
    block_size: i32,
    max_rope_pos: i32,

    dummy_state_slot: i32,
    prefix_slot_start: i32,
    num_prefix_slots: usize,
    graph_max_kv_len: i32,
    idx_score_chunk_rows: usize,
    idx_score_stride: usize,
    engram_gather_chunk_rows: usize,
    usable_kv_blocks: usize,
    dummy_kv_block: i32,
    phys_dummy_kv_block: i32,

    // Stage boundary weights & shared runtime blocks
    embed_tokens: DevicePtr,
    final_norm: DevicePtr,
    lm_head: UnifiedLmHead,
    step_io: StepDeviceStaging,
    layers: Vec<DeepseekV41Layer>,

    // Shared host Engram reader (layers 1 & 14)
    engram_channels: Vec<EngramChannel>,

    // Persistent RoPE caches & KV/Index/C2 caches (FP16 Window Ring + INT8 DCP Compressed KV)
    window_rope_cache: DeviceBuffer, // [max_pos, 64] FP32 (base=10k)
    compressed_rope_cache: DeviceBuffer, // [max_pos, 64] FP32 (base=160k YaRN)
    win_ring_caches: Vec<DeviceBuffer>, // per layer: [total_slots, 144, 512] FP16
    comp_kv_i8: Vec<DeviceBuffer>,   // per KV source/mirror: [phys_blocks, comp_bs, 512] INT8
    comp_kv_scales: Vec<DeviceBuffer>, // per KV source/mirror: [phys_blocks, comp_bs, 8] FP32
    k_idx_i8: Vec<DeviceBuffer>,     // per KV source/mirror: [phys_blocks, comp_bs, 128] INT8
    k_idx_scales: Vec<DeviceBuffer>, // per KV source/mirror: [phys_blocks, comp_bs, 2] FP32
    comp_cache_ratios: Vec<i32>,
    c2_partial_states: Vec<DeviceBuffer>, // per ratio-2 compressor: [total_slots, 2, 512] FP32
    c2_verify_hists: Vec<DeviceBuffer>, // per ratio-2 compressor: [max_verify_tokens, 2, 512] FP32
    c2_slot_hists: Vec<DeviceBuffer>, // per ratio-2 compressor: [total_slots * DSPARK_VERIFY_K, 2, 512] FP32
    d_kv_copy_src: DeviceBuffer,      // [max_batch * 2] i32
    d_kv_copy_dst: DeviceBuffer,      // [max_batch * 2] i32
    h_kv_copy_src: PinnedBuf<i32>,    // [max_batch * 2] pinned i32
    h_kv_copy_dst: PinnedBuf<i32>,    // [max_batch * 2] pinned i32
    verify_save_c2: bool,
    dspark: Option<DsparkDrafter>,

    // FP32 4-stream mHC state & coefficients (sharded 1/TP when `hc_sp_enabled`)
    hc_sp_enabled: bool,
    hc_sp_max_rows: usize,
    d_hidden_fp32: DeviceBuffer, // [hc_sp_max_rows, 4, H] FP32 (in-place expanded!)
    d_pre_a: DeviceBuffer,       // [hc_sp_max_rows, 4] FP32
    d_pre_b: DeviceBuffer,       // [hc_sp_max_rows, 4] FP32
    d_post_fp32: DeviceBuffer,   // [hc_sp_max_rows, 4] FP32
    d_comb_fp32: DeviceBuffer,   // [hc_sp_max_rows, 16] FP32
    d_hc_mixes_ws: DeviceBuffer, // [hc_sp_max_rows, ...] FP32

    // Attention & MoE scratch buffers (many disjoint-phase buffers aliased in d_attn_out/d_q_full/d_block_out_fp32)
    d_block_in: DeviceBuffer,         // [padded_max_tokens, H] FP16
    d_block_out_fp32: DeviceBuffer, // [padded_max_tokens, H] FP32 (upper half aliases block_out_fp16)
    d_q_latent: DeviceBuffer,       // [max_tokens, q_lora_rank] FP16 (or aliased in d_attn_out)
    d_q_full: DeviceBuffer,         // [max_tokens, local_q_heads * 512] FP16
    d_kv_latent: DeviceBuffer,      // [max_tokens, 512] FP16
    d_comp_latent: DeviceBuffer,    // [max_tokens, 512] FP16 (or aliased in d_attn_out)
    d_c2_kv_fp32: DeviceBuffer,     // [max_tokens, 512] FP32 (or aliased in d_attn_out)
    d_c2_score_fp32: DeviceBuffer,  // [max_tokens, 512] FP32 (or aliased in d_attn_out)
    d_attn_out: DeviceBuffer,       // [max_tokens, local_q_heads * 512] FP16
    d_o_mid: DeviceBuffer,          // [max_tokens, wo_a_out_dim] FP16 (or aliased in d_q_full)
    d_idx_q: DeviceBuffer,          // [max_tokens, local_idx_heads * 128] FP16
    d_idx_k: DeviceBuffer,          // [max_tokens, 128] FP16 (or aliased in d_attn_out)
    d_idx_q_weights: DeviceBuffer,  // [max_tokens, local_idx_heads] FP32
    d_idx_q_ag: DeviceBuffer,       // [dcp_size, idx_score_chunk_rows, local_idx_heads * 128] FP16
    d_idx_w_ag: DeviceBuffer,       // [dcp_size, idx_score_chunk_rows, local_idx_heads] FP32
    d_idx_scores: DeviceBuffer,     // [idx_score_chunk_rows, idx_score_stride] FP16
    d_idx_blk_max: DeviceBuffer,    // [idx_score_chunk_rows, idx_score_stride / 8] FP16
    d_idx_owned_lb: DeviceBuffer,   // [max_batch, max_blocks_per_seq_cap] INT32
    d_idx_owned_counts: DeviceBuffer, // [max_batch] INT32
    d_idx_pairs_local: DeviceBuffer, // [idx_score_chunk_rows, 2048] UINT64
    d_idx_pairs_ag: DeviceBuffer,   // [dcp_size, idx_score_chunk_rows, 2048] UINT64
    d_idx_topk: DeviceBuffer,       // [max_tokens, 512] INT32
    d_cand_blocks: DeviceBuffer,    // [max_tokens, 2048] INT32 (Stage 2/3 Layer-20 pruning)
    d_dcp_q_ag: DeviceBuffer,       // [dcp_size, dcp_chunk_rows, local_q_heads * 512] FP16
    d_dcp_o_lse_send: DeviceBuffer, // [dcp_size * dcp_slot_bytes]
    d_dcp_o_lse_recv: DeviceBuffer, // [dcp_size * dcp_size * dcp_slot_bytes]
    d_router_logits: DeviceBuffer,  // [max_tokens, 384] FP32
    d_expert_ids: DeviceBuffer,     // [max_tokens, 6] INT32
    d_expert_weights: DeviceBuffer, // [max_tokens, 6] FP32
    d_moe_out_fp32: DeviceBuffer,   // [max_tokens, H] FP32
    d_shared_gate_up: DeviceBuffer, // [max_tokens, 2 * shared_inter_local] FP16 (or aliased in d_q_full)
    d_shared_mid: DeviceBuffer, // [max_tokens, shared_inter_local] FP16 (or aliased in d_q_full)
    d_shared_out_fp16: DeviceBuffer, // [max_tokens, H] FP16 (or aliased in d_attn_out)
    shared_mid_alias_off: usize, // byte offset of d_shared_mid inside d_q_full when aliased
    scratch_aliases: hc_sp::PrefillScratchAliases,

    // Engram scratch buffers (allocated only when larger than d_q_full / d_attn_out)
    d_engram_emb: DeviceBuffer, // [max_tokens, 6144] FP16 (or aliased in d_q_full)
    d_engram_local: DeviceBuffer, // [max_tokens, 6400] FP16 (or aliased in d_attn_out)
    d_engram_gathered: DeviceBuffer, // [tp_size, engram_gather_chunk_rows, 6400] FP16

    // PP4 contiguous send/recv, double-buffered [2] async IB ring, & export staging buffers
    d_pp_recv: DeviceBuffer,
    d_pp_send: DeviceBuffer,
    d_pp_recv_ring: [DeviceBuffer; PP_RING_SLOTS],
    d_pp_send_ring: [DeviceBuffer; PP_RING_SLOTS],
    d_export_kv: DeviceBuffer,    // [max_tokens, 512] FP16
    d_export_idx_k: DeviceBuffer, // [max_tokens, 128] FP16

    // General & shared-expert disjoint workspaces + async stream/events
    d_workspace: DeviceBuffer,
    d_shared_workspace: DeviceBuffer,
    shared_stream: Stream,
    ev_shared_start: Event,
    ev_shared_done: Event,
    _owned_bias_vl: Vec<DeviceBuffer>,
    step_image_runs: Vec<(i32, i32, bool)>,
    dsv41_vision: Option<Box<onecat_vision::deepseek_vit::DeepseekV41VisionTower>>,
    exl3_bank: Option<exl3_bank::Exl3TieredBank>,
    ngram_drafter: Option<crate::blocks::NgramLookupDrafter>,
    pending_prefill_aux: Option<(Vec<i32>, Vec<i32>)>,
    last_verify_state_slots: Vec<i32>,
    spec_capture_k: usize,
    spec_max_steps: usize,
    yoco_skip_post_kv: bool,
    segment_packer: OnceLock<Dsv41SegmentPacker>,
}

impl DeepseekV41Rank {
    #[inline]
    fn dspark_ref(&self) -> Result<&DsparkDrafter> {
        self.dspark
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DSpark5 drafter not loaded"))
    }

    #[inline]
    fn dspark_mut(&mut self) -> Result<&mut DsparkDrafter> {
        self.dspark
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DSpark5 drafter not loaded"))
    }

    /// Disjoint-phase scratch accessors: Engram (Phase 1) and Shared Expert (Phase 4)
    /// reuse `d_q_full` and `d_attn_out` (Phase 2 Attention only) whenever they fit.
    #[inline]
    pub(super) fn engram_emb_buf(&self) -> &DeviceBuffer {
        if !self.d_engram_emb.is_empty() {
            &self.d_engram_emb
        } else {
            &self.d_q_full
        }
    }

    #[inline]
    pub(super) fn engram_local_buf(&self) -> &DeviceBuffer {
        if !self.d_engram_local.is_empty() {
            &self.d_engram_local
        } else {
            &self.d_attn_out
        }
    }

    #[inline]
    pub(super) fn shared_out_buf(&self) -> &DeviceBuffer {
        if !self.d_shared_out_fp16.is_empty() {
            &self.d_shared_out_fp16
        } else {
            &self.d_attn_out
        }
    }

    #[inline]
    pub(super) fn shared_gate_up_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf(if !self.d_shared_gate_up.is_empty() {
            &self.d_shared_gate_up
        } else {
            &self.d_q_full
        })
    }

    #[inline]
    pub(super) fn shared_gate_up_mut(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf(if !self.d_shared_gate_up.is_empty() {
            &self.d_shared_gate_up
        } else {
            &self.d_q_full
        })
    }

    #[inline]
    pub(super) fn shared_mid_ptr(&self) -> DevicePtr {
        if !self.d_shared_mid.is_empty() {
            DevicePtr::from_buf(&self.d_shared_mid)
        } else {
            DevicePtr::from_buf_offset(&self.d_q_full, self.shared_mid_alias_off)
        }
    }

    #[inline]
    pub(super) fn shared_mid_mut(&self) -> DeviceMutPtr {
        if !self.d_shared_mid.is_empty() {
            DeviceMutPtr::from_buf(&self.d_shared_mid)
        } else {
            DeviceMutPtr::from_buf_offset(&self.d_q_full, self.shared_mid_alias_off)
        }
    }

    #[inline]
    pub(super) fn block_out_fp16_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(
            &self.d_block_out_fp32,
            self.scratch_aliases.block_out_fp16_off,
        )
    }

    #[inline]
    pub(super) fn block_out_fp16_mut(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(
            &self.d_block_out_fp32,
            self.scratch_aliases.block_out_fp16_off,
        )
    }

    #[inline]
    pub(super) fn block_out_fp16_ptr_at(&self, off: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(
            &self.d_block_out_fp32,
            self.scratch_aliases.block_out_fp16_off + off,
        )
    }

    #[inline]
    pub(super) fn block_out_fp16_mut_at(&self, off: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(
            &self.d_block_out_fp32,
            self.scratch_aliases.block_out_fp16_off + off,
        )
    }

    #[inline]
    pub(super) fn o_mid_ptr(&self) -> DevicePtr {
        if !self.d_o_mid.is_empty() {
            DevicePtr::from_buf(&self.d_o_mid)
        } else {
            DevicePtr::from_buf_offset(&self.d_q_full, self.scratch_aliases.o_mid_off)
        }
    }

    #[inline]
    pub(super) fn o_mid_mut(&self) -> DeviceMutPtr {
        if !self.d_o_mid.is_empty() {
            DeviceMutPtr::from_buf(&self.d_o_mid)
        } else {
            DeviceMutPtr::from_buf_offset(&self.d_q_full, self.scratch_aliases.o_mid_off)
        }
    }

    #[inline]
    pub(super) fn o_mid_mut_at(&self, off: usize) -> DeviceMutPtr {
        if !self.d_o_mid.is_empty() {
            DeviceMutPtr::from_buf_offset(&self.d_o_mid, off)
        } else {
            DeviceMutPtr::from_buf_offset(&self.d_q_full, self.scratch_aliases.o_mid_off + off)
        }
    }

    #[inline]
    pub(super) fn c2_kv_ptr(&self) -> DevicePtr {
        if !self.d_c2_kv_fp32.is_empty() {
            DevicePtr::from_buf(&self.d_c2_kv_fp32)
        } else {
            DevicePtr::from_buf_offset(&self.d_attn_out, self.scratch_aliases.c2_kv_off)
        }
    }

    #[inline]
    pub(super) fn c2_kv_mut(&self) -> DeviceMutPtr {
        if !self.d_c2_kv_fp32.is_empty() {
            DeviceMutPtr::from_buf(&self.d_c2_kv_fp32)
        } else {
            DeviceMutPtr::from_buf_offset(&self.d_attn_out, self.scratch_aliases.c2_kv_off)
        }
    }

    #[inline]
    pub(super) fn c2_score_ptr(&self) -> DevicePtr {
        if !self.d_c2_score_fp32.is_empty() {
            DevicePtr::from_buf(&self.d_c2_score_fp32)
        } else {
            DevicePtr::from_buf_offset(&self.d_attn_out, self.scratch_aliases.c2_score_off)
        }
    }

    #[inline]
    pub(super) fn c2_score_mut(&self) -> DeviceMutPtr {
        if !self.d_c2_score_fp32.is_empty() {
            DeviceMutPtr::from_buf(&self.d_c2_score_fp32)
        } else {
            DeviceMutPtr::from_buf_offset(&self.d_attn_out, self.scratch_aliases.c2_score_off)
        }
    }

    #[inline]
    pub(super) fn comp_latent_ptr(&self) -> DevicePtr {
        if !self.d_comp_latent.is_empty() {
            DevicePtr::from_buf(&self.d_comp_latent)
        } else {
            DevicePtr::from_buf_offset(&self.d_attn_out, self.scratch_aliases.comp_latent_off)
        }
    }

    #[inline]
    pub(super) fn comp_latent_mut(&self) -> DeviceMutPtr {
        if !self.d_comp_latent.is_empty() {
            DeviceMutPtr::from_buf(&self.d_comp_latent)
        } else {
            DeviceMutPtr::from_buf_offset(&self.d_attn_out, self.scratch_aliases.comp_latent_off)
        }
    }

    #[inline]
    pub(super) fn idx_k_ptr(&self) -> DevicePtr {
        if !self.d_idx_k.is_empty() {
            DevicePtr::from_buf(&self.d_idx_k)
        } else {
            DevicePtr::from_buf_offset(&self.d_attn_out, self.scratch_aliases.idx_k_off)
        }
    }

    #[inline]
    pub(super) fn idx_k_mut(&self) -> DeviceMutPtr {
        if !self.d_idx_k.is_empty() {
            DeviceMutPtr::from_buf(&self.d_idx_k)
        } else {
            DeviceMutPtr::from_buf_offset(&self.d_attn_out, self.scratch_aliases.idx_k_off)
        }
    }

    #[inline]
    pub(super) fn q_latent_ptr(&self) -> DevicePtr {
        if !self.d_q_latent.is_empty() {
            DevicePtr::from_buf(&self.d_q_latent)
        } else {
            DevicePtr::from_buf_offset(&self.d_attn_out, self.scratch_aliases.q_latent_off)
        }
    }

    #[inline]
    pub(super) fn q_latent_mut(&self) -> DeviceMutPtr {
        if !self.d_q_latent.is_empty() {
            DeviceMutPtr::from_buf(&self.d_q_latent)
        } else {
            DeviceMutPtr::from_buf_offset(&self.d_attn_out, self.scratch_aliases.q_latent_off)
        }
    }

    #[inline]
    pub(super) fn router_logits_ptr(&self) -> DevicePtr {
        if !self.d_router_logits.is_empty() {
            DevicePtr::from_buf(&self.d_router_logits)
        } else {
            DevicePtr::from_buf_offset(&self.d_q_full, self.scratch_aliases.router_logits_off)
        }
    }

    #[inline]
    pub(super) fn router_logits_ptr_at(&self, off: usize) -> DevicePtr {
        if !self.d_router_logits.is_empty() {
            DevicePtr::from_buf_offset(&self.d_router_logits, off)
        } else {
            DevicePtr::from_buf_offset(&self.d_q_full, self.scratch_aliases.router_logits_off + off)
        }
    }

    #[inline]
    pub(super) fn router_logits_mut(&self) -> DeviceMutPtr {
        if !self.d_router_logits.is_empty() {
            DeviceMutPtr::from_buf(&self.d_router_logits)
        } else {
            DeviceMutPtr::from_buf_offset(&self.d_q_full, self.scratch_aliases.router_logits_off)
        }
    }

    #[inline]
    pub(super) fn router_logits_cap_bytes(&self) -> usize {
        if !self.d_router_logits.is_empty() {
            self.d_router_logits.len()
        } else {
            self.scratch_aliases.router_logits_bytes
        }
    }
}
