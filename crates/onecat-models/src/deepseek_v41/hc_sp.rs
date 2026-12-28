// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Tier 2.2 HC-SP (4-Stream mHC Sequence Parallelism for Prefill) &
// Disjoint-Phase Prefill Scratch Aliasing Planner.
//
// Shards FP32 4-stream `d_hidden_fp32` and mHC state (`d_pre_a/b`, `d_post_fp32`,
// `d_comb_fp32`, `d_hc_mixes_ws`) 1/TP across ranks during large prefills
// (`num_tokens > hc_sp_max_rows`, `pp_size == 1`), replacing full-sequence AllReduce with
// ReduceScatter -> 1/TP mHC -> FP16 AllGather while smaller prefills (`<= hc_sp_max_rows`)
// keep fused AllReduce with zero split-collective overhead. Reclaims ~360 MiB/GPU @ 6144
// (~720 MiB/GPU @ 12288) for Hot EXL3 experts and higher prefill chunk sizes.

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatHcCollapseExpandDesc, OnecatHcTransitionDesc,
    OnecatStream,
};

use super::DeepseekV41Rank;
use super::types::{DSV41_HC_EPS, DSV41_HC_SINKHORN_ITERS, DSV41_RMS_EPS, DeepseekV41Layer};

#[inline]
const fn align256(x: usize) -> usize {
    (x + 255) & !255
}

/// Returns true when Tier 2.2 HC-SP should be enabled for this rank configuration.
#[inline]
pub(super) fn hc_sp_is_enabled(tp_size: usize, pp_size: usize, max_step_tokens: usize) -> bool {
    tp_size > 1
        && pp_size == 1
        && max_step_tokens > 64
        && std::env::var("ONECAT_DISABLE_HC_SP")
            .ok()
            .is_none_or(|v| !matches!(v.trim(), "1" | "true" | "yes"))
}

/// Returns `(sp_chunk, rank_start, valid_local)` for sharding `num_tokens` across `tp_size`.
#[inline]
pub(super) fn hc_sp_rank_span(
    num_tokens: usize,
    tp_size: usize,
    rank: usize,
) -> (usize, usize, usize) {
    let sp_chunk = num_tokens.div_ceil(tp_size.max(1));
    let rank_start = rank * sp_chunk;
    let valid_local = num_tokens.saturating_sub(rank_start).min(sp_chunk);
    (sp_chunk, rank_start, valid_local)
}

/// Precomputed byte offsets for disjoint-phase prefill scratch aliasing inside `d_attn_out`,
/// `d_q_full`, and `d_block_out_fp32`.
#[derive(Debug, Clone, Copy)]
pub(super) struct PrefillScratchAliases {
    pub(super) block_out_fp16_off: usize,
    pub(super) block_out_fp32_alloc_bytes: usize,
    pub(super) o_mid_aliased: bool,
    pub(super) o_mid_off: usize,
    pub(super) c2_kv_aliased: bool,
    pub(super) c2_kv_off: usize,
    pub(super) c2_score_aliased: bool,
    pub(super) c2_score_off: usize,
    pub(super) comp_latent_aliased: bool,
    pub(super) comp_latent_off: usize,
    pub(super) idx_k_aliased: bool,
    pub(super) idx_k_off: usize,
    pub(super) q_latent_aliased: bool,
    pub(super) q_latent_off: usize,
    pub(super) router_logits_aliased: bool,
    pub(super) router_logits_off: usize,
    pub(super) router_logits_bytes: usize,
}

impl PrefillScratchAliases {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute(
        max_step_tokens: usize,
        padded_max_step_tokens: usize,
        hidden_size: usize,
        q_lora_rank: usize,
        kv_lora_rank: usize,
        wo_a_out_dim: usize,
        idx_dim: usize,
        num_experts: usize,
        num_c2_states: usize,
        can_alias_q_latent: bool,
        d_q_full_len: usize,
        d_attn_out_len: usize,
        alias_sh: bool,
        sh_end_off: usize,
    ) -> Self {
        let block_out_fp16_off = align256(padded_max_step_tokens * hidden_size * 2);
        let block_out_fp32_alloc_bytes =
            (block_out_fp16_off * 2).max(padded_max_step_tokens * hidden_size * 4);

        // `d_o_mid` aliases the upper half of `d_q_full` (fallback `wo_a` uses only `[0..half)`).
        let o_mid_bytes = max_step_tokens * wo_a_out_dim * 2;
        let o_mid_half = (d_q_full_len / 2) & !255;
        let o_mid_aliased = o_mid_bytes > 0 && d_q_full_len >= o_mid_half + o_mid_bytes;
        let o_mid_off = if o_mid_aliased { o_mid_half } else { 0 };

        // Pre-attention buffers live strictly before `dcp_combine_invrope` writes `d_attn_out`.
        let mut attn_cursor = 0usize;
        let c2_bytes = if num_c2_states > 0 {
            max_step_tokens * 512 * 4
        } else {
            0
        };
        let mut try_pack_attn = |bytes: usize, allow: bool| -> (bool, usize) {
            if !allow || bytes == 0 {
                return (false, 0);
            }
            let off = align256(attn_cursor);
            if off + bytes <= d_attn_out_len {
                attn_cursor = off + bytes;
                (true, off)
            } else {
                (false, 0)
            }
        };
        let (c2_kv_aliased, c2_kv_off) = try_pack_attn(c2_bytes, true);
        let (c2_score_aliased, c2_score_off) = try_pack_attn(c2_bytes, true);
        let (comp_latent_aliased, comp_latent_off) =
            try_pack_attn(max_step_tokens * kv_lora_rank * 2, true);
        let (idx_k_aliased, idx_k_off) = try_pack_attn(max_step_tokens * idx_dim * 2, true);
        let (q_latent_aliased, q_latent_off) =
            try_pack_attn(max_step_tokens * q_lora_rank * 2, can_alias_q_latent);

        // Router logits live strictly during MoE, after shared expert slice in `d_q_full`.
        let router_logits_bytes = (max_step_tokens * 4).max(48 * 20) * num_experts;
        let router_off_cand = align256(sh_end_off);
        let router_logits_aliased =
            alias_sh && d_q_full_len >= router_off_cand + router_logits_bytes;
        let router_logits_off = if router_logits_aliased {
            router_off_cand
        } else {
            0
        };

        Self {
            block_out_fp16_off,
            block_out_fp32_alloc_bytes,
            o_mid_aliased,
            o_mid_off,
            c2_kv_aliased,
            c2_kv_off,
            c2_score_aliased,
            c2_score_off,
            comp_latent_aliased,
            comp_latent_off,
            idx_k_aliased,
            idx_k_off,
            q_latent_aliased,
            q_latent_off,
            router_logits_aliased,
            router_logits_off,
            router_logits_bytes,
        }
    }
}

impl DeepseekV41Rank {
    /// Initializes sharded `d_hidden_fp32[0..sp_chunk]` and `d_pre_a[0..sp_chunk]` from full
    /// embedded `d_block_in[0..num_tokens]` (zero-padding tail rows `[num_tokens..padded_n)`).
    pub(super) fn hc_sp_init_hidden(&self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        let n = num_tokens as usize;
        let (sp_chunk, rank_start, _) = hc_sp_rank_span(n, self.tp_size, self.rank);
        let padded_n = sp_chunk * self.tp_size;
        let row_bytes = (self.hidden_size as usize) * 2;
        if padded_n > n {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf_offset(&self.d_block_in, n * row_bytes),
                0,
                (padded_n - n) * row_bytes,
                stream,
            )?;
        }
        ops_mhc::hc_init_fp32(
            DevicePtr::from_buf_offset(&self.d_block_in, rank_start * row_bytes),
            DeviceMutPtr::from_buf(&self.d_hidden_fp32),
            DeviceMutPtr::from_buf(&self.d_pre_a),
            sp_chunk as i32,
            self.hidden_size,
            stream,
        )
    }

    /// Pre-Attention HC-SP: mixes + collapse on `sp_chunk` rows into `block_out_fp16`, then
    /// FP16 AllGather into `d_block_in[0..padded_n]`.
    pub(super) fn hc_sp_pre_attn_collapse_ag(
        &self,
        comm: &Comm,
        layer: &DeepseekV41Layer,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sp_chunk, _, _) = hc_sp_rank_span(num_tokens as usize, self.tp_size, self.rank);
        let sp_i32 = sp_chunk as i32;
        self.run_mhc_mixes(
            &layer.hc_attn,
            DeviceMutPtr::from_buf(&self.d_pre_b),
            sp_i32,
            stream,
        )?;
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                norm_w_fp16: layer.attn_norm.as_ptr(),
                out_fp16: self.block_out_fp16_mut().as_mut_ptr(),
                num_tokens: sp_i32,
                hidden_size: self.hidden_size,
                eps: DSV41_RMS_EPS,
                ..Default::default()
            },
            stream,
        )?;
        ops_comm::all_gather(
            comm,
            self.block_out_fp16_ptr(),
            DeviceMutPtr::from_buf(&self.d_block_in),
            sp_chunk * (self.hidden_size as usize),
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    }

    /// Post-Attention HC-SP: FP16 ReduceScatter (`block_out_fp16 -> d_block_in[0..sp_chunk]`),
    /// 1/TP mHC transition (`-> block_out_fp16[0..sp_chunk]`), then FP16 AllGather (`-> d_block_in`).
    pub(super) fn hc_sp_post_attn_rs_transition_ag(
        &self,
        comm: &Comm,
        layer: &DeepseekV41Layer,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = num_tokens as usize;
        let (sp_chunk, _, _) = hc_sp_rank_span(n, self.tp_size, self.rank);
        let padded_n = sp_chunk * self.tp_size;
        let h = self.hidden_size as usize;
        if padded_n > n {
            ops_mem::memset_async(
                self.block_out_fp16_mut_at(n * h * 2),
                0,
                (padded_n - n) * h * 2,
                stream,
            )?;
        }
        ops_comm::reduce_scatter(
            comm,
            self.block_out_fp16_ptr(),
            DeviceMutPtr::from_buf(&self.d_block_in),
            sp_chunk * h,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        let desc = OnecatHcTransitionDesc {
            prev_block_out: self.d_block_in.as_ptr(),
            hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                .as_typed_mut_ptr::<f32>(),
            prev_post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
            prev_comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
            collapse_pre_fp32: DevicePtr::from_buf(&self.d_pre_b).as_typed_ptr::<f32>(),
            collapse_norm_w_fp16: layer.ffn_norm.as_ptr(),
            collapse_out_fp16: self.block_out_fp16_mut().as_mut_ptr(),
            collapse_cbuf_fp32: DeviceMutPtr::from_buf(&self.d_moe_out_fp32)
                .as_typed_mut_ptr::<f32>(),
            collapse_inv_rms_fp32: DeviceMutPtr::from_buf(&self.d_hc_mixes_ws)
                .as_typed_mut_ptr::<f32>(),
            next_fn_weight_fp16: layer.hc_ffn.fn_weight.as_ptr(),
            next_scale_fp32: layer.hc_ffn.scale.as_typed_ptr::<f32>(),
            next_base_fp32: layer.hc_ffn.base.as_typed_ptr::<f32>(),
            out_pre_fp32: DeviceMutPtr::from_buf(&self.d_pre_a).as_typed_mut_ptr::<f32>(),
            out_post_fp32: DeviceMutPtr::from_buf(&self.d_post_fp32).as_typed_mut_ptr::<f32>(),
            out_comb_fp32: DeviceMutPtr::from_buf(&self.d_comb_fp32).as_typed_mut_ptr::<f32>(),
            ws_mixes_fp32: DeviceMutPtr::from_buf_offset(
                &self.d_hc_mixes_ws,
                self.hc_sp_max_rows * 4,
            )
            .as_typed_mut_ptr::<f32>(),
            num_tokens: sp_chunk as i32,
            hidden_size: self.hidden_size,
            prev_block_out_fp32: false,
            norm_eps: DSV41_RMS_EPS,
            hc_eps: DSV41_HC_EPS,
            sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
        };
        ops_mhc::hc_transition_fp32(&desc, stream)?;
        ops_comm::all_gather(
            comm,
            self.block_out_fp16_ptr(),
            DeviceMutPtr::from_buf(&self.d_block_in),
            sp_chunk * h,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    }

    /// Post-FFN HC-SP fused with next layer's Attn mHC + collapse:
    /// FP32 ReduceScatter (`d_block_out_fp32 -> d_moe_out_fp32[0..sp_chunk]`), 1/TP mHC transition
    /// (lower half of `d_block_out_fp32` as `collapse_cbuf_fp32`, upper half as `block_out_fp16`),
    /// then FP16 AllGather into `d_block_in`.
    pub(super) fn hc_sp_post_ffn_rs_transition_ag(
        &self,
        comm: &Comm,
        next_layer: &DeepseekV41Layer,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = num_tokens as usize;
        let (sp_chunk, _, _) = hc_sp_rank_span(n, self.tp_size, self.rank);
        let padded_n = sp_chunk * self.tp_size;
        let h = self.hidden_size as usize;
        if padded_n > n {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf_offset(&self.d_block_out_fp32, n * h * 4),
                0,
                (padded_n - n) * h * 4,
                stream,
            )?;
        }
        ops_comm::reduce_scatter(
            comm,
            DevicePtr::from_buf(&self.d_block_out_fp32),
            DeviceMutPtr::from_buf(&self.d_moe_out_fp32),
            sp_chunk * h,
            OnecatDtype::ONECAT_DTYPE_FP32,
            stream,
        )?;
        let desc = OnecatHcTransitionDesc {
            prev_block_out: self.d_moe_out_fp32.as_ptr(),
            hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                .as_typed_mut_ptr::<f32>(),
            prev_post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
            prev_comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
            collapse_pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
            collapse_norm_w_fp16: next_layer.attn_norm.as_ptr(),
            collapse_out_fp16: self.block_out_fp16_mut().as_mut_ptr(),
            collapse_cbuf_fp32: DeviceMutPtr::from_buf(&self.d_block_out_fp32)
                .as_typed_mut_ptr::<f32>(),
            collapse_inv_rms_fp32: DeviceMutPtr::from_buf(&self.d_hc_mixes_ws)
                .as_typed_mut_ptr::<f32>(),
            next_fn_weight_fp16: next_layer.hc_attn.fn_weight.as_ptr(),
            next_scale_fp32: next_layer.hc_attn.scale.as_typed_ptr::<f32>(),
            next_base_fp32: next_layer.hc_attn.base.as_typed_ptr::<f32>(),
            out_pre_fp32: DeviceMutPtr::from_buf(&self.d_pre_b).as_typed_mut_ptr::<f32>(),
            out_post_fp32: DeviceMutPtr::from_buf(&self.d_post_fp32).as_typed_mut_ptr::<f32>(),
            out_comb_fp32: DeviceMutPtr::from_buf(&self.d_comb_fp32).as_typed_mut_ptr::<f32>(),
            ws_mixes_fp32: DeviceMutPtr::from_buf_offset(
                &self.d_hc_mixes_ws,
                self.hc_sp_max_rows * 4,
            )
            .as_typed_mut_ptr::<f32>(),
            num_tokens: sp_chunk as i32,
            hidden_size: self.hidden_size,
            prev_block_out_fp32: true,
            norm_eps: DSV41_RMS_EPS,
            hc_eps: DSV41_HC_EPS,
            sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
        };
        ops_mhc::hc_transition_fp32(&desc, stream)?;
        ops_comm::all_gather(
            comm,
            self.block_out_fp16_ptr(),
            DeviceMutPtr::from_buf(&self.d_block_in),
            sp_chunk * h,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    }

    /// Post-FFN HC-SP expand-only (before Engram boundary, YOCO L20 compaction, or final layer).
    pub(super) fn hc_sp_post_ffn_rs_expand_only(
        &self,
        comm: &Comm,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = num_tokens as usize;
        let (sp_chunk, _, _) = hc_sp_rank_span(n, self.tp_size, self.rank);
        let padded_n = sp_chunk * self.tp_size;
        let h = self.hidden_size as usize;
        if padded_n > n {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf_offset(&self.d_block_out_fp32, n * h * 4),
                0,
                (padded_n - n) * h * 4,
                stream,
            )?;
        }
        ops_comm::reduce_scatter(
            comm,
            DevicePtr::from_buf(&self.d_block_out_fp32),
            DeviceMutPtr::from_buf(&self.d_moe_out_fp32),
            sp_chunk * h,
            OnecatDtype::ONECAT_DTYPE_FP32,
            stream,
        )?;
        ops_mhc::hc_expand_fp32(
            &OnecatHcCollapseExpandDesc {
                block_out: self.d_moe_out_fp32.as_ptr(),
                hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                    .as_typed_mut_ptr::<f32>(),
                post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
                comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
                num_tokens: sp_chunk as i32,
                hidden_size: self.hidden_size,
                block_out_fp32: true,
                ..Default::default()
            },
            stream,
        )
    }

    /// Captures DSpark5 target aux features from sharded `d_hidden_fp32` (layers 37..=39) by
    /// having the owner rank capture each requested token and broadcasting the 10 KiB FP16 slice.
    pub(super) fn hc_sp_capture_dspark_aux(
        &self,
        comm: &Comm,
        slot_idx: i32,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(dspark) = &self.dspark else {
            return Ok(());
        };
        if dspark.aux_capture_count <= 0 {
            return Ok(());
        }
        let (sp_chunk, _, _) = hc_sp_rank_span(num_tokens as usize, self.tp_size, self.rank);
        let h = self.hidden_size as usize;
        let hc_stride = (self.hc_count as usize) * h * 4;
        let slice_bytes = h * 2;
        for j in 0..(dspark.aux_capture_count as usize) {
            let src_tok = if dspark.aux_capture_direct {
                j
            } else {
                dspark.h_aux_src_idx[j].max(0) as usize
            };
            let owner = (src_tok / sp_chunk).min(self.tp_size - 1);
            let local_row = src_tok.saturating_sub(owner * sp_chunk);
            let dst_off = (j * 3 + (slot_idx as usize)) * slice_bytes;
            if self.rank == owner {
                ops_spec::tensor_aux_capture_fp16(
                    DevicePtr::from_buf_offset(&self.d_hidden_fp32, local_row * hc_stride),
                    DevicePtr::null(),
                    DeviceMutPtr::from_buf_offset(&dspark.d_aux_cat, dst_off),
                    1,
                    0,
                    self.hidden_size,
                    stream,
                )?;
            }
            ops_comm::broadcast(
                comm,
                DeviceMutPtr::from_buf_offset(&dspark.d_aux_cat, dst_off),
                slice_bytes,
                owner as i32,
                stream,
            )?;
        }
        Ok(())
    }

    /// Reassembles the last `tail_rows` of sharded `d_hidden_fp32` + `d_pre_a` after Layer 20
    /// into `d_workspace` via overlapping-rank broadcasts, then re-shards for `tail_rows > 64`
    /// (or copies full unsharded `tail_rows` for `<= 64`). Returns the new `use_hc_sp` state.
    pub(super) fn hc_sp_compact_yoco_tail(
        &mut self,
        comm: &Comm,
        prev_tokens: usize,
        tail_rows: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        let tail_start = prev_tokens - tail_rows;
        let hc_row_bytes = (self.hc_count as usize) * (self.hidden_size as usize) * 4;
        let ws_pre_off = align256(tail_rows * hc_row_bytes);
        if ws_pre_off + tail_rows * 16 > self.d_workspace.len() {
            bail!(
                "HC-SP YOCO tail compaction needs {} bytes > d_workspace ({})",
                ws_pre_off + tail_rows * 16,
                self.d_workspace.len()
            );
        }
        let (old_sp_chunk, _, _) = hc_sp_rank_span(prev_tokens, self.tp_size, self.rank);
        for src_rank in 0..self.tp_size {
            let r_start = src_rank * old_sp_chunk;
            let r_end = (r_start + old_sp_chunk).min(prev_tokens);
            let ov_start = r_start.max(tail_start);
            let ov_end = r_end.min(prev_tokens);
            if ov_start >= ov_end {
                continue;
            }
            let ov_rows = ov_end - ov_start;
            let dst_h_off = (ov_start - tail_start) * hc_row_bytes;
            let dst_p_off = ws_pre_off + (ov_start - tail_start) * 16;
            if self.rank == src_rank {
                let src_local = ov_start - r_start;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&self.d_workspace, dst_h_off),
                    DevicePtr::from_buf_offset(&self.d_hidden_fp32, src_local * hc_row_bytes),
                    ov_rows * hc_row_bytes,
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&self.d_workspace, dst_p_off),
                    DevicePtr::from_buf_offset(&self.d_pre_a, src_local * 16),
                    ov_rows * 16,
                    stream,
                )?;
            }
            ops_comm::broadcast(
                comm,
                DeviceMutPtr::from_buf_offset(&self.d_workspace, dst_h_off),
                ov_rows * hc_row_bytes,
                src_rank as i32,
                stream,
            )?;
            ops_comm::broadcast(
                comm,
                DeviceMutPtr::from_buf_offset(&self.d_workspace, dst_p_off),
                ov_rows * 16,
                src_rank as i32,
                stream,
            )?;
        }

        let keep_hc_sp = self.hc_sp_enabled && tail_rows > self.hc_sp_max_rows;
        if keep_hc_sp {
            let (new_sp, new_start, valid_local) =
                hc_sp_rank_span(tail_rows, self.tp_size, self.rank);
            if valid_local > 0 {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&self.d_hidden_fp32),
                    DevicePtr::from_buf_offset(&self.d_workspace, new_start * hc_row_bytes),
                    valid_local * hc_row_bytes,
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&self.d_pre_a),
                    DevicePtr::from_buf_offset(&self.d_workspace, ws_pre_off + new_start * 16),
                    valid_local * 16,
                    stream,
                )?;
            }
            if valid_local < new_sp {
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf_offset(&self.d_hidden_fp32, valid_local * hc_row_bytes),
                    0,
                    (new_sp - valid_local) * hc_row_bytes,
                    stream,
                )?;
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf_offset(&self.d_pre_a, valid_local * 16),
                    0,
                    (new_sp - valid_local) * 16,
                    stream,
                )?;
            }
        } else {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_hidden_fp32),
                DevicePtr::from_buf(&self.d_workspace),
                tail_rows * hc_row_bytes,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_pre_a),
                DevicePtr::from_buf_offset(&self.d_workspace, ws_pre_off),
                tail_rows * 16,
                stream,
            )?;
        }
        Ok(keep_hc_sp)
    }

    /// Final-stage HC-SP collapse: collapses `sp_chunk` rows into `d_block_in[0..sp_chunk]`,
    /// then AllGathers FP16 into `block_out_fp16[0..padded_n]` for `run_final_stage_lm_head`.
    pub(super) fn hc_sp_final_collapse_ag(
        &self,
        comm: &Comm,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sp_chunk, _, _) = hc_sp_rank_span(num_tokens as usize, self.tp_size, self.rank);
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                norm_w_fp16: self.final_norm.as_ptr(),
                out_fp16: self.d_block_in.as_mut_ptr(),
                num_tokens: sp_chunk as i32,
                hidden_size: self.hidden_size,
                eps: DSV41_RMS_EPS,
                ..Default::default()
            },
            stream,
        )?;
        ops_comm::all_gather(
            comm,
            DevicePtr::from_buf(&self.d_block_in),
            self.block_out_fp16_mut(),
            sp_chunk * (self.hidden_size as usize),
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_sp_rank_span_handles_exact_and_non_divisible_lengths() {
        assert_eq!(hc_sp_rank_span(6144, 4, 0), (1536, 0, 1536));
        assert_eq!(hc_sp_rank_span(6144, 4, 3), (1536, 4608, 1536));
        // Non-divisible: 586 tokens -> sp_chunk = 147, padded = 588
        assert_eq!(hc_sp_rank_span(586, 4, 0), (147, 0, 147));
        assert_eq!(hc_sp_rank_span(586, 4, 2), (147, 294, 147));
        assert_eq!(hc_sp_rank_span(586, 4, 3), (147, 441, 145));
    }

    #[test]
    fn prefill_scratch_aliases_pack_disjointly_for_deepseek_v41_6144() {
        let t = 6144usize;
        let h = 5120usize;
        let d_q_full_len = t * 8192 * 2;
        let d_attn_out_len = t * 8192 * 2;
        let sh_gu = t * 4 * 512;
        let sh_mid = t * 2 * 512;
        let sh_end = align256(sh_gu) + sh_mid;
        let a = PrefillScratchAliases::compute(
            t,
            t,
            h,
            1280,
            512,
            2048,
            128,
            384,
            3,
            true,
            d_q_full_len,
            d_attn_out_len,
            true,
            sh_end,
        );
        assert!(a.o_mid_aliased);
        assert!(a.c2_kv_aliased && a.c2_score_aliased && a.comp_latent_aliased);
        assert!(a.idx_k_aliased && a.q_latent_aliased && a.router_logits_aliased);
        assert!(a.o_mid_off >= d_q_full_len / 2);
        assert!(a.router_logits_off >= sh_end);
        assert!(a.router_logits_off + a.router_logits_bytes <= d_q_full_len);
        assert!(a.q_latent_off + t * 1280 * 2 <= d_attn_out_len);
        assert_eq!(a.block_out_fp16_off % 256, 0);
        assert!(a.block_out_fp32_alloc_bytes >= 2 * a.block_out_fp16_off);
    }
}
