// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — ModelRunner implementation for DeepseekV41Rank (prepare, graph capture/replay, forward).

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::spec as ops_spec;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatHcCollapseExpandDesc, OnecatStream, Session,
};

use crate::{ForwardOutcome, GraphCaptureDims, LayerCancelPacer, StepCancelContext, StepInput};

use super::DeepseekV41Rank;
use super::types::{DSV41_CAND_SOURCE_LAYER, DSV41_CAND_TOPK_BLOCKS, DSV41_RMS_EPS};

/// Resolves the YOCO Layer-20 prefill tail length for single-sequence EXL3 prefill steps.
/// Layers 21..39 never write compressed KV (Layer 20 is the last KV source) and only
/// maintain 128-token sliding windows + final-layer logits.
/// - Intermediate bulk chunks (`logit_token_indices == Some(&[])`): keeps `min(256, cfg_tail)`
///   tokens (>= 2x sliding window) when `num_tokens >= 2 * tail` so `win_ring_caches[21..39]`
///   and DSpark aux capture remain exact for any subsequent chunk.
/// - Final prefill chunks (all `logit_token_indices` within the last `cfg_tail` tokens): keeps
///   `cfg_tail` (default 512, matching ReVolta `LAST_ROWS=512`) when `num_tokens >= 2 * cfg_tail`.
pub(super) fn resolve_yoco_l20_tail_rows(
    num_tokens: i32,
    num_seqs: i32,
    max_q_len: i32,
    logit_token_indices: Option<&[i32]>,
    cfg_tail_rows: usize,
) -> Option<usize> {
    if cfg_tail_rows == 0 || num_seqs != 1 || max_q_len <= 16 || num_tokens <= 0 {
        return None;
    }
    let n = num_tokens as usize;
    let indices = logit_token_indices?;
    if indices.is_empty() {
        let bulk_tail = cfg_tail_rows.clamp(128, 256);
        return (n >= 2 * bulk_tail).then_some(bulk_tail);
    }
    if n < 2 * cfg_tail_rows {
        return None;
    }
    let tail_start = n - cfg_tail_rows;
    indices
        .iter()
        .all(|&idx| idx >= 0 && (idx as usize) >= tail_start)
        .then_some(cfg_tail_rows)
}

fn configured_yoco_tail_rows() -> usize {
    std::env::var("ONECAT_EXL3_YOCO_TAIL_ROWS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(super::exl3_bank::EXL3_YOCO_TAIL_ROWS)
}

impl DeepseekV41Rank {
    /// Warms up Stage 3's 1-hop (TP4) or 2-hop dual-island (TP8) NVLink P2P-LL top1x handle
    /// before any CUDA Graph capture so verify graphs and persistent Markov use lock-free top1x.
    pub fn ensure_lm_head_p2p_ll_ready(&self, comm: Option<&Comm>) -> Result<bool> {
        if !self.is_last_stage() || !self.lm_head.is_sharded() || !matches!(self.tp_size, 4 | 8) {
            return Ok(false);
        }
        Ok(self.lm_head.ensure_p2p_ll_ready(comm, false)?.is_some())
    }

    /// Returns the in-graph verify token buffer when final-stage Verify CUDA Graphs already fused
    /// `local_argmax_fp16 + p2p_ll_top1x` directly into `d_verify_tokens`.
    #[inline]
    pub fn verify_tokens_buf(&self) -> Option<&onecat_ops::DeviceBuffer> {
        if self.is_last_stage()
            && self.lm_head.is_sharded()
            && matches!(self.tp_size, 4 | 8)
            && self.lm_head.p2p_ll_handle().is_some()
        {
            Some(&self.lm_head.d_verify_tokens)
        } else {
            None
        }
    }

    /// Same as `prepare_graph_replay` but launches CPU/IB-peer Engram row gathering asynchronously
    /// so PP stages overlap Engram fetch with `step_io` H2D and upstream IB recv; caller MUST
    /// invoke `finish_engram_upload(stream)` right before `graph_cache.launch`.
    pub fn prepare_graph_replay_async_engram(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_image_runs.clear();
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, bucket_size, true, stream)?;
        self.prepare_exl3_for_step(bucket_size, stream)?;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            |s| s,
            stream,
        )
    }

    /// Final PP stage: delayed mHC collapse + RMSNorm -> optional row gather -> `lm_head` -> local argmax.
    fn run_final_stage_lm_head(
        &self,
        sess: &Session,
        num_tokens: i32,
        logit_token_indices: Option<&[i32]>,
        final_collapsed: bool,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        if let Some(indices) = logit_token_indices
            && indices.is_empty()
        {
            return Ok(ptr::null());
        }
        if !final_collapsed {
            ops_mhc::hc_collapse_norm_fp16(
                &OnecatHcCollapseExpandDesc {
                    hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                    pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                    norm_w_fp16: self.final_norm.as_ptr(),
                    out_fp16: self.block_out_fp16_mut().as_mut_ptr(),
                    num_tokens,
                    hidden_size: self.hidden_size,
                    eps: DSV41_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )?;
        }

        if self.lm_head.is_sharded() || self.rank == 0 {
            let (lm_input, logit_rows) = self.lm_head.select_lm_input_at(
                &self.d_block_out_fp32,
                self.scratch_aliases.block_out_fp16_off,
                num_tokens,
                num_tokens,
                logit_token_indices,
                false,
                stream,
            )?;
            let used_qpn4 = self.verify_save_c2
                && self
                    .lm_head
                    .project_qpn4_certify_local_argmax(lm_input, logit_rows, stream)?;
            if !used_qpn4 {
                self.lm_head.project_and_local_argmax(
                    sess,
                    lm_input,
                    logit_rows,
                    DeviceMutPtr::from_buf(&self.d_workspace),
                    self.d_workspace.len(),
                    0,
                    4096,
                    stream,
                )?;
            }
            if self.verify_save_c2 {
                let _ = self
                    .lm_head
                    .try_fuse_p2p_ll_verify_top1x(logit_rows, stream)?;
            }
            Ok(self.lm_head.logits_ptr())
        } else {
            Ok(ptr::null())
        }
    }

    /// Materializes exact FP16 full logits into `lm_head.d_logits` from the preserved post-norm
    /// `d_block_out_fp16` hidden states when a Verify step skipped FP16 logits via QPN4-certify
    /// but the request requires non-greedy sampling, penalties, bitmasks, or logprobs.
    pub fn materialize_verify_logits_fp16(
        &self,
        sess: &Session,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_last_stage()
            && (self.lm_head.is_sharded() || self.rank == 0)
            && self.lm_head.has_qpn4_certify()
            && (1..=512).contains(&num_tokens)
        {
            self.lm_head.project_logits_only(
                sess,
                self.block_out_fp16_ptr(),
                num_tokens,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                0,
                4096,
                stream,
            )?;
        }
        Ok(())
    }

    /// Returns the number of active Engram channels on this stage (`0`, `1`, or `2`).
    #[inline]
    pub fn engram_channel_count(&self) -> usize {
        self.engram_channels.len()
    }

    /// Returns the local layer index `li > 0` where CUDA Graph capture splits around an Engram
    /// layer so remote IB Engram RTT overlaps 100% behind prior layers' GPU compute:
    /// - 2-channel stage (PP2 Stage 0: L1 local + L14 remote): splits before channel 1 (`Some(14)`).
    /// - 1-channel stage (PP4 Stage 0 L1 or Stage 1 L14): splits before channel 0 (`Some(1)`/`Some(3)`).
    #[inline]
    pub fn engram_split_layer_idx(&self) -> Option<usize> {
        if self.engram_channels.len() >= 2 {
            self.layers.iter().enumerate().skip(1).find_map(|(li, l)| {
                l.engram
                    .as_ref()
                    .is_some_and(|e| e.channel == 1)
                    .then_some(li)
            })
        } else {
            self.layers
                .iter()
                .position(|l| l.engram.is_some())
                .filter(|&li| li > 0)
        }
    }

    /// Compacts single-sequence prefill activations and metadata to the trailing `tail_rows`
    /// tokens right after Layer 20 (the last compressed-KV source) so Layers 21..39 run only
    /// on the YOCO tail (`tail_start >= tail_rows` guarantees non-overlapping D2D copies).
    fn compact_yoco_tail_after_l20(
        &mut self,
        num_tokens: usize,
        tail_rows: usize,
        shift_hidden: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let tail_start = num_tokens - tail_rows;
        debug_assert!(tail_start >= tail_rows);
        let shift_buf = |buf: &onecat_ops::DeviceBuffer, row_bytes: usize| -> Result<()> {
            let copy_bytes = tail_rows * row_bytes;
            let src_off = tail_start * row_bytes;
            if copy_bytes > 0 && src_off + copy_bytes <= buf.len() {
                onecat_ops::mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(buf),
                    DevicePtr::from_buf_offset(buf, src_off),
                    copy_bytes,
                    stream,
                )?;
            }
            Ok(())
        };
        if shift_hidden {
            shift_buf(
                &self.d_hidden_fp32,
                (self.hc_count as usize) * (self.hidden_size as usize) * 4,
            )?;
            shift_buf(&self.d_pre_a, 4 * 4)?;
        }
        shift_buf(&self.d_idx_topk, (self.idx_topk as usize) * 4)?;
        shift_buf(&self.d_cand_blocks, (DSV41_CAND_TOPK_BLOCKS as usize) * 4)?;
        shift_buf(&self.step_io.d_positions, 4)?;
        shift_buf(&self.step_io.d_token_to_seq, 4)?;
        let q_loc = [0i32, tail_rows as i32];
        self.step_io
            .d_query_start_loc
            .copy_from_host_slice(&q_loc, stream)?;
        if let Some(dspark) = &mut self.dspark
            && dspark.aux_capture_count > 0
            && !dspark.aux_capture_direct
        {
            let cnt = dspark.aux_capture_count as usize;
            let shift = tail_start as i32;
            for v in &mut dspark.h_aux_src_idx[..cnt] {
                *v = (*v - shift).max(0);
            }
            dspark
                .d_aux_src_idx
                .copy_from_host_slice(&dspark.h_aux_src_idx[..cnt], stream)?;
        }
        Ok(())
    }

    /// Executes a contiguous local layer range `[start_li..end_li)` with optional stage ingress
    /// and egress, enabling zero-stall Engram split-graph capture on multi-Engram PP stages.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prepared_layer_range(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        start_li: usize,
        end_li: usize,
        do_ingress: bool,
        do_egress: bool,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let GraphCaptureDims {
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
        } = dims;
        // Cooperative abort is enabled ONLY for single-stage runs (never breaks PP stage lockstep).
        let single_stage = self.is_first_stage() && self.is_last_stage();
        let mut pacer = LayerCancelPacer::new(single_stage.then_some(cancel).flatten(), num_tokens);
        let softmax_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let mut cur_num_tokens = num_tokens;
        let mut cur_max_q_len = max_q_len;
        let mut cur_hidden_elems = (num_tokens as usize) * (self.hidden_size as usize);
        let hidden_fp32_bytes =
            (num_tokens as usize) * (self.hc_count as usize) * (self.hidden_size as usize) * 4;
        let pre_bytes = (num_tokens as usize) * 4 * 4;
        let num_layers = self.layers.len();
        let end_clamped = end_li.min(num_layers);
        let yoco_skip_post_kv = std::mem::take(&mut self.yoco_skip_post_kv)
            && single_stage
            && self.exl3_bank.is_some()
            && !self.verify_save_c2
            && start_li == 0
            && end_clamped == num_layers
            && num_seqs == 1
            && max_q_len > 16
            && logit_token_indices == Some(&[])
            && configured_yoco_tail_rows() > 0;
        let yoco_l20_tail = if !yoco_skip_post_kv
            && single_stage
            && self.exl3_bank.is_some()
            && !self.verify_save_c2
            && start_li == 0
            && end_clamped == num_layers
        {
            resolve_yoco_l20_tail_rows(
                num_tokens,
                num_seqs,
                max_q_len,
                logit_token_indices,
                configured_yoco_tail_rows(),
            )
        } else {
            None
        };
        let mut shifted_logit_indices: Option<Vec<i32>> = None;
        let mut yoco_skipped_post_kv = false;
        let mut use_hc_sp = self.hc_sp_enabled
            && single_stage
            && !self.verify_save_c2
            && do_ingress
            && do_egress
            && start_li == 0
            && end_clamped == num_layers
            && num_tokens > (self.hc_sp_max_rows as i32)
            && comm.is_some();

        // 1. Stage ingress: Stage 0 embeds into FP32 4-stream mHC + pre=[1,0,0,0];
        //    Stages > 0 unpack upstream PP transfer + ingest mirrored KV/index rows.
        if do_ingress {
            if self.is_first_stage() {
                ops_tensor::embedding_lookup_fp16(
                    DevicePtr::from_buf(&self.step_io.d_token_ids),
                    self.embed_tokens,
                    DeviceMutPtr::from_buf(&self.d_block_in),
                    num_tokens,
                    self.hidden_size,
                    self.vocab_size,
                    stream,
                )?;
                if let Some(dv) = self.dsv41_vision.as_mut() {
                    let staged = self.step_io.take_staged_vision_inputs();
                    if !staged.is_empty() {
                        let work: Vec<onecat_vision::deepseek_vit::DeepseekV41VisionWork<'_>> =
                            staged
                                .iter()
                                .map(|vi| onecat_vision::deepseek_vit::DeepseekV41VisionWork {
                                    image: &vi.image,
                                    content_hash: vi.content_hash,
                                    step_token_positions: &vi.step_token_positions,
                                })
                                .collect();
                        dv.encode_and_scatter(
                            sess,
                            &work,
                            DeviceMutPtr::from_buf(&self.d_block_in),
                            num_tokens,
                            stream,
                        )?;
                    }
                } else {
                    self.step_io.encode_and_scatter_vision(
                        sess,
                        DeviceMutPtr::from_buf(&self.d_block_in),
                        num_tokens,
                        stream,
                    )?;
                }
                if use_hc_sp {
                    self.hc_sp_init_hidden(num_tokens, stream)?;
                } else {
                    ops_mhc::hc_init_fp32(
                        DevicePtr::from_buf(&self.d_block_in),
                        DeviceMutPtr::from_buf(&self.d_hidden_fp32),
                        DeviceMutPtr::from_buf(&self.d_pre_a),
                        num_tokens,
                        self.hidden_size,
                        stream,
                    )?;
                }
            } else {
                self.unpack_pp_ingress(
                    comm,
                    num_tokens,
                    max_blocks_per_seq,
                    hidden_fp32_bytes,
                    pre_bytes,
                    stream,
                )?;
            }
        }

        // `d_pre_a` holds the delayed pre-mix entering each layer (initially [1,0,0,0] or received).
        let mut attn_mhc_precomputed = false;
        let mut final_collapsed = false;
        let mut precompact_valid_ratio = -1i32;
        let mut mode_a_compacted = false;
        for li in start_li..end_clamped {
            let layer = &self.layers[li];
            let layer_global_id = layer.global_id;
            if pacer.before_layer(li)? {
                for ch in &self.engram_channels {
                    if let Ok(mut guard) = ch.pending.lock() {
                        let _ = guard.take();
                    }
                }
                return Ok(ForwardOutcome::Aborted);
            }
            // ---- Optional Engram Residual Gate (layers 1 & 14, BEFORE mHC) ----
            if let Some(engram) = &layer.engram {
                debug_assert!(!attn_mhc_precomputed);
                let engram_sp = use_hc_sp.then(|| {
                    super::hc_sp::hc_sp_rank_span(cur_num_tokens as usize, self.tp_size, self.rank)
                        .0
                });
                self.run_engram(sess, comm, engram, cur_num_tokens, engram_sp, stream)?;
            }

            // ---- Optional DSpark5 Target Aux Feature Capture (BEFORE layers 37, 38, 39) ----
            if (37..=39).contains(&layer_global_id)
                && let Some(dspark) = &self.dspark
                && dspark.aux_capture_count > 0
            {
                if use_hc_sp && let Some(c) = comm {
                    self.hc_sp_capture_dspark_aux(
                        c,
                        (layer_global_id - 37) as i32,
                        cur_num_tokens,
                        stream,
                    )?;
                } else {
                    let src_idx = if dspark.aux_capture_direct {
                        DevicePtr::null()
                    } else {
                        DevicePtr::from_buf(&dspark.d_aux_src_idx)
                    };
                    ops_spec::tensor_aux_capture_fp16(
                        DevicePtr::from_buf(&self.d_hidden_fp32),
                        src_idx,
                        DeviceMutPtr::from_buf(&dspark.d_aux_cat),
                        dspark.aux_capture_count,
                        (layer_global_id - 37) as i32,
                        self.hidden_size,
                        stream,
                    )?;
                }
            }

            // ---- Pre-Attention Delayed mHC: mixes -> (d_pre_b, d_post, d_comb), collapse(d_pre_a) ----
            if !attn_mhc_precomputed {
                if use_hc_sp && let Some(c) = comm {
                    self.hc_sp_pre_attn_collapse_ag(c, layer, cur_num_tokens, stream)?;
                } else {
                    self.run_mhc_mixes(
                        &layer.hc_attn,
                        DeviceMutPtr::from_buf(&self.d_pre_b),
                        cur_num_tokens,
                        stream,
                    )?;
                    ops_mhc::hc_collapse_norm_fp16(
                        &OnecatHcCollapseExpandDesc {
                            hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32)
                                .as_typed_ptr::<f32>(),
                            pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                            norm_w_fp16: layer.attn_norm.as_ptr(),
                            out_fp16: self.d_block_in.as_mut_ptr(),
                            num_tokens: cur_num_tokens,
                            hidden_size: self.hidden_size,
                            eps: DSV41_RMS_EPS,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
            }

            // ---- MLA Attention (Q/KV + Compressor + Indexer + Window Ring/DCP INT8 Attn + wo_a/wo_b) ----
            let fuse_ll_ar_mhc = !use_hc_sp && self.can_fuse_ll_ar_mhc(comm, cur_num_tokens);
            let fused_ar_comm = fuse_ll_ar_mhc.then_some(comm).flatten();
            self.run_layer_attention(
                sess,
                comm,
                layer,
                num_seqs,
                cur_num_tokens,
                cur_max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                softmax_scale,
                cur_hidden_elems,
                fuse_ll_ar_mhc || use_hc_sp,
                &mut precompact_valid_ratio,
                &mut mode_a_compacted,
                stream,
            )?;

            // Pure-bulk YOCO early exit: Layer 20 is the last compressed-KV & candidate-block
            // source; when >= 512 prompt tokens remain and no checkpoint save is planned, skip
            // Layer 20 MoE and all 19 YOCO decoder layers (21..39) completely (`forward_kv_only`).
            if yoco_skip_post_kv && layer_global_id == DSV41_CAND_SOURCE_LAYER {
                self.pending_prefill_aux = None;
                self.dspark_clear_aux_capture();
                yoco_skipped_post_kv = true;
                break;
            }

            // ---- Fused Post-Attention 1-RTT LL AR / HC-SP RS + FP32 mHC Transition ----
            if use_hc_sp && let Some(c) = comm {
                self.hc_sp_post_attn_rs_transition_ag(c, layer, cur_num_tokens, stream)?;
            } else {
                self.run_mhc_transition(
                    fused_ar_comm,
                    self.block_out_fp16_ptr(),
                    DevicePtr::from_buf(&self.d_pre_b),
                    layer.ffn_norm,
                    &layer.hc_ffn,
                    DeviceMutPtr::from_buf(&self.d_pre_a),
                    cur_num_tokens,
                    false,
                    super::moe::MoeDeferMode::None,
                    stream,
                )?;
            }

            // ---- 384-choose-6 Volta QPN MXFP4 MoE + Async-Overlapped FP8 Shared Expert ----
            let compact_after_this =
                yoco_l20_tail.is_some() && layer_global_id == DSV41_CAND_SOURCE_LAYER;
            let can_fuse_next_attn =
                !compact_after_this && li + 1 < end_clamped && self.layers[li + 1].engram.is_none();
            let can_fuse_final = !can_fuse_next_attn
                && li + 1 == end_clamped
                && do_egress
                && self.is_last_stage()
                && fuse_ll_ar_mhc
                && cur_num_tokens <= 24;
            let fuse_moe_ar = fuse_ll_ar_mhc;
            let allow_defer_w2_sg4 = fuse_ll_ar_mhc && cur_num_tokens <= 24;
            let eff_logit_indices = shifted_logit_indices.as_deref().or(logit_token_indices);
            let w2_defer = self.run_layer_moe(
                sess,
                comm,
                li,
                cur_num_tokens,
                cur_hidden_elems,
                li + 1 == end_clamped && self.is_last_stage(),
                eff_logit_indices,
                fuse_moe_ar || use_hc_sp,
                allow_defer_w2_sg4,
                stream,
            )?;

            // ---- Post-FFN 1-RTT LL AR / HC-SP RS + FP32 mHC Transition ----
            if use_hc_sp && let Some(c) = comm {
                if can_fuse_next_attn {
                    self.hc_sp_post_ffn_rs_transition_ag(
                        c,
                        &self.layers[li + 1],
                        cur_num_tokens,
                        stream,
                    )?;
                    attn_mhc_precomputed = true;
                } else {
                    self.hc_sp_post_ffn_rs_expand_only(c, cur_num_tokens, stream)?;
                    attn_mhc_precomputed = false;
                }
            } else if can_fuse_next_attn {
                let next_layer = &self.layers[li + 1];
                self.run_mhc_transition(
                    fuse_moe_ar.then_some(comm).flatten(),
                    DevicePtr::from_buf(&self.d_block_out_fp32),
                    DevicePtr::from_buf(&self.d_pre_a),
                    next_layer.attn_norm,
                    &next_layer.hc_attn,
                    DeviceMutPtr::from_buf(&self.d_pre_b),
                    cur_num_tokens,
                    true,
                    w2_defer,
                    stream,
                )?;
                attn_mhc_precomputed = true;
            } else if can_fuse_final && let Some(c) = fused_ar_comm {
                self.run_mhc_final_collapse(
                    c,
                    DevicePtr::from_buf(&self.d_block_out_fp32),
                    DevicePtr::from_buf(&self.d_pre_a),
                    self.final_norm,
                    cur_num_tokens,
                    w2_defer,
                    stream,
                )?;
                attn_mhc_precomputed = false;
                final_collapsed = true;
            } else if let Some(c) = fused_ar_comm {
                self.run_mhc_ll_ar_expand_only(
                    c,
                    DevicePtr::from_buf(&self.d_block_out_fp32),
                    cur_num_tokens,
                    true,
                    w2_defer,
                    stream,
                )?;
                attn_mhc_precomputed = false;
            } else {
                ops_mhc::hc_expand_fp32(
                    &OnecatHcCollapseExpandDesc {
                        block_out: self.d_block_out_fp32.as_ptr(),
                        hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                            .as_typed_mut_ptr::<f32>(),
                        post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
                        comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
                        num_tokens: cur_num_tokens,
                        hidden_size: self.hidden_size,
                        block_out_fp32: true,
                        ..Default::default()
                    },
                    stream,
                )?;
                attn_mhc_precomputed = false;
            }

            if compact_after_this && let Some(tail_rows) = yoco_l20_tail {
                let prev_tokens = cur_num_tokens as usize;
                let tail_start = (prev_tokens - tail_rows) as i32;
                if use_hc_sp && let Some(c) = comm {
                    use_hc_sp = self.hc_sp_compact_yoco_tail(c, prev_tokens, tail_rows, stream)?;
                    self.compact_yoco_tail_after_l20(prev_tokens, tail_rows, false, stream)?;
                } else {
                    self.compact_yoco_tail_after_l20(prev_tokens, tail_rows, true, stream)?;
                }
                if let Some(indices) = logit_token_indices {
                    shifted_logit_indices =
                        Some(indices.iter().map(|&idx| idx - tail_start).collect());
                }
                cur_num_tokens = tail_rows as i32;
                cur_max_q_len = tail_rows as i32;
                cur_hidden_elems = tail_rows * (self.hidden_size as usize);
                precompact_valid_ratio = -1;
            }
            pacer.after_layer(li, stream)?;
        }
        if !do_egress || yoco_skipped_post_kv {
            return Ok(ForwardOutcome::Completed(ptr::null()));
        }
        if pacer.check_before_head(num_layers) {
            for ch in &self.engram_channels {
                if let Ok(mut guard) = ch.pending.lock() {
                    let _ = guard.take();
                }
            }
            return Ok(ForwardOutcome::Aborted);
        }

        // 2. Stage egress: non-last PP stage packs boundary payload into `d_pp_send` (rank 0 sends).
        if !self.is_last_stage() {
            self.pack_pp_egress(cur_num_tokens, hidden_fp32_bytes, pre_bytes, stream)?;
            return Ok(ForwardOutcome::Completed(ptr::null()));
        }

        // 3. Last PP stage: exact delayed collapse_hc(hidden, pre, norm.weight) -> lm_head.
        let eff_logit_indices = shifted_logit_indices.as_deref().or(logit_token_indices);
        if use_hc_sp
            && !final_collapsed
            && eff_logit_indices != Some(&[])
            && let Some(c) = comm
        {
            self.hc_sp_final_collapse_ag(c, cur_num_tokens, stream)?;
            final_collapsed = true;
        }
        let lm_ptr = self.run_final_stage_lm_head(
            sess,
            cur_num_tokens,
            eff_logit_indices,
            final_collapsed,
            stream,
        )?;
        Ok(ForwardOutcome::Completed(lm_ptr))
    }

    #[inline]
    pub fn lm_head_max_full_logit_rows(&self) -> usize {
        self.lm_head.max_full_logit_rows()
    }

    pub fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head
            .gather_full_logits_range(comm, row_start, num_rows, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_yoco_l20_tail_rows;

    #[test]
    fn yoco_l20_tail_selects_bulk_final_and_rejects_unsafe_cases() {
        assert_eq!(
            resolve_yoco_l20_tail_rows(4096, 1, 4096, Some(&[]), 512),
            Some(256)
        );
        assert_eq!(
            resolve_yoco_l20_tail_rows(1346, 1, 1346, Some(&[1345]), 512),
            Some(512)
        );
        assert_eq!(
            resolve_yoco_l20_tail_rows(1024, 1, 1024, Some(&[512, 1023]), 512),
            Some(512)
        );
        // Logit index before tail_start or multi-seq or small chunk -> no compaction
        assert_eq!(
            resolve_yoco_l20_tail_rows(1024, 1, 1024, Some(&[511, 1023]), 512),
            None
        );
        assert_eq!(
            resolve_yoco_l20_tail_rows(2048, 2, 1024, Some(&[2047]), 512),
            None
        );
        assert_eq!(
            resolve_yoco_l20_tail_rows(1023, 1, 1023, Some(&[1022]), 512),
            None
        );
        assert_eq!(
            resolve_yoco_l20_tail_rows(4096, 1, 4096, Some(&[4095]), 0),
            None
        );
        assert_eq!(resolve_yoco_l20_tail_rows(4096, 1, 4096, None, 512), None);
    }
}
