// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — ModelRunner trait implementation for DeepseekV41Rank.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, GraphCache, HostMutPtr, HostPtr, OnecatHcTransitionDesc,
    OnecatStream, Session,
};
use onecat_plan::AccelerationProfile;

use crate::{
    ForwardOutcome, GraphCaptureDims, ModelRunner, MtpRoundInput, MtpSyncInput, StepCancelContext,
    StepInput,
};

use super::DeepseekV41Rank;
use super::types::{
    DSPARK_MAX_DRAFT_BATCH, DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES, DSV41_IMAGE_TOKEN_ID,
};

impl ModelRunner for DeepseekV41Rank {
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.end_verify_capture();
        self.step_io.validate_step(input)?;
        self.step_image_runs.clear();
        if !input.is_pure_decode && input.token_ids.contains(&DSV41_IMAGE_TOKEN_ID) {
            let mut run_start = 0i32;
            let mut run_img = input.token_ids[0] == DSV41_IMAGE_TOKEN_ID;
            for (i, &tid) in input.token_ids.iter().enumerate().skip(1) {
                let is_img = tid == DSV41_IMAGE_TOKEN_ID;
                if is_img != run_img {
                    self.step_image_runs
                        .push((run_start, (i as i32) - run_start, run_img));
                    run_start = i as i32;
                    run_img = is_img;
                }
            }
            self.step_image_runs.push((
                run_start,
                (input.token_ids.len() as i32) - run_start,
                run_img,
            ));
        }
        if self.is_first_stage() {
            self.step_io
                .stage_vision_inputs(input.is_pure_decode, &input.vision_inputs);
        }
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        if !input.is_pure_decode && self.dspark.is_some() {
            self.pending_prefill_aux = Some(self.dspark_prepare_prefill_aux(input, stream)?);
        } else {
            self.pending_prefill_aux = None;
            self.dspark_clear_aux_capture();
        }
        // Overlap CPU/NVMe Engram fetches with Layer 0..13 GPU compute on all eager steps.
        self.prepare_engram_rows(input, input.num_tokens as usize, true, stream)?;
        self.prepare_exl3_for_step(input.num_tokens as usize, stream)?;
        self.step_io.upload_step(input, |s| s, stream)
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.end_verify_capture();
        if let Some(bank) = self.exl3_bank.as_ref()
            && (bucket_size as i32) > bank.doorbell_max_tokens
        {
            bail!(
                "EXL3 decode graph bucket {bucket_size} exceeds doorbell_max_tokens={}; using eager dual-lane",
                bank.doorbell_max_tokens
            );
        }
        self.prepare_exl3_for_step(bucket_size, stream)?;
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        for channel in &self.engram_channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&channel.raw),
                0,
                bucket_size * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                stream,
            )?;
        }
        Ok(dims)
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.end_verify_capture();
        self.step_image_runs.clear();
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, bucket_size, false, stream)?;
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

    fn engram_split_layers(&self) -> &[usize] {
        static SPLIT_L1_L14: [usize; 2] = [1, 14];
        if self.engram_channels.len() == 2
            && self.layers.len() > 14
            && self.layers[1].engram.is_some()
            && self.layers[14].engram.is_some()
            && self
                .engram_channels
                .iter()
                .any(|c| !c.host.is_100pct_local())
        {
            &SPLIT_L1_L14
        } else {
            &[]
        }
    }

    fn local_layer_count(&self) -> usize {
        self.layers.len()
    }

    fn prepare_graph_replay_async_engram(
        &mut self,
        sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.end_verify_capture();
        DeepseekV41Rank::prepare_graph_replay_async_engram(self, sess, input, bucket_size, stream)
    }

    fn finish_engram_channel_upload(&self, channel_idx: usize, stream: OnecatStream) -> Result<()> {
        DeepseekV41Rank::finish_engram_channel_upload(self, channel_idx, stream)
    }

    fn forward_prepared_layer_range(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        range: std::ops::Range<usize>,
        (do_ingress, do_egress): (bool, bool),
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = DeepseekV41Rank::forward_prepared_layer_range(
            self,
            sess,
            comm,
            dims,
            None,
            range.start,
            range.end,
            do_ingress,
            do_egress,
            None,
            stream,
        )?;
        Ok(())
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self.forward_prepared_cancelable(
            sess,
            comm,
            dims,
            logit_token_indices,
            None,
            stream,
        )? {
            ForwardOutcome::Completed(ptr) => Ok(ptr),
            ForwardOutcome::Aborted => Ok(ptr::null()),
        }
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let num_layers = self.layers.len();
        self.forward_prepared_layer_range(
            sess,
            comm,
            dims,
            logit_token_indices,
            0,
            num_layers,
            true,
            true,
            cancel,
            stream,
        )
    }

    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.is_sharded()
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_typed(out_token_ids),
            false,
            true,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head.gather_full_logits(comm, num_rows, stream)
    }

    fn lm_head_max_full_logit_rows(&self) -> usize {
        self.lm_head.max_full_logit_rows()
    }

    fn gather_full_logits_range(
        &self,
        comm: Option<&Comm>,
        row_start: usize,
        num_rows: usize,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head
            .gather_full_logits_range(comm, row_start, num_rows, stream)
    }

    fn graph_max_kv_len(&self) -> i32 {
        self.graph_max_kv_len
    }

    fn usable_kv_blocks(&self) -> usize {
        self.usable_kv_blocks
    }

    fn usable_gdn_slots(&self) -> usize {
        self.step_io.max_batch
    }

    fn num_gdn_prefix_slots(&self) -> usize {
        self.num_prefix_slots
    }

    fn gdn_prefix_slot_start(&self) -> i32 {
        self.prefix_slot_start
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_prefix_state_slots(copies, stream)
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.copy_prefix_state_slots(copies, stream)
    }

    #[inline]
    fn supports_decode_frontier_checkpoints(&self) -> bool {
        true
    }

    #[inline]
    fn kv_host_bytes_per_block(&self) -> usize {
        self.kv_host_bytes_per_block_impl()
    }

    #[inline]
    fn owns_kv_block(&self, block_id: usize) -> bool {
        self.owns_kv_block_impl(block_id)
    }

    fn evict_kv_block_to_host_async(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.evict_kv_block_to_host_async_impl(block_id, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_kv_block_from_host_async(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.prefetch_kv_block_from_host_async_impl(src_host_buf, block_id, dma_stream, done_event)
    }

    #[inline]
    fn gdn_host_bytes_per_slot(&self) -> usize {
        self.prefix_state_host_bytes_per_slot()
    }

    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.evict_prefix_state_slot_to_host_async(slot, dst_host_buf, dma_stream, done_event)
    }

    fn prefetch_gdn_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.prefetch_prefix_state_slot_from_host_async(src_host_buf, slot, dma_stream, done_event)
    }

    fn init_hicache_packer(&mut self, sess: &Session, stream: OnecatStream) -> Result<()> {
        self.init_segment_packer_impl(sess, stream)
    }

    #[inline]
    fn supports_gpu_direct_kv_pack(&self) -> bool {
        self.has_segment_packer_impl()
    }

    fn pack_kv_blocks_to_gpu_async(
        &self,
        block_ids: &[usize],
        dst_gpu: DeviceMutPtr,
        item_stride: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.pack_kv_blocks_to_gpu_async_impl(
            block_ids,
            dst_gpu,
            item_stride,
            dma_stream,
            done_event,
        )
    }

    fn unpack_kv_blocks_from_gpu_async(
        &self,
        src_gpu: DevicePtr,
        block_ids: &[usize],
        item_stride: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.unpack_kv_blocks_from_gpu_async_impl(
            src_gpu,
            block_ids,
            item_stride,
            dma_stream,
            done_event,
        )
    }

    fn pack_gdn_slot_to_gpu_async(
        &self,
        slot: usize,
        dst_gpu: DeviceMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.pack_prefix_state_slot_to_gpu_async_impl(slot, dst_gpu, dma_stream, done_event)
    }

    fn unpack_gdn_slot_from_gpu_async(
        &self,
        src_gpu: DevicePtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        self.unpack_prefix_state_slot_from_gpu_async_impl(src_gpu, slot, dma_stream, done_event)
    }

    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    fn has_vision_tower(&self) -> bool {
        self.dsv41_vision.is_some() || self.step_io.vision_bridge.is_some()
    }

    #[inline]
    fn has_mtp(&self) -> bool {
        self.pp_size == 1
            && self.spec_max_steps > 0
            && (self.dspark.is_some() || self.ngram_drafter.is_some())
    }

    #[inline]
    fn mtp_steps(&self) -> usize {
        if self.has_mtp() {
            self.spec_max_steps
        } else {
            0
        }
    }

    #[inline]
    fn mtp_max_batch(&self) -> usize {
        if !self.has_mtp() {
            return 0;
        }
        // Keep all active streams eligible for mtp_slot allocation so C=4/C=8 never split
        // into alternating MtpRound + Standard halves; `spec_capture_widths_for_bucket`
        // restricts EXL3 speculation to B <= ONECAT_EXL3_SPEC_MAX_BATCH (default 2).
        DSPARK_MAX_DRAFT_BATCH.min(self.step_io.max_batch)
    }

    fn max_decode_graph_batch(&self) -> Option<usize> {
        self.exl3_bank
            .as_ref()
            .map(|b| b.doorbell_max_tokens.max(1) as usize)
    }

    fn spec_capture_widths(&self) -> Vec<usize> {
        let max_k = self.mtp_steps();
        if max_k == 0 {
            return Vec::new();
        }
        if self.dspark.is_some() && self.exl3_bank.is_some() {
            // Capture all discrete draft widths (max_k..=1) so DSpark draft/sync graphs cover
            // Dual-Lane K=3..5 AND full zero-sync GPU-doorbell verify graphs cover B=1 K=1..2.
            (1..=max_k).rev().collect()
        } else {
            vec![max_k]
        }
    }

    fn spec_capture_widths_for_bucket(&self, bucket_size: usize) -> Vec<usize> {
        let base = self.spec_capture_widths();
        let Some(bank) = self.exl3_bank.as_ref() else {
            return base;
        };
        if self.dspark.is_some() {
            // Restrict EXL3 DSpark speculation to low-concurrency B <= 2 (C=1/C=2 sweet spot);
            // higher concurrency (C=4/C=8) runs unified Dual-Lane decode (~70-100 tok/s agg).
            let spec_max_b = std::env::var("ONECAT_EXL3_SPEC_MAX_BATCH")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(2);
            if bucket_size <= spec_max_b {
                return base;
            }
            return Vec::new();
        }
        let cap = bank.doorbell_max_tokens.max(1) as usize;
        base.into_iter()
            .filter(|&k| bucket_size.saturating_mul(k + 1) <= cap)
            .collect()
    }

    fn spec_verify_cost_slopes(&self) -> Option<[f64; 5]> {
        // Tiered EXL3 incurs ~+34% extra verify cost per extra token from CPU cold-expert misses
        // scaling linearly with verified tokens (vs +5.5% on dense HBM-resident V100 models).
        // Allow optional env tuning via `ONECAT_EXL3_SPEC_COST_SLOPES="s1,s2,s3,s4,s5"`.
        self.exl3_bank.as_ref().map(|_| {
            if let Ok(raw) = std::env::var("ONECAT_EXL3_SPEC_COST_SLOPES") {
                let vals: Vec<f64> = raw
                    .split(',')
                    .filter_map(|s| s.trim().parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .collect();
                if vals.len() == 5 {
                    return [vals[0], vals[1], vals[2], vals[3], vals[4]];
                }
            }
            [0.34, 0.38, 0.42, 0.46, 0.50]
        })
    }

    #[inline]
    fn set_mtp_capture_width(&mut self, k: usize) {
        let max_k = self.mtp_steps().max(1);
        self.spec_capture_k = k.clamp(1, max_k);
    }

    fn prepare_mtp_draft_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dspark.is_some() {
            if bucket_size == 0 || bucket_size > DSPARK_MAX_DRAFT_BATCH {
                bail!("DSpark5 draft bucket {bucket_size} out of 1..={DSPARK_MAX_DRAFT_BATCH}");
            }
            self.stage_dummy_dspark_draft_meta(bucket_size, stream)?;
        }
        Ok(())
    }

    fn forward_mtp_draft_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dspark.is_some() {
            let max_k = self.mtp_steps().max(1);
            let k = self.spec_capture_k.clamp(1, max_k);
            self.run_dspark_draft_forward_raw(sess, comm, bucket_size, k, stream)
        } else {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
                0,
                4,
                stream,
            )
        }
    }

    fn prepare_mtp_verify_capture(
        &mut self,
        sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let max_k = self.mtp_steps().max(1);
        let k1 = self.spec_capture_k.clamp(1, max_k) + 1;
        let total_toks = bucket_size * k1;
        if let Some(bank) = self.exl3_bank.as_ref()
            && (total_toks as i32) > bank.doorbell_max_tokens
        {
            bail!(
                "EXL3 verify graph tokens {total_toks} exceeds doorbell_max_tokens={}; using eager dual-lane",
                bank.doorbell_max_tokens
            );
        }
        self.prepare_exl3_for_step(total_toks, stream)?;
        let _ = self.prepare_verify_capture(sess, bucket_size, k1, stream)?;
        Ok(())
    }

    fn forward_mtp_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let max_k = self.mtp_steps().max(1);
        let k1 = self.spec_capture_k.clamp(1, max_k) + 1;
        let dims = GraphCaptureDims {
            num_seqs: bucket_size as i32,
            num_tokens: (bucket_size * k1) as i32,
            max_q_len: k1 as i32,
            max_kv_len: self.graph_max_kv_len,
            max_blocks_per_seq: self.step_io.max_blocks_per_seq_cap as i32,
        };
        let _ = self.forward_prepared(sess, comm, dims, None, stream)?;
        Ok(())
    }

    fn prepare_mtp_sync_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(dspark) = self.dspark.as_mut() {
            let max_k = self.spec_max_steps.max(1);
            let count = bucket_size * (self.spec_capture_k.clamp(1, max_k) + 1);
            dspark.h_ctx_slots[..count].fill(-1);
            dspark.h_ctx_positions[..count].fill(0);
            dspark
                .d_ctx_slots
                .copy_from_host_slice(&dspark.h_ctx_slots[..count], stream)?;
            dspark
                .d_ctx_positions
                .copy_from_host_slice(&dspark.h_ctx_positions[..count], stream)?;
        }
        Ok(())
    }

    fn forward_mtp_sync_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dspark.is_some() {
            let max_k = self.mtp_steps().max(1);
            let count = (bucket_size * (self.spec_capture_k.clamp(1, max_k) + 1)) as i32;
            self.run_dspark_ctx_commit_raw(sess, comm, count, stream)
        } else {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
                0,
                4,
                stream,
            )
        }
    }

    fn set_yoco_skip_post_kv(&mut self, skip: bool) {
        self.yoco_skip_post_kv = skip;
    }

    fn mtp_prefill_sync(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.run_single_node_mtp_prefill_sync(sess, comm, input, sampled_tokens, stream)
    }

    fn execute_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.execute_single_node_mtp_round(sess, comm, graph_cache, round, bucket_size, stream)
    }

    fn execute_mtp_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        _graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.execute_single_node_mtp_sync(sync, stream)
    }

    fn warmup_comm(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head
            .reconcile_optional_packs_lockstep(sess, comm, stream)?;
        let _ = self.ensure_lm_head_p2p_ll_ready(comm)?;
        if let Some(tp_comm) = comm
            && (tp_comm.has_nvlink_p2p()
                || (tp_comm.has_all_p2p() && matches!(tp_comm.world_size(), 2 | 4)))
        {
            ops_mhc::comm_ll_ar_mhc_transition_fp32(
                tp_comm,
                &OnecatHcTransitionDesc {
                    num_tokens: 0,
                    ..Default::default()
                },
                stream,
            )?;
            if (tp_comm.has_nvlink_p2p() && matches!(tp_comm.world_size(), 4 | 8))
                || (tp_comm.has_all_p2p() && tp_comm.world_size() == 4)
            {
                self.preload_tp8_sharded_modules(sess, tp_comm, stream)?;
            }
        }
        if self.dcp_size == 4
            && let Some(dcp_comm) = self.dcp_comm.as_ref().or(comm)
            && (dcp_comm.has_nvlink_p2p() || dcp_comm.has_all_p2p())
        {
            self.warmup_dcp_p2p(sess, dcp_comm, stream)?;
        }
        Ok(())
    }
}
