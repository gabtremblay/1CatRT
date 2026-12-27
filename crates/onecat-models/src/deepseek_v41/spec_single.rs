// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Single-node (PP1) DSpark5 + N-gram speculative helpers for DeepSeek-V4.1.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, GraphCache, OnecatStream, Session};
use onecat_plan::model_config::ModelSources;
use onecat_plan::{AccelDecision, SM70ExecutionPlan, SpecAccelPolicy};
use tracing::{info, warn};

use crate::blocks::NgramLookupDrafter;
use crate::{
    GraphCaptureDims, MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE,
    ModelRunner, MtpRoundInput, MtpSyncInput, StepInput, spec_graph_key,
};

use super::DeepseekV41Rank;
use super::types::{
    DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFT_BATCH, DSPARK_META_OFF_ANCHORS,
    DSPARK_META_OFF_MARKOV_PREV, DSPARK_META_OFF_POSITIONS, DSPARK_META_OFF_SLOTS,
    DSPARK_META_OFF_TOKENS, DSPARK_NOISE_TOKEN_ID,
};

const SINGLE_NODE_DSPARK_VRAM_RESERVE_BYTES: usize = 2_350_000_000;

fn dspark_disabled_by_env() -> bool {
    std::env::var("ONECAT_EXL3_NO_DSPARK")
        .ok()
        .is_some_and(|v| matches!(v.trim(), "1" | "true" | "yes"))
}

fn resolve_dspark_rank0_dir(cand: &Path) -> Option<PathBuf> {
    if cand.join("rank0.1cw").is_file() {
        return Some(cand.to_path_buf());
    }
    let stage0 = cand.join("stage0");
    if stage0.join("rank0.1cw").is_file() {
        return Some(stage0);
    }
    None
}

/// Resolves an optional DSpark-5 sidecar directory for single-node (`pp_size == 1`) execution.
pub(super) fn resolve_single_node_dspark_dir(sources: &ModelSources) -> Option<PathBuf> {
    if dspark_disabled_by_env() {
        return None;
    }
    let env_dir = std::env::var_os("ONECAT_DSPARK_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let candidates = [
        env_dir,
        Some(sources.pack_dir.join("dsv41_dspark")),
        Some(sources.pack_dir.join("dspark")),
        sources.pack_dir.parent().map(|p| p.join("dsv41_dspark")),
        sources.pack_dir.parent().map(|p| p.join("dspark")),
        Some(sources.model_dir.join("dsv41_dspark")),
        Some(sources.model_dir.join("dspark")),
    ];
    candidates
        .into_iter()
        .flatten()
        .find_map(|d| resolve_dspark_rank0_dir(&d))
}

/// Returns `(dspark_dir, extra_vram_reserve_bytes)` before EXL3 bank & KV allocation on PP1.
pub(super) fn single_node_dspark_reserve(
    pp_size: usize,
    plan: &SM70ExecutionPlan,
    has_lm_head: bool,
    sources: &ModelSources,
) -> (Option<PathBuf>, usize) {
    if pp_size > 1 || plan.mtp_steps == 0 || !has_lm_head {
        return (None, 0);
    }
    match resolve_single_node_dspark_dir(sources) {
        Some(dir) => (Some(dir), SINGLE_NODE_DSPARK_VRAM_RESERVE_BYTES),
        None => (None, 0),
    }
}

/// Computes stage VRAM headroom after EXL3 bank & weights load.
#[inline]
pub(super) fn stage_headroom_bytes(
    has_exl3_bank: bool,
    has_lm_head: bool,
    extra_dspark_reserve: usize,
) -> u64 {
    if has_exl3_bank {
        1_610_612_736 + extra_dspark_reserve as u64
    } else if has_lm_head {
        5_368_709_120
    } else {
        2_147_483_648
    }
}

/// Optionally loads the DeepSeek-V4.1 vision tower on stage 0.
pub(super) fn maybe_load_dsv41_vision(
    start_layer: usize,
    sess: &Session,
    model_dir: &Path,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<Option<Box<onecat_vision::deepseek_vit::DeepseekV41VisionTower>>> {
    if start_layer != 0 {
        return Ok(None);
    }
    Ok(
        onecat_vision::deepseek_vit::DeepseekV41VisionTower::try_load_from_model_dir(
            sess,
            model_dir,
            hidden_size,
            stream,
        )?
        .map(Box::new),
    )
}

impl DeepseekV41Rank {
    /// Initializes single-node (`pp_size == 1`) speculative decoding: prefers DSpark-5 sidecar
    /// when present, otherwise falls back to zero-VRAM `NgramLookupDrafter`.
    pub(super) fn init_single_node_spec(
        &mut self,
        sess: &Session,
        plan: &SM70ExecutionPlan,
        dspark_dir: Option<&Path>,
    ) -> Result<()> {
        if self.pp_size > 1 || plan.mtp_steps == 0 || !self.is_last_stage() {
            return Ok(());
        }
        let k = plan.mtp_steps.clamp(1, DSPARK_BLOCK_SIZE);
        if let Some(dir) = dspark_dir {
            match self.load_dspark(sess, None, dir, 4) {
                Ok(true) => {
                    self.spec_max_steps = k;
                    self.spec_capture_k = k;
                    self.accel.spec_draft_steps = k;
                    info!(
                        rank = self.rank,
                        k,
                        dir = %dir.display(),
                        "enabled single-node DeepSeek-V4.1 DSpark5 speculative decoding"
                    );
                    return Ok(());
                }
                Ok(false) => {}
                Err(e) => {
                    warn!(
                        rank = self.rank,
                        dir = %dir.display(),
                        error = %e,
                        "single-node DSpark5 load failed; falling back to N-gram lookup drafter"
                    );
                }
            }
        }
        let max_b = DSPARK_MAX_DRAFT_BATCH.min(self.step_io.max_batch).max(1);
        self.ngram_drafter = Some(NgramLookupDrafter::new(
            k,
            max_b,
            self.step_io.max_batch + 8,
        ));
        self.spec_max_steps = k;
        self.spec_capture_k = k;
        self.accel.spec = AccelDecision::active(
            SpecAccelPolicy::NgramLookup,
            format!("model-free N-gram prompt-lookup speculative drafter (K={k}, 0 extra VRAM)"),
        );
        self.accel.spec_draft_steps = k;
        info!(
            rank = self.rank,
            k, max_b, "enabled single-node DeepSeek-V4.1 N-gram speculative decoding"
        );
        Ok(())
    }

    pub(super) fn stage_dummy_dspark_draft_meta(
        &mut self,
        batch_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let dummy_slot = self.dummy_state_slot;
        let dspark = self.dspark_mut()?;
        for s in 0..batch_size {
            dspark.h_draft_meta[DSPARK_META_OFF_SLOTS + s] = dummy_slot;
            dspark.h_draft_meta[DSPARK_META_OFF_ANCHORS + s] = 1;
            dspark.h_draft_meta[DSPARK_META_OFF_MARKOV_PREV + s] = 0;
            for j in 0..DSPARK_BLOCK_SIZE {
                dspark.h_draft_meta[DSPARK_META_OFF_TOKENS + s * DSPARK_BLOCK_SIZE + j] =
                    if j == 0 { 0 } else { DSPARK_NOISE_TOKEN_ID };
                dspark.h_draft_meta[DSPARK_META_OFF_POSITIONS + s * DSPARK_BLOCK_SIZE + j] =
                    1 + j as i32;
            }
        }
        dspark
            .d_draft_meta
            .copy_from_host_slice(dspark.h_draft_meta.as_slice(), stream)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dspark_draft_all_ranks(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        k: usize,
        max_k: usize,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let actual_b = round.num_seqs.max(0) as usize;
        if actual_b == 0 || k == 0 {
            return Ok(Vec::new());
        }
        let graph_b = bucket_size.filter(|&b| {
            b >= actual_b
                && b <= DSPARK_MAX_DRAFT_BATCH
                && graph_cache.has(spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, k, max_k))
        });
        let run_b = graph_b.unwrap_or(actual_b);
        let dummy_slot = self.dummy_state_slot;
        {
            let dspark = self.dspark_mut()?;
            for s in 0..actual_b {
                let tok = round.last_accepted_tokens[s];
                let delta = round.rope_pos_deltas.get(s).copied().unwrap_or(0);
                let pos = (round.base_kv_lens[s] + delta).max(0);
                let slot = round.state_slots.get(s).copied().unwrap_or(dummy_slot);
                dspark.h_draft_meta[DSPARK_META_OFF_SLOTS + s] = slot;
                dspark.h_draft_meta[DSPARK_META_OFF_ANCHORS + s] = pos;
                dspark.h_draft_meta[DSPARK_META_OFF_MARKOV_PREV + s] = tok;
                for j in 0..DSPARK_BLOCK_SIZE {
                    dspark.h_draft_meta[DSPARK_META_OFF_TOKENS + s * DSPARK_BLOCK_SIZE + j] =
                        if j == 0 { tok } else { DSPARK_NOISE_TOKEN_ID };
                    dspark.h_draft_meta[DSPARK_META_OFF_POSITIONS + s * DSPARK_BLOCK_SIZE + j] =
                        pos + j as i32;
                }
            }
            for s in actual_b..run_b {
                dspark.h_draft_meta[DSPARK_META_OFF_SLOTS + s] = dummy_slot;
                dspark.h_draft_meta[DSPARK_META_OFF_ANCHORS + s] = 1;
                dspark.h_draft_meta[DSPARK_META_OFF_MARKOV_PREV + s] = 0;
                for j in 0..DSPARK_BLOCK_SIZE {
                    dspark.h_draft_meta[DSPARK_META_OFF_TOKENS + s * DSPARK_BLOCK_SIZE + j] =
                        if j == 0 { 0 } else { DSPARK_NOISE_TOKEN_ID };
                    dspark.h_draft_meta[DSPARK_META_OFF_POSITIONS + s * DSPARK_BLOCK_SIZE + j] =
                        1 + j as i32;
                }
            }
            dspark
                .d_draft_meta
                .copy_from_host_slice(dspark.h_draft_meta.as_slice(), stream)?;
        }
        if let Some(b) = graph_b {
            graph_cache.launch(spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, k, max_k), stream)?;
        } else {
            self.run_dspark_draft_forward_raw(sess, comm, run_b, k, stream)?;
        }
        let mut drafts = vec![0i32; actual_b * k];
        self.dspark_ref()?
            .d_draft_out
            .copy_to_host_slice(&mut drafts, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(drafts)
    }

    fn build_verify_step_input(&self, round: &MtpRoundInput, drafts: &[i32]) -> StepInput {
        let actual_b = round.num_seqs.max(0) as usize;
        let k = round.mtp_steps.max(0) as usize;
        let k1 = k + 1;
        let total = actual_b * k1;
        let mut token_ids = Vec::with_capacity(total);
        let mut positions = Vec::with_capacity(total);
        let mut seq_lens = Vec::with_capacity(actual_b);
        let mut query_start_loc = Vec::with_capacity(actual_b + 1);
        let mut state_slots = Vec::with_capacity(actual_b);
        query_start_loc.push(0);
        for s in 0..actual_b {
            let base = round.base_kv_lens[s];
            let delta = round.rope_pos_deltas.get(s).copied().unwrap_or(0);
            seq_lens.push(base + k1 as i32);
            state_slots.push(
                round
                    .state_slots
                    .get(s)
                    .copied()
                    .unwrap_or(self.dummy_state_slot),
            );
            for j in 0..k1 {
                token_ids.push(if j == 0 {
                    round.last_accepted_tokens[s]
                } else {
                    drafts[s * k + j - 1]
                });
                positions.push((base + delta + j as i32).max(0));
            }
            query_start_loc.push(((s + 1) * k1) as i32);
        }
        StepInput {
            token_ids,
            positions,
            slot_mapping: Vec::new(),
            block_table: round.block_table.clone(),
            max_blocks_per_seq: round.max_blocks_per_seq,
            seq_lens,
            query_start_loc,
            state_slots,
            reset_state_slots: Vec::new(),
            logit_token_indices: Vec::new(),
            num_seqs: actual_b as i32,
            num_tokens: total as i32,
            max_q_len: k1 as i32,
            max_kv_len: round.max_kv_len,
            is_pure_decode: false,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: round.mtp_seq_slots.clone(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: round.rope_pos_deltas.clone(),
            lora_adapter_ids: Vec::new(),
        }
    }

    pub(super) fn run_single_node_mtp_prefill_sync(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some((ctx_slots, ctx_positions)) = self.pending_prefill_aux.take() {
            if !ctx_slots.is_empty() && self.dspark.is_some() {
                self.dspark_commit_context_kv(sess, comm, &ctx_slots, &ctx_positions, stream)?;
            }
            self.dspark_clear_aux_capture();
        }
        if let Some(ngram) = self.ngram_drafter.as_mut() {
            ngram.observe_prefill(input, sampled_tokens);
        }
        Ok(())
    }

    pub(super) fn execute_single_node_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let actual_b = round.num_seqs.max(0) as usize;
        let k = round.mtp_steps.max(0) as usize;
        if actual_b == 0 || k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let k1 = k + 1;
        let max_k = self.mtp_steps().max(1);
        let max_b = self.mtp_max_batch();
        let drafts = if self.dspark.is_some() {
            self.dspark_draft_all_ranks(
                sess,
                comm,
                graph_cache,
                round,
                bucket_size,
                k,
                max_k,
                stream,
            )?
        } else if let Some(ngram) = self.ngram_drafter.as_ref() {
            ngram.draft_batch(round)
        } else {
            bail!("DeepseekV41Rank::execute_mtp_round called with no active drafter");
        };

        let verify_input = self.build_verify_step_input(round, &drafts);
        self.last_verify_state_slots = verify_input.state_slots.clone();
        let verify_key = |b: usize| spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, k, max_k);
        let use_graph = bucket_size.is_some_and(|b| {
            b >= actual_b
                && b <= max_b
                && round.max_kv_len <= self.graph_max_kv_len
                && self
                    .exl3_bank
                    .as_ref()
                    .is_none_or(|bank| ((b * k1) as i32) <= bank.doorbell_max_tokens)
                && graph_cache.has(verify_key(b))
        });
        let eff_b = if use_graph {
            bucket_size.unwrap_or(actual_b)
        } else {
            actual_b
        };
        if use_graph {
            self.prepare_verify_replay(sess, &verify_input, eff_b, k1, stream)?;
            self.prepare_exl3_for_step(eff_b * k1, stream)?;
            graph_cache.launch(verify_key(eff_b), stream)?;
        } else {
            self.end_verify_capture();
            self.prepare_step(sess, &verify_input, stream)?;
            self.verify_save_c2 = true;
            self.dspark_set_direct_aux_capture((actual_b * k1) as i32);
            let dims = GraphCaptureDims {
                num_seqs: actual_b as i32,
                num_tokens: (actual_b * k1) as i32,
                max_q_len: k1 as i32,
                max_kv_len: round.max_kv_len,
                max_blocks_per_seq: round.max_blocks_per_seq,
            };
            let fwd_res = self.forward_prepared(sess, comm, dims, None, stream);
            self.end_verify_capture();
            fwd_res?;
        }

        self.snapshot_verify_c2_by_slot(&verify_input.state_slots, k1, stream)?;
        if self.dspark.is_some() {
            let sync_key = spec_graph_key(MTP_SYNC_GRAPH_BASE, eff_b, k, max_k);
            if use_graph && graph_cache.has(sync_key) {
                let run_count = eff_b * k1;
                {
                    let dspark = self.dspark_mut()?;
                    let mut idx = 0usize;
                    for s in 0..actual_b {
                        let slot = verify_input.state_slots[s];
                        for j in 0..k1 {
                            dspark.h_ctx_slots[idx] = slot;
                            dspark.h_ctx_positions[idx] = verify_input.positions[s * k1 + j];
                            idx += 1;
                        }
                    }
                    dspark.h_ctx_slots[idx..run_count].fill(-1);
                    dspark.h_ctx_positions[idx..run_count].fill(0);
                    dspark
                        .d_ctx_slots
                        .copy_from_host_slice(&dspark.h_ctx_slots[..run_count], stream)?;
                    dspark
                        .d_ctx_positions
                        .copy_from_host_slice(&dspark.h_ctx_positions[..run_count], stream)?;
                }
                graph_cache.launch(sync_key, stream)?;
            } else {
                let mut ctx_slots = Vec::with_capacity(actual_b * k1);
                for &slot in &verify_input.state_slots {
                    for _ in 0..k1 {
                        ctx_slots.push(slot);
                    }
                }
                self.dspark_commit_context_kv(
                    sess,
                    comm,
                    &ctx_slots,
                    &verify_input.positions,
                    stream,
                )?;
            }
        }

        let total_verify = actual_b * k1;
        if round.materialize_logits {
            self.materialize_verify_logits_fp16(sess, total_verify as i32, stream)?;
            return Ok((drafts, vec![0i32; total_verify]));
        }
        if self.verify_tokens_buf().is_none() {
            self.lm_head.finish_greedy_argmax(
                comm,
                total_verify as i32,
                DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
                false,
                true,
                false,
                stream,
            )?;
        }
        let mut verify_tokens = vec![0i32; total_verify];
        self.lm_head
            .d_verify_tokens
            .copy_to_host_slice(&mut verify_tokens, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok((drafts, verify_tokens))
    }

    pub(super) fn execute_single_node_mtp_sync(
        &mut self,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let k1 = sync.mtp_steps.max(0) + 1;
        let slots = std::mem::take(&mut self.last_verify_state_slots);
        if !slots.is_empty() {
            self.commit_verify_accept(&slots, &sync.accept_indices, k1, stream)?;
        }
        if let Some(ngram) = self.ngram_drafter.as_mut() {
            ngram.observe_sync(sync);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_dspark_rank0_dir;

    #[test]
    fn resolve_dspark_rank0_dir_finds_flat_and_stage0() {
        let base = std::env::temp_dir().join(format!("onecat_dspark_dir_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let flat = base.join("flat");
        let nested = base.join("nested").join("stage0");
        std::fs::create_dir_all(&flat).expect("mkdir flat");
        std::fs::create_dir_all(&nested).expect("mkdir nested");
        std::fs::write(flat.join("rank0.1cw"), b"ok").expect("write flat");
        std::fs::write(nested.join("rank0.1cw"), b"ok").expect("write nested");

        assert_eq!(resolve_dspark_rank0_dir(&flat), Some(flat.clone()));
        assert_eq!(
            resolve_dspark_rank0_dir(&base.join("nested")),
            Some(nested.clone())
        );
        assert_eq!(resolve_dspark_rank0_dir(&base.join("missing")), None);
        let _ = std::fs::remove_dir_all(&base);
    }
}
