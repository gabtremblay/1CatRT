// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Per-rank raw-NVMe MFlashKV Partition C Cold KV Host & Unified HiCache Dispatch.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use onecat_kv::{
    HICACHE_DROP_GDN_ONLY_L1_BLOCK, HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp,
    HiCachePrefetchOp, L3_LBA_BYTES, L3_MIN_SAFE_RAW_NVME_BASE_LBA, L3_TAIL_GUARD_LBAS,
    L3DualArenaLayout,
};
use onecat_models::ModelRunner;
use onecat_models::blocks::PagedKvArena;
use onecat_ops::mem as ops_mem;
use onecat_ops::mflashkv::{MFlashKvClient, MFlashKvOpenParams, MIN_SAFE_COLD_KV_BASE_LBA};
use onecat_ops::{Event, OnecatStream, PinnedBuf, Session, Stream};
use onecat_plan::{ModelConfig, SM70ExecutionPlan};
use tracing::info;

use super::ColdKvMFlashConfig;
use crate::engine::host_kv_slab::{
    RankRamHiCacheHost, SharedHostKvRegistry, hicache_carries_prefix_state,
    prefix_state_restorable, should_clear_gdn_buf_on_evict,
};
use crate::engine::host_state_slab::HostStateSlab;

const MFLASHKV_STAGE_BATCH_BLOCKS: usize = 64;

/// Per-rank L2/L3 Cold KV backing store: either pinned CPU RAM slab or raw-NVMe MFlashKV Partition C.
pub(in crate::engine) enum RankHiCacheHost {
    Ram(Box<RankRamHiCacheHost>),
    MFlashKv(Box<RankMFlashKvColdHost>),
}

impl RankHiCacheHost {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine) fn alloc(
        sess: &Session,
        rank: usize,
        world_size: usize,
        plan: &SM70ExecutionPlan,
        model_cfg: &ModelConfig,
        runner: &mut dyn ModelRunner,
        shared_registry: Option<&SharedHostKvRegistry>,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if let Some(mf) = RankMFlashKvColdHost::try_alloc(sess, rank, plan, model_cfg, runner)? {
            return Ok(Some(Self::MFlashKv(Box::new(mf))));
        }
        Ok(RankRamHiCacheHost::alloc(
            sess,
            rank,
            world_size,
            plan,
            model_cfg,
            runner,
            shared_registry,
            stream,
        )?
        .map(|ram| Self::Ram(Box::new(ram))))
    }

    #[inline]
    pub(in crate::engine) fn reported_budget_bytes(&self) -> usize {
        match self {
            Self::Ram(r) => r.rank_budget_bytes(),
            Self::MFlashKv(m) => m.reported_budget_bytes(),
        }
    }

    #[inline]
    pub(in crate::engine) fn needs_state_slab_capture_alloc(
        &self,
        evict_ops: &[HiCacheEvictOp],
    ) -> bool {
        match self {
            Self::Ram(r) => r.needs_state_slab_capture_alloc(evict_ops),
            Self::MFlashKv(_) => false,
        }
    }

    pub(in crate::engine) fn capture_state_slab_snapshots(
        &mut self,
        state_slab: &HostStateSlab,
        evict_ops: &[HiCacheEvictOp],
    ) -> Result<()> {
        match self {
            Self::Ram(r) => r.capture_state_slab_snapshots(state_slab, evict_ops),
            Self::MFlashKv(m) => m.capture_state_slab_snapshots(state_slab, evict_ops),
        }
    }

    pub(in crate::engine) fn execute_ops(
        &mut self,
        runner: &dyn ModelRunner,
        evict_ops: &[HiCacheEvictOp],
        prefetch_ops: &[HiCachePrefetchOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::Ram(r) => r.execute_ops(runner, evict_ops, prefetch_ops, compute_stream),
            Self::MFlashKv(m) => m.execute_ops(runner, evict_ops, prefetch_ops, compute_stream),
        }
    }

    pub(in crate::engine) fn sync_stream(&self) -> Result<()> {
        match self {
            Self::Ram(r) => r.sync_stream(),
            Self::MFlashKv(m) => m.sync_stream(),
        }
    }
}

/// Per-rank raw NVMe MFlashKV Partition C backing store for `RankHiCacheHost`.
/// Holds only tiny pinned DMA staging buffers (~7.4 MiB/rank) while backing tens of millions of
/// cold KV tokens + thousands of sliding-window prefix snapshots directly on raw NVMe LBAs.
pub(in crate::engine) struct RankMFlashKvColdHost {
    rank: usize,
    client: Arc<MFlashKvClient>,
    layout: L3DualArenaLayout,
    usable_bytes: usize,
    gdn_slot_bytes: usize,
    kv_stage: PinnedBuf<u8>,
    win_stage: Option<PinnedBuf<u8>>,
    slot_hashes: HashMap<usize, u64>,
    win_slots: HashMap<usize, usize>,
    win_order: VecDeque<usize>,
    win_free: Vec<usize>,
    win_next: usize,
    dma_stream: Stream,
    compute_ready_ev: Event,
    dma_done_ev: Event,
}

impl RankMFlashKvColdHost {
    fn try_alloc(
        sess: &Session,
        rank: usize,
        plan: &SM70ExecutionPlan,
        model_cfg: &ModelConfig,
        runner: &mut dyn ModelRunner,
    ) -> Result<Option<Self>> {
        let Some(cfg) = ColdKvMFlashConfig::from_env() else {
            return Ok(None);
        };
        let gdn_slot_bytes = runner.gdn_host_bytes_per_slot();
        let num_prefix_state_slots = runner.num_gdn_prefix_slots();
        let has_state = model_cfg.has_recurrent_prefix_state();
        if !plan.enable_prefix_cache
            || !prefix_state_restorable(has_state, num_prefix_state_slots)
            || !hicache_carries_prefix_state(has_state, gdn_slot_bytes)
        {
            return Ok(None);
        }
        let kv_block_bytes = runner.kv_host_bytes_per_block();
        if kv_block_bytes == 0 {
            return Ok(None);
        }
        ensure!(
            cfg.base_lba >= L3_MIN_SAFE_RAW_NVME_BASE_LBA,
            "MFlashKV Cold KV base_lba={} < {} (refusing to overlap Partition A/B)",
            cfg.base_lba,
            L3_MIN_SAFE_RAW_NVME_BASE_LBA
        );
        let comp_slot_lbas = u32::try_from(kv_block_bytes.div_ceil(L3_LBA_BYTES))
            .map_err(|_| anyhow::anyhow!("comp_slot_lbas overflow"))?;
        let win_slot_lbas = if gdn_slot_bytes > 0 {
            u32::try_from(gdn_slot_bytes.div_ceil(L3_LBA_BYTES))
                .map_err(|_| anyhow::anyhow!("win_slot_lbas overflow"))?
        } else {
            1
        };
        let rank_qid = cfg.qid.saturating_add(rank as u32);
        let client = Arc::new(MFlashKvClient::open_bridge(&MFlashKvOpenParams {
            gpu: rank as i32,
            target_index: cfg.target_index,
            qid: rank_qid,
            device_path: cfg.device_path.clone(),
            chunk_blocks: cfg.chunk_blocks,
            block_cache_mib: 0,
            min_write_lba: cfg.base_lba.max(MIN_SAFE_COLD_KV_BASE_LBA),
            explicit_lib_path: None,
        })?);
        let total_lbas = client.stats()?.block_count;
        let max_lbas_cap = if cfg.max_size_gib > 0.0 {
            Some(((cfg.max_size_gib * 1024.0 * 1024.0 * 1024.0) / (L3_LBA_BYTES as f64)) as u64)
        } else {
            None
        };
        let frac = if gdn_slot_bytes > 0 {
            cfg.comp_arena_fraction
        } else {
            0.95
        };
        let layout = L3DualArenaLayout::compute(
            total_lbas,
            cfg.base_lba,
            max_lbas_cap,
            comp_slot_lbas,
            win_slot_lbas,
            frac,
            true,
        )?;
        let avail_lbas = total_lbas.saturating_sub(cfg.base_lba.saturating_add(L3_TAIL_GUARD_LBAS));
        let usable_lbas = match max_lbas_cap {
            Some(cap) if cap > 0 => avail_lbas.min(cap),
            _ => avail_lbas,
        };
        let usable_bytes = (usable_lbas as usize).saturating_mul(L3_LBA_BYTES);
        let kv_stride = (comp_slot_lbas as usize) * L3_LBA_BYTES;
        let kv_stage = PinnedBuf::zeroed(MFLASHKV_STAGE_BATCH_BLOCKS * kv_stride)?;
        let win_stage = if gdn_slot_bytes > 0 {
            Some(PinnedBuf::zeroed((win_slot_lbas as usize) * L3_LBA_BYTES)?)
        } else {
            None
        };
        let dma_stream = Stream::new(sess, false)?;
        let compute_ready_ev = Event::new(sess, false)?;
        let dma_done_ev = Event::new(sess, false)?;
        let cold_tokens = layout.comp_capacity.saturating_mul(plan.block_size);
        let staging_mib =
            (kv_stage.len() + win_stage.as_ref().map_or(0, |b| b.len())) as f64 / (1024.0 * 1024.0);
        info!(
            rank,
            qid = rank_qid,
            device = %cfg.device_path,
            base_lba = layout.comp_base_lba,
            comp_slots = layout.comp_capacity,
            cold_kv_tokens = cold_tokens,
            win_slots = if gdn_slot_bytes > 0 {
                layout.win_capacity
            } else {
                0
            },
            comp_slot_kib = (comp_slot_lbas as usize) * 4,
            win_slot_kib = (win_slot_lbas as usize) * 4,
            nvme_gib = format_args!(
                "{:.2}",
                layout.total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
            ),
            host_staging_mib = format_args!("{:.2}", staging_mib),
            "mounted MFlashKV Partition C raw-NVMe Cold KV tier (0 GiB host RAM slab)"
        );
        Ok(Some(Self {
            rank,
            client,
            layout,
            usable_bytes,
            gdn_slot_bytes,
            kv_stage,
            win_stage,
            slot_hashes: HashMap::new(),
            win_slots: HashMap::new(),
            win_order: VecDeque::new(),
            win_free: Vec::new(),
            win_next: 0,
            dma_stream,
            compute_ready_ev,
            dma_done_ev,
        }))
    }

    #[inline]
    fn reported_budget_bytes(&self) -> usize {
        self.usable_bytes
    }

    #[inline]
    fn comp_lba(&self, l2_slot_id: usize) -> u64 {
        self.layout.comp_base_lba + (l2_slot_id as u64) * u64::from(self.layout.comp_slot_lbas)
    }

    #[inline]
    fn win_lba(&self, win_idx: usize) -> u64 {
        self.layout.win_base_lba + (win_idx as u64) * u64::from(self.layout.win_slot_lbas)
    }

    fn apply_win_drops(&mut self, evict_ops: &[HiCacheEvictOp]) {
        for op in evict_ops {
            if op.l1_block_id == HICACHE_DROP_GDN_ONLY_L1_BLOCK {
                self.win_order.retain(|&s| s != op.l2_slot_id);
                if let Some(old_idx) = self.win_slots.remove(&op.l2_slot_id) {
                    self.win_free.push(old_idx);
                }
            }
        }
    }

    fn alloc_or_reuse_win_idx(&mut self, l2_slot_id: usize) -> Result<usize> {
        if let Some(&idx) = self.win_slots.get(&l2_slot_id) {
            self.win_order.retain(|&s| s != l2_slot_id);
            self.win_order.push_back(l2_slot_id);
            return Ok(idx);
        }
        let idx = if let Some(reused) = self.win_free.pop() {
            reused
        } else if self.win_next < self.layout.win_capacity {
            let i = self.win_next;
            self.win_next += 1;
            i
        } else if let Some(oldest_slot) = self.win_order.pop_front()
            && let Some(evicted_idx) = self.win_slots.remove(&oldest_slot)
        {
            evicted_idx
        } else {
            bail!(
                "MFlashKV Cold KV window arena exhausted (win_capacity={})",
                self.layout.win_capacity
            );
        };
        self.win_slots.insert(l2_slot_id, idx);
        self.win_order.push_back(l2_slot_id);
        Ok(idx)
    }

    fn capture_state_slab_snapshots(
        &mut self,
        state_slab: &HostStateSlab,
        evict_ops: &[HiCacheEvictOp],
    ) -> Result<()> {
        if self.gdn_slot_bytes == 0 || !evict_ops.iter().any(|op| op.src_state_slab_slot.is_some())
        {
            return Ok(());
        }
        state_slab.sync_stream()?;
        self.dma_stream.sync()?;
        self.apply_win_drops(evict_ops);
        let slot_bytes = self.gdn_slot_bytes;
        let win_lbas = self.layout.win_slot_lbas;
        for op in evict_ops {
            let Some(slab_slot) = op.src_state_slab_slot else {
                continue;
            };
            if op.l2_slot_id >= self.layout.comp_capacity {
                bail!(
                    "MFlashKV state-slab capture l2_slot_id {} >= comp_capacity {}",
                    op.l2_slot_id,
                    self.layout.comp_capacity
                );
            }
            let win_idx = self.alloc_or_reuse_win_idx(op.l2_slot_id)?;
            if self.rank == 0 {
                let lba = self.win_lba(win_idx);
                let stage = self
                    .win_stage
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("missing MFlashKV win_stage buffer"))?;
                state_slab.copy_slot_to_slice(slab_slot, &mut stage[..slot_bytes])?;
                self.client.write_host(lba, win_lbas, stage, false)?;
            }
            self.slot_hashes.insert(op.l2_slot_id, op.block_hash);
        }
        Ok(())
    }

    fn execute_ops(
        &mut self,
        runner: &dyn ModelRunner,
        evict_ops: &[HiCacheEvictOp],
        prefetch_ops: &[HiCachePrefetchOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if evict_ops.is_empty() && prefetch_ops.is_empty() {
            return Ok(());
        }
        let dma_raw = self.dma_stream.raw();
        ops_mem::event_record(&self.compute_ready_ev, compute_stream)?;
        ops_mem::stream_wait_event(dma_raw, &self.compute_ready_ev)?;
        self.apply_win_drops(evict_ops);

        let comp_lbas = self.layout.comp_slot_lbas;
        let kv_stride = (comp_lbas as usize) * L3_LBA_BYTES;
        let mut owned_evicts: Vec<(usize, usize)> = Vec::with_capacity(evict_ops.len());
        for op in evict_ops {
            if op.l1_block_id == HICACHE_DROP_GDN_ONLY_L1_BLOCK {
                continue;
            }
            if op.l2_slot_id >= self.layout.comp_capacity {
                bail!(
                    "MFlashKV evict l2_slot_id {} >= comp_capacity {}",
                    op.l2_slot_id,
                    self.layout.comp_capacity
                );
            }
            if op.l1_block_id != HICACHE_SKIP_KV_EVICT_L1_BLOCK
                && runner.owns_kv_block(op.l1_block_id)
            {
                owned_evicts.push((op.l1_block_id, op.l2_slot_id));
            }
        }
        for chunk in owned_evicts.chunks(MFLASHKV_STAGE_BATCH_BLOCKS) {
            for (idx, &(l1_block_id, _)) in chunk.iter().enumerate() {
                let dst = self.kv_stage.as_host_mut_ptr().byte_add(idx * kv_stride);
                runner.evict_kv_block_to_host_async(
                    l1_block_id,
                    dst,
                    dma_raw,
                    &self.dma_done_ev,
                )?;
            }
            self.dma_stream.sync()?;
            for (idx, &(_, l2_slot_id)) in chunk.iter().enumerate() {
                let off = idx * kv_stride;
                self.client.write_host(
                    self.comp_lba(l2_slot_id),
                    comp_lbas,
                    &self.kv_stage[off..off + kv_stride],
                    false,
                )?;
            }
        }

        let win_lbas = self.layout.win_slot_lbas;
        for op in evict_ops {
            if op.l1_block_id == HICACHE_DROP_GDN_ONLY_L1_BLOCK {
                continue;
            }
            let prev_hash = self.slot_hashes.get(&op.l2_slot_id).copied();
            if op.src_state_slab_slot.is_some() {
                self.slot_hashes.insert(op.l2_slot_id, op.block_hash);
                continue;
            }
            if let Some(gdn_slot) = op.gdn_snapshot_slot
                && self.gdn_slot_bytes > 0
            {
                let win_idx = self.alloc_or_reuse_win_idx(op.l2_slot_id)?;
                if self.rank == 0 {
                    let lba = self.win_lba(win_idx);
                    let stage = self
                        .win_stage
                        .as_mut()
                        .ok_or_else(|| anyhow::anyhow!("missing MFlashKV win_stage buffer"))?;
                    runner.evict_gdn_slot_to_host_async(
                        gdn_slot,
                        stage.as_host_mut_ptr(),
                        dma_raw,
                        &self.dma_done_ev,
                    )?;
                    self.dma_stream.sync()?;
                    self.client.write_host(lba, win_lbas, stage, false)?;
                }
            } else if should_clear_gdn_buf_on_evict(prev_hash, op.block_hash) {
                self.win_order.retain(|&s| s != op.l2_slot_id);
                if let Some(old_idx) = self.win_slots.remove(&op.l2_slot_id) {
                    self.win_free.push(old_idx);
                }
            }
            self.slot_hashes.insert(op.l2_slot_id, op.block_hash);
        }

        let mut owned_prefetches: Vec<(usize, usize)> = Vec::with_capacity(prefetch_ops.len());
        for op in prefetch_ops {
            if op.l2_slot_id >= self.layout.comp_capacity {
                bail!(
                    "MFlashKV prefetch l2_slot_id {} >= comp_capacity {}",
                    op.l2_slot_id,
                    self.layout.comp_capacity
                );
            }
            if runner.owns_kv_block(op.dst_l1_block_id) {
                owned_prefetches.push((op.l2_slot_id, op.dst_l1_block_id));
            }
        }
        for (chunk_i, chunk) in owned_prefetches
            .chunks(MFLASHKV_STAGE_BATCH_BLOCKS)
            .enumerate()
        {
            if chunk_i > 0 {
                self.dma_stream.sync()?;
            }
            for (idx, &(l2_slot_id, _)) in chunk.iter().enumerate() {
                let off = idx * kv_stride;
                self.client.read_host(
                    self.comp_lba(l2_slot_id),
                    comp_lbas,
                    &mut self.kv_stage[off..off + kv_stride],
                )?;
            }
            for (idx, &(_, dst_l1_block_id)) in chunk.iter().enumerate() {
                let src = self.kv_stage.as_host_ptr().byte_add(idx * kv_stride);
                runner.prefetch_kv_block_from_host_async(
                    src,
                    dst_l1_block_id,
                    dma_raw,
                    &self.dma_done_ev,
                )?;
            }
        }
        if !owned_prefetches.is_empty() {
            self.dma_stream.sync()?;
        }

        for op in prefetch_ops {
            if let Some(dst_gdn_slot) = op.dst_gdn_snapshot_slot
                && self.gdn_slot_bytes > 0
            {
                let &win_idx = self.win_slots.get(&op.l2_slot_id).ok_or_else(|| {
                    anyhow::anyhow!(
                        "MFlashKV prefetch missing window snapshot for l2_slot_id {}",
                        op.l2_slot_id
                    )
                })?;
                let lba = self.win_lba(win_idx);
                let stage = self
                    .win_stage
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("missing MFlashKV win_stage buffer"))?;
                self.client.read_host(lba, win_lbas, stage)?;
                runner.prefetch_gdn_slot_from_host_async(
                    stage.as_host_ptr(),
                    dst_gdn_slot,
                    dma_raw,
                    &self.dma_done_ev,
                )?;
                self.dma_stream.sync()?;
            }
        }

        ops_mem::event_record(&self.dma_done_ev, dma_raw)?;
        PagedKvArena::wait_dma_event(compute_stream, &self.dma_done_ev)
    }

    fn sync_stream(&self) -> Result<()> {
        self.dma_stream.sync()?;
        Ok(())
    }
}

impl Drop for RankMFlashKvColdHost {
    fn drop(&mut self) {
        let _ = self.dma_stream.sync();
    }
}
