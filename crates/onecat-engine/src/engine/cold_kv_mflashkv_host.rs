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
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatStream, PinnedBuf, Session, Stream,
};
use onecat_plan::{ModelConfig, SM70ExecutionPlan};
use tracing::info;

use super::ColdKvMFlashConfig;
use crate::engine::host_kv_slab::{
    RankRamHiCacheHost, SharedHostKvRegistry, hicache_carries_prefix_state,
    prefix_state_restorable, should_clear_gdn_buf_on_evict,
};
use crate::engine::host_state_slab::HostStateSlab;

const MFLASHKV_HOST_STAGE_BATCH_BLOCKS: usize = 64;
const MFLASHKV_GPU_STAGE_BATCH_BLOCKS: usize = 256;

/// Allocates a zero-initialized GPU staging buffer with a guaranteed `L3_LBA_BYTES` (4 KiB)
/// aligned base offset for MFlashKV GPU-Direct NVMe transfers and 16-byte vectorized pack kernels.
fn alloc_aligned_gpu_stage(
    sess: &Session,
    bytes: usize,
    stream: OnecatStream,
) -> Result<(DeviceBuffer, usize)> {
    let buf = sess.alloc_zeroed(bytes.saturating_add(L3_LBA_BYTES), stream)?;
    let base = DevicePtr::from_buf(&buf).as_u64() as usize;
    let rem = base % L3_LBA_BYTES;
    let align_off = if rem == 0 { 0 } else { L3_LBA_BYTES - rem };
    Ok((buf, align_off))
}

/// Coalesces sorted `l2_slot_id` runs into batched `(first_lbas, block_counts, stage_byte_offsets)`
/// for `MFlashKvClient::{write_slabs_gpu,read_slabs_gpu}`.
///
/// Adjacent `l2_slot_id` values (`slot == prev_slot + 1`) are merged into a single larger slab
/// request because their staging offsets are also contiguous (`idx * kv_stride`). Non-adjacent
/// slots (e.g. DCP stride-4 per-rank slices) emit separate slab requests that MFlashKV pipelines
/// across full NVMe queue depth inside one GPU kernel launch.
fn coalesce_l2_slot_runs(
    l2_slots: &[usize],
    comp_base_lba: u64,
    comp_slot_lbas: u32,
    kv_stride: usize,
) -> (Vec<u64>, Vec<u32>, Vec<usize>) {
    let mut first_lbas = Vec::with_capacity(l2_slots.len());
    let mut block_counts = Vec::with_capacity(l2_slots.len());
    let mut stage_offsets = Vec::with_capacity(l2_slots.len());
    if l2_slots.is_empty() || comp_slot_lbas == 0 {
        return (first_lbas, block_counts, stage_offsets);
    }

    let mut run_start_slot = l2_slots[0];
    let mut run_prev_slot = l2_slots[0];
    let mut run_lbas = comp_slot_lbas;
    let mut run_stage_off = 0usize;

    for (idx, &slot) in l2_slots.iter().enumerate().skip(1) {
        if slot == run_prev_slot.saturating_add(1)
            && let Some(next_lbas) = run_lbas.checked_add(comp_slot_lbas)
        {
            run_prev_slot = slot;
            run_lbas = next_lbas;
        } else {
            first_lbas.push(comp_base_lba + (run_start_slot as u64) * u64::from(comp_slot_lbas));
            block_counts.push(run_lbas);
            stage_offsets.push(run_stage_off);
            run_start_slot = slot;
            run_prev_slot = slot;
            run_lbas = comp_slot_lbas;
            run_stage_off = idx * kv_stride;
        }
    }
    first_lbas.push(comp_base_lba + (run_start_slot as u64) * u64::from(comp_slot_lbas));
    block_counts.push(run_lbas);
    stage_offsets.push(run_stage_off);

    (first_lbas, block_counts, stage_offsets)
}

enum MFlashKvStage {
    /// Zero host RAM staging: fused GPU pack/unpack + batched GPU-Direct `read/write_slabs_gpu`.
    GpuDirect {
        d_kv_stage: DeviceBuffer,
        kv_stage_off: usize,
        d_win_stage: Option<(DeviceBuffer, usize)>,
    },
    /// Legacy pinned host bounce staging (used for file-backed tests or runners without GPU pack).
    HostBounce {
        kv_stage: PinnedBuf<u8>,
        win_stage: Option<PinnedBuf<u8>>,
    },
}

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
        state_tier: bool,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if let Some(mf) =
            RankMFlashKvColdHost::try_alloc(sess, rank, plan, model_cfg, runner, stream)?
        {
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
            state_tier,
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
/// Uses GPU-Direct 4 KiB-aligned staging (`0 MiB` host RAM staging, ~12.6 MiB VRAM/rank) whenever
/// both `libmflashkv_bridge.so` and the `ModelRunner`'s fused GPU pack kernels are available,
/// falling back to pinned host staging for file-backed tests or legacy runners.
pub(in crate::engine) struct RankMFlashKvColdHost {
    rank: usize,
    client: Arc<MFlashKvClient>,
    layout: L3DualArenaLayout,
    usable_bytes: usize,
    gdn_slot_bytes: usize,
    stage: MFlashKvStage,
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
        stream: OnecatStream,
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
        runner.init_hicache_packer(sess, stream)?;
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
        let win_stride = (win_slot_lbas as usize) * L3_LBA_BYTES;
        let use_gpu_direct = client.is_bridge_backed() && runner.supports_gpu_direct_kv_pack();
        let (stage, host_staging_mib, gpu_staging_mib) = if use_gpu_direct {
            let (d_kv_stage, kv_stage_off) =
                alloc_aligned_gpu_stage(sess, MFLASHKV_GPU_STAGE_BATCH_BLOCKS * kv_stride, stream)?;
            let d_win_stage = if gdn_slot_bytes > 0 {
                Some(alloc_aligned_gpu_stage(sess, win_stride, stream)?)
            } else {
                None
            };
            let gpu_bytes = d_kv_stage.len() + d_win_stage.as_ref().map_or(0, |(b, _)| b.len());
            (
                MFlashKvStage::GpuDirect {
                    d_kv_stage,
                    kv_stage_off,
                    d_win_stage,
                },
                0.0,
                gpu_bytes as f64 / (1024.0 * 1024.0),
            )
        } else {
            let kv_stage = PinnedBuf::zeroed(MFLASHKV_HOST_STAGE_BATCH_BLOCKS * kv_stride)?;
            let win_stage = if gdn_slot_bytes > 0 {
                Some(PinnedBuf::zeroed(win_stride)?)
            } else {
                None
            };
            let host_bytes = kv_stage.len() + win_stage.as_ref().map_or(0, |b| b.len());
            (
                MFlashKvStage::HostBounce {
                    kv_stage,
                    win_stage,
                },
                host_bytes as f64 / (1024.0 * 1024.0),
                0.0,
            )
        };
        let dma_stream = Stream::new(sess, false)?;
        let compute_ready_ev = Event::new(sess, false)?;
        let dma_done_ev = Event::new(sess, false)?;
        let cold_tokens = layout.comp_capacity.saturating_mul(plan.block_size);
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
            gpu_direct = use_gpu_direct,
            gpu_staging_mib = format_args!("{:.2}", gpu_staging_mib),
            host_staging_mib = format_args!("{:.2}", host_staging_mib),
            "mounted MFlashKV Partition C raw-NVMe Cold KV tier (0 GiB host RAM slab)"
        );
        Ok(Some(Self {
            rank,
            client,
            layout,
            usable_bytes,
            gdn_slot_bytes,
            stage,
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
        let dma_raw = self.dma_stream.raw();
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
                match &mut self.stage {
                    MFlashKvStage::GpuDirect { d_win_stage, .. } => {
                        let (d_win, off) = d_win_stage.as_ref().ok_or_else(|| {
                            anyhow::anyhow!("missing MFlashKV GPU win_stage buffer")
                        })?;
                        let src_host = state_slab.slot_host_ptr(slab_slot)?;
                        let dst_gpu = DeviceMutPtr::from_buf_offset(d_win, *off);
                        ops_mem::memcpy_h2d_host_async(dst_gpu, src_host, slot_bytes, dma_raw)?;
                        self.client.write_slabs_gpu(
                            &[lba],
                            &[win_lbas],
                            &[dst_gpu.as_const()],
                            dma_raw,
                            false,
                            true,
                        )?;
                    }
                    MFlashKvStage::HostBounce { win_stage, .. } => {
                        let stage = win_stage
                            .as_mut()
                            .ok_or_else(|| anyhow::anyhow!("missing MFlashKV win_stage buffer"))?;
                        state_slab.copy_slot_to_slice(slab_slot, &mut stage[..slot_bytes])?;
                        self.client.write_host(lba, win_lbas, stage, false)?;
                    }
                }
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
                owned_evicts.push((op.l2_slot_id, op.l1_block_id));
            }
        }
        owned_evicts.sort_unstable_by_key(|&(l2_slot_id, _)| l2_slot_id);

        match &mut self.stage {
            MFlashKvStage::GpuDirect {
                d_kv_stage,
                kv_stage_off,
                ..
            } => {
                let stage_mut = DeviceMutPtr::from_buf_offset(d_kv_stage, *kv_stage_off);
                let stage_const = stage_mut.as_const();
                let mut l1_blocks = Vec::with_capacity(MFLASHKV_GPU_STAGE_BATCH_BLOCKS);
                let mut l2_slots = Vec::with_capacity(MFLASHKV_GPU_STAGE_BATCH_BLOCKS);
                for chunk in owned_evicts.chunks(MFLASHKV_GPU_STAGE_BATCH_BLOCKS) {
                    l1_blocks.clear();
                    l2_slots.clear();
                    for &(l2_slot_id, l1_block_id) in chunk {
                        l2_slots.push(l2_slot_id);
                        l1_blocks.push(l1_block_id);
                    }
                    runner.pack_kv_blocks_to_gpu_async(
                        &l1_blocks,
                        stage_mut,
                        kv_stride,
                        dma_raw,
                        &self.dma_done_ev,
                    )?;
                    let (first_lbas, block_counts, stage_offs) = coalesce_l2_slot_runs(
                        &l2_slots,
                        self.layout.comp_base_lba,
                        comp_lbas,
                        kv_stride,
                    );
                    let gpu_srcs: Vec<DevicePtr> = stage_offs
                        .iter()
                        .map(|&off| stage_const.byte_add(off))
                        .collect();
                    self.client.write_slabs_gpu(
                        &first_lbas,
                        &block_counts,
                        &gpu_srcs,
                        dma_raw,
                        false,
                        true,
                    )?;
                }
            }
            MFlashKvStage::HostBounce { kv_stage, .. } => {
                for chunk in owned_evicts.chunks(MFLASHKV_HOST_STAGE_BATCH_BLOCKS) {
                    for (idx, &(_, l1_block_id)) in chunk.iter().enumerate() {
                        let dst = kv_stage.as_host_mut_ptr().byte_add(idx * kv_stride);
                        runner.evict_kv_block_to_host_async(
                            l1_block_id,
                            dst,
                            dma_raw,
                            &self.dma_done_ev,
                        )?;
                    }
                    self.dma_stream.sync()?;
                    for (idx, &(l2_slot_id, _)) in chunk.iter().enumerate() {
                        let off = idx * kv_stride;
                        self.client.write_host(
                            self.layout.comp_base_lba + (l2_slot_id as u64) * u64::from(comp_lbas),
                            comp_lbas,
                            &kv_stage[off..off + kv_stride],
                            false,
                        )?;
                    }
                }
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
                    match &mut self.stage {
                        MFlashKvStage::GpuDirect { d_win_stage, .. } => {
                            let (d_win, off) = d_win_stage.as_ref().ok_or_else(|| {
                                anyhow::anyhow!("missing MFlashKV GPU win_stage buffer")
                            })?;
                            let dst_gpu = DeviceMutPtr::from_buf_offset(d_win, *off);
                            runner.pack_gdn_slot_to_gpu_async(
                                gdn_slot,
                                dst_gpu,
                                dma_raw,
                                &self.dma_done_ev,
                            )?;
                            self.client.write_slabs_gpu(
                                &[lba],
                                &[win_lbas],
                                &[dst_gpu.as_const()],
                                dma_raw,
                                false,
                                true,
                            )?;
                        }
                        MFlashKvStage::HostBounce { win_stage, .. } => {
                            let stage = win_stage.as_mut().ok_or_else(|| {
                                anyhow::anyhow!("missing MFlashKV win_stage buffer")
                            })?;
                            runner.evict_gdn_slot_to_host_async(
                                gdn_slot,
                                stage.as_host_mut_ptr(),
                                dma_raw,
                                &self.dma_done_ev,
                            )?;
                            self.dma_stream.sync()?;
                            self.client.write_host(lba, win_lbas, stage, false)?;
                        }
                    }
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
        owned_prefetches.sort_unstable_by_key(|&(l2_slot_id, _)| l2_slot_id);

        match &mut self.stage {
            MFlashKvStage::GpuDirect {
                d_kv_stage,
                kv_stage_off,
                ..
            } => {
                let stage_mut = DeviceMutPtr::from_buf_offset(d_kv_stage, *kv_stage_off);
                let stage_const = stage_mut.as_const();
                let mut l1_blocks = Vec::with_capacity(MFLASHKV_GPU_STAGE_BATCH_BLOCKS);
                let mut l2_slots = Vec::with_capacity(MFLASHKV_GPU_STAGE_BATCH_BLOCKS);
                for chunk in owned_prefetches.chunks(MFLASHKV_GPU_STAGE_BATCH_BLOCKS) {
                    l1_blocks.clear();
                    l2_slots.clear();
                    for &(l2_slot_id, dst_l1_block_id) in chunk {
                        l2_slots.push(l2_slot_id);
                        l1_blocks.push(dst_l1_block_id);
                    }
                    let (first_lbas, block_counts, stage_offs) = coalesce_l2_slot_runs(
                        &l2_slots,
                        self.layout.comp_base_lba,
                        comp_lbas,
                        kv_stride,
                    );
                    let gpu_dsts: Vec<DeviceMutPtr> = stage_offs
                        .iter()
                        .map(|&off| stage_mut.byte_add(off))
                        .collect();
                    // `read_slabs_gpu` syncs `dma_raw` before writing into `d_kv_stage`, so any
                    // prior chunk's `unpack_kv_blocks_from_gpu_async` has completed before reuse.
                    self.client.read_slabs_gpu(
                        &first_lbas,
                        &block_counts,
                        &gpu_dsts,
                        dma_raw,
                        true,
                    )?;
                    runner.unpack_kv_blocks_from_gpu_async(
                        stage_const,
                        &l1_blocks,
                        kv_stride,
                        dma_raw,
                        &self.dma_done_ev,
                    )?;
                }
            }
            MFlashKvStage::HostBounce { kv_stage, .. } => {
                for (chunk_i, chunk) in owned_prefetches
                    .chunks(MFLASHKV_HOST_STAGE_BATCH_BLOCKS)
                    .enumerate()
                {
                    if chunk_i > 0 {
                        self.dma_stream.sync()?;
                    }
                    for (idx, &(l2_slot_id, _)) in chunk.iter().enumerate() {
                        let off = idx * kv_stride;
                        self.client.read_host(
                            self.layout.comp_base_lba + (l2_slot_id as u64) * u64::from(comp_lbas),
                            comp_lbas,
                            &mut kv_stage[off..off + kv_stride],
                        )?;
                    }
                    for (idx, &(_, dst_l1_block_id)) in chunk.iter().enumerate() {
                        let src = kv_stage.as_host_ptr().byte_add(idx * kv_stride);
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
            }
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
                match &mut self.stage {
                    MFlashKvStage::GpuDirect { d_win_stage, .. } => {
                        let (d_win, off) = d_win_stage.as_ref().ok_or_else(|| {
                            anyhow::anyhow!("missing MFlashKV GPU win_stage buffer")
                        })?;
                        let dst_gpu = DeviceMutPtr::from_buf_offset(d_win, *off);
                        self.client.read_slabs_gpu(
                            &[lba],
                            &[win_lbas],
                            &[dst_gpu],
                            dma_raw,
                            true,
                        )?;
                        runner.unpack_gdn_slot_from_gpu_async(
                            dst_gpu.as_const(),
                            dst_gdn_slot,
                            dma_raw,
                            &self.dma_done_ev,
                        )?;
                    }
                    MFlashKvStage::HostBounce { win_stage, .. } => {
                        let stage = win_stage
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_l2_slot_runs_merges_contiguous_and_keeps_dcp_strided_runs() {
        let base_lba = 70_000_000u64;
        let slot_lbas = 7u32;
        let stride = 7 * 4096;

        // Empty input produces empty outputs.
        let (lbas, counts, offs) = coalesce_l2_slot_runs(&[], base_lba, slot_lbas, stride);
        assert!(lbas.is_empty() && counts.is_empty() && offs.is_empty());

        // Fully contiguous slots merge into 1 slab at offset 0.
        let (lbas, counts, offs) =
            coalesce_l2_slot_runs(&[10, 11, 12, 13], base_lba, slot_lbas, stride);
        assert_eq!(lbas, vec![base_lba + 10 * 7]);
        assert_eq!(counts, vec![28]);
        assert_eq!(offs, vec![0]);

        // DCP TP4 stride-4 slots emit 4 separate slabs at exact staging offsets.
        let (lbas, counts, offs) =
            coalesce_l2_slot_runs(&[0, 4, 8, 12], base_lba, slot_lbas, stride);
        assert_eq!(
            lbas,
            vec![base_lba, base_lba + 28, base_lba + 56, base_lba + 84]
        );
        assert_eq!(counts, vec![7, 7, 7, 7]);
        assert_eq!(offs, vec![0, stride, 2 * stride, 3 * stride]);

        // Mixed contiguous + gapped runs merge contiguous sub-runs cleanly.
        let (lbas, counts, offs) =
            coalesce_l2_slot_runs(&[2, 3, 4, 10, 20, 21], base_lba, slot_lbas, stride);
        assert_eq!(
            lbas,
            vec![base_lba + 2 * 7, base_lba + 10 * 7, base_lba + 20 * 7]
        );
        assert_eq!(counts, vec![21, 7, 14]);
        assert_eq!(offs, vec![0, 3 * stride, 4 * stride]);
    }
}
