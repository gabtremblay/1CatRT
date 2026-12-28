// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — EXL3 Strata Adaptive Hot/Cold VRAM Swapper, Prefill Pre-Warming,
// and Dual-Lane Async 9-Slot LRU Staging.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe_exl3::{self as ops_exl3, Exl3CpuJobArgs, Exl3SlabTransferArgs};
use onecat_ops::{DeviceMutPtr, HostMutPtr, HostPtr, OnecatStream};
use tracing::warn;

use super::exl3_bank::{
    EXL3_H2D_RING_SLOTS, EXL3_STRATA_BATCH, EXL3_YOCO_TAIL_ROWS, Exl3TieredBank,
};

/// Contiguous slice of routes for one unique cold expert in `DualLaneScratch::cold_routes`.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ColdGroupSpan {
    pub(super) eid: usize,
    pub(super) cidx: usize,
    pub(super) start: usize,
    pub(super) len: usize,
}

/// Pre-allocated per-bank scratch for Dual-Lane decode (`4 <= n <= 24`), eliminating all
/// per-layer `Vec` heap allocations in `run_exl3_dual_lane_decode`.
#[derive(Debug, Default)]
pub(super) struct DualLaneScratch {
    pub(super) hot_slots: Vec<i32>,
    pub(super) hot_toks: Vec<i64>,
    pub(super) hot_ws: Vec<f32>,
    pub(super) cold_routes: Vec<(usize, usize, i32, f32)>,
    pub(super) cold_groups: Vec<ColdGroupSpan>,
    pub(super) gpu_cold_slots: Vec<i32>,
    pub(super) gpu_cold_toks: Vec<i64>,
    pub(super) gpu_cold_ws: Vec<f32>,
    pub(super) cpu_cold_toks: Vec<i32>,
    pub(super) cpu_cold_cidxs: Vec<i32>,
    pub(super) cpu_cold_ws: Vec<f32>,
}

impl DualLaneScratch {
    pub(super) fn with_capacity(max_routes: usize) -> Self {
        Self {
            hot_slots: Vec::with_capacity(max_routes),
            hot_toks: Vec::with_capacity(max_routes),
            hot_ws: Vec::with_capacity(max_routes),
            cold_routes: Vec::with_capacity(max_routes),
            cold_groups: Vec::with_capacity(max_routes.min(64)),
            gpu_cold_slots: Vec::with_capacity(max_routes),
            gpu_cold_toks: Vec::with_capacity(max_routes),
            gpu_cold_ws: Vec::with_capacity(max_routes),
            cpu_cold_toks: Vec::with_capacity(max_routes),
            cpu_cold_cidxs: Vec::with_capacity(max_routes),
            cpu_cold_ws: Vec::with_capacity(max_routes),
        }
    }

    #[inline]
    pub(super) fn clear_for_step(&mut self) {
        self.hot_slots.clear();
        self.hot_toks.clear();
        self.hot_ws.clear();
        self.cold_routes.clear();
        self.cold_groups.clear();
        self.gpu_cold_slots.clear();
        self.gpu_cold_toks.clear();
        self.gpu_cold_ws.clear();
        self.cpu_cold_toks.clear();
        self.cpu_cold_cidxs.clear();
        self.cpu_cold_ws.clear();
    }
}

/// In-flight Phase-1 async Strata swap (`pack_slab_d2h` running on `h2d_stream`).
#[derive(Debug, Clone, Copy)]
pub(super) struct PendingStrataSwap {
    pub(super) local_layer: usize,
    pub(super) hot_slot: usize,
    pub(super) cold_idx: usize,
    pub(super) hot_eid: usize,
    pub(super) cold_eid: usize,
}

/// Packs grouped GPU routes directly into pre-allocated pinned tile slices (zero heap allocs).
/// Returns `(num_tiles, max_m)`.
pub(super) fn build_decode_tiles_into(
    route_slots: &[i32],
    tile_pairs: &mut Vec<(i32, i32)>,
    out_tile_slot: &mut [i32],
    out_tile_m: &mut [i32],
    out_tile_routes: &mut [i32],
) -> (usize, i32) {
    tile_pairs.clear();
    tile_pairs.extend(
        route_slots
            .iter()
            .enumerate()
            .map(|(r_idx, &slot)| (slot, r_idx as i32)),
    );
    tile_pairs.sort_unstable_by_key(|&(slot, r_idx)| (slot, r_idx));

    let mut nt = 0usize;
    let mut max_m = 1i32;
    let mut i = 0usize;
    while i < tile_pairs.len() {
        let slot = tile_pairs[i].0;
        let mut end = i + 1;
        while end < tile_pairs.len() && tile_pairs[end].0 == slot {
            end += 1;
        }
        for chunk in tile_pairs[i..end].chunks(4) {
            let m = chunk.len() as i32;
            max_m = max_m.max(m);
            out_tile_slot[nt] = slot;
            out_tile_m[nt] = m;
            let base = nt * 4;
            for j in 0..4 {
                out_tile_routes[base + j] = chunk.get(j).map_or(0, |&(_, r)| r);
            }
            nt += 1;
        }
        i = end;
    }
    (nt, max_m)
}

/// Computes the starting row offset for YOCO tail trimming on the final layer.
/// Returns `Some(row_start)` when all requested `logit_token_indices` lie within the
/// final `EXL3_YOCO_TAIL_ROWS` rows of a prefill step (`num_tokens > EXL3_YOCO_TAIL_ROWS`).
pub(super) fn yoco_tail_start(
    num_tokens: i32,
    is_final_layer: bool,
    logit_token_indices: Option<&[i32]>,
) -> usize {
    let n = num_tokens.max(0) as usize;
    let Some(indices) = logit_token_indices else {
        return 0;
    };
    if !is_final_layer || n <= EXL3_YOCO_TAIL_ROWS || indices.is_empty() {
        return 0;
    }
    let tail_start = n - EXL3_YOCO_TAIL_ROWS;
    if indices
        .iter()
        .all(|&idx| idx >= 0 && (idx as usize) >= tail_start)
    {
        tail_start
    } else {
        0
    }
}

const EXL3_STRATA_EMA_DECAY: f32 = 0.985;
const EXL3_PREFILL_EMA_DECAY: f32 = 0.85;

#[derive(Debug, Copy, Clone, PartialEq)]
pub(super) struct StrataCadence {
    pub(super) min_gap_rounds: u64,
    pub(super) max_swaps_per_step: usize,
    pub(super) ratio_thresh: f32,
    pub(super) min_cold_heat: f32,
}

/// Self-throttling Strata swap cadence from rolling hot-hit EMA (ReVolta Stage 2 behavior).
#[inline]
pub(super) fn resolve_strata_cadence(hit_ema: f32) -> StrataCadence {
    let (min_gap_rounds, max_swaps_per_step, ratio_thresh, min_cold_heat) = if hit_ema < 0.87 {
        (6, 4, 1.35, 1.5)
    } else if hit_ema < 0.91 {
        (16, 2, 1.60, 2.0)
    } else {
        (48, 1, 2.20, 2.5)
    };
    StrataCadence {
        min_gap_rounds,
        max_swaps_per_step,
        ratio_thresh,
        min_cold_heat,
    }
}

impl Exl3TieredBank {
    /// Promotes cold expert `eid` (at `cold_idx`) into a layer's LRU slot via `stage_slab_h2d`
    /// using the dedicated Strata bounce slot (zero `stream_sync` when pinned).
    pub(super) fn promote_cold_into_lru(
        &mut self,
        local_layer: usize,
        eid: usize,
        cold_idx: usize,
        stream: OnecatStream,
    ) -> Result<Option<i32>> {
        let strata_h2d_bounce_off = (EXL3_H2D_RING_SLOTS + 1) * self.max_slab_bytes;
        let layer = &mut self.layers[local_layer];
        let Some(lru_idx) = layer.pick_lru_victim(u64::MAX) else {
            return Ok(None);
        };
        let gpu_slot = layer.n_hot + lru_idx;
        let prev_eid = layer.lru_owner_eid[lru_idx];
        if prev_eid >= 0 {
            let prev_u = prev_eid as usize;
            if let Some(prev_cidx) = layer.cold_expert_ids.iter().position(|&id| id == prev_u) {
                layer.slot_map_host[prev_u] = -((prev_cidx as i32) + 1);
            }
        }

        let off = cold_idx * layer.layout.slab_bytes;
        let is_pinned = layer.cold_slabs.is_pinned();
        let slab_slice = &mut layer.cold_slabs.as_mut_slice()[off..off + layer.layout.slab_bytes];
        let pin_bounce = if is_pinned {
            None
        } else {
            Some(HostMutPtr::from_mut_slice(self.h_pin_bounce.as_mut_slice()))
        };
        let xfer = Exl3SlabTransferArgs {
            host_slab: HostMutPtr::from_mut_slice(slab_slice),
            host_pin_bounce: pin_bounce,
            gpu_bounce: DeviceMutPtr::from_buf_offset(&self.d_gpu_bounce, strata_h2d_bounce_off),
            bank: layer.gpu.mut_ptrs(),
            sizes: layer.gpu.sizes(),
            slot: gpu_slot as i32,
        }
        .to_desc();
        ops_exl3::stage_slab_h2d(&xfer, stream)?;

        self.lru_tick = self.lru_tick.wrapping_add(1);
        layer.lru_owner_eid[lru_idx] = eid as i32;
        layer.lru_last_tick[lru_idx] = self.lru_tick;
        layer.slot_map_host[eid] = gpu_slot as i32;
        self.upload_slot_map(local_layer, stream)?;
        if is_pinned {
            ops_mem::event_record(&self.ev_strata_h2d_done, stream)?;
            self.strata_h2d_pending = true;
        } else {
            ops_mem::stream_sync(stream)?;
        }
        Ok(Some(gpu_slot as i32))
    }

    /// Phase 1 of Pipelined Zero-Sync Async Strata: enqueues up to `EXL3_STRATA_BATCH` read-only
    /// `pack_slab_d2h` transfers on `h2d_stream` (bounce slot `EXL3_H2D_RING_SLOTS`, disjoint from
    /// Phase-2 H2D slot `EXL3_H2D_RING_SLOTS + 1`), returning immediately with ZERO `stream_sync`.
    fn start_async_strata_batch(
        &mut self,
        swaps: &[(usize, usize, usize)],
        stream: OnecatStream,
    ) -> Result<usize> {
        if self.doorbell_armed || !self.pending_strata_swaps.is_empty() || swaps.is_empty() {
            return Ok(0);
        }
        let d2h_bounce_off = EXL3_H2D_RING_SLOTS * self.max_slab_bytes;
        let h2d = self.h2d_stream.raw();
        let mut started = 0usize;
        for &(local_layer, hot_slot, cold_idx) in swaps.iter().take(EXL3_STRATA_BATCH) {
            let layer = &self.layers[local_layer];
            if hot_slot >= layer.n_hot || cold_idx >= layer.n_cold {
                continue;
            }
            let hot_eid = layer.hot_expert_ids[hot_slot];
            let cold_eid = layer.cold_expert_ids[cold_idx];
            if hot_eid == cold_eid {
                continue;
            }
            if started == 0 {
                ops_mem::event_record(&self.ev_strata_compute_done, stream)?;
                ops_mem::stream_wait_event(h2d, &self.ev_strata_compute_done)?;
            }
            let slab_bytes = layer.layout.slab_bytes;
            let host_off = started * self.max_slab_bytes;
            let d2h_xfer = Exl3SlabTransferArgs {
                host_slab: HostMutPtr::from_mut_slice(
                    &mut self.h_swap_d2h.as_mut_slice()[host_off..host_off + slab_bytes],
                ),
                host_pin_bounce: None,
                gpu_bounce: DeviceMutPtr::from_buf_offset(&self.d_gpu_bounce, d2h_bounce_off),
                bank: layer.gpu.mut_ptrs(),
                sizes: layer.gpu.sizes(),
                slot: hot_slot as i32,
            }
            .to_desc();
            ops_exl3::pack_slab_d2h(&d2h_xfer, h2d)?;
            self.pending_strata_swaps.push(PendingStrataSwap {
                local_layer,
                hot_slot,
                cold_idx,
                hot_eid,
                cold_eid,
            });
            started += 1;
        }
        if started > 0 {
            ops_mem::event_record(&self.ev_strata_d2h_done, h2d)?;
        }
        Ok(started)
    }

    /// Phase 2 of Pipelined Zero-Sync Async Strata: polls `ev_strata_d2h_done` (non-blocking);
    /// once ready, commits all batched swaps via `h_swap_h2d` + bounce slot `EXL3_H2D_RING_SLOTS + 1`
    /// on `stream` with ZERO `stream_sync`, leaving `h_swap_d2h` immediately free for the next batch.
    fn poll_complete_strata_swaps(&mut self, stream: OnecatStream) -> Result<usize> {
        if self.doorbell_armed {
            return Ok(0);
        }
        if self.strata_h2d_pending {
            if !self.ev_strata_h2d_done.is_ready()? {
                return Ok(0);
            }
            self.strata_h2d_pending = false;
        }
        if self.pending_strata_swaps.is_empty() || !self.ev_strata_d2h_done.is_ready()? {
            return Ok(0);
        }

        let h2d_bounce_off = (EXL3_H2D_RING_SLOTS + 1) * self.max_slab_bytes;
        let count = self.pending_strata_swaps.len();
        let mut committed = 0usize;
        for k in 0..count {
            let p = self.pending_strata_swaps[k];
            let layer = &mut self.layers[p.local_layer];
            if p.hot_slot >= layer.n_hot
                || p.cold_idx >= layer.n_cold
                || layer.hot_expert_ids[p.hot_slot] != p.hot_eid
                || layer.cold_expert_ids[p.cold_idx] != p.cold_eid
            {
                continue;
            }
            let cur_cold_slot = layer.slot_map_host[p.cold_eid];
            if cur_cold_slot >= layer.n_hot as i32 {
                let lru_idx = (cur_cold_slot as usize) - layer.n_hot;
                if lru_idx < layer.n_lru && layer.lru_owner_eid[lru_idx] == p.cold_eid as i32 {
                    layer.lru_owner_eid[lru_idx] = -1;
                    layer.lru_last_tick[lru_idx] = 0;
                }
            }

            let slab_bytes = layer.layout.slab_bytes;
            let off = p.cold_idx * slab_bytes;
            let host_off = k * self.max_slab_bytes;
            self.h_swap_h2d.as_mut_slice()[host_off..host_off + slab_bytes]
                .copy_from_slice(&layer.cold_slabs.as_slice()[off..off + slab_bytes]);
            layer.cold_slabs.as_mut_slice()[off..off + slab_bytes]
                .copy_from_slice(&self.h_swap_d2h.as_slice()[host_off..host_off + slab_bytes]);

            let h2d_xfer = Exl3SlabTransferArgs {
                host_slab: HostMutPtr::from_mut_slice(
                    &mut self.h_swap_h2d.as_mut_slice()[host_off..host_off + slab_bytes],
                ),
                host_pin_bounce: None,
                gpu_bounce: DeviceMutPtr::from_buf_offset(&self.d_gpu_bounce, h2d_bounce_off),
                bank: layer.gpu.mut_ptrs(),
                sizes: layer.gpu.sizes(),
                slot: p.hot_slot as i32,
            }
            .to_desc();
            ops_exl3::stage_slab_h2d(&h2d_xfer, stream)?;

            layer.hot_expert_ids[p.hot_slot] = p.cold_eid;
            layer.cold_expert_ids[p.cold_idx] = p.hot_eid;
            layer.slot_map_host[p.cold_eid] = p.hot_slot as i32;
            layer.slot_map_host[p.hot_eid] = -((p.cold_idx as i32) + 1);
            layer.last_swap_round = self.strata_round;
            self.upload_slot_map(p.local_layer, stream)?;
            committed += 1;
        }
        self.pending_strata_swaps.clear();
        if committed > 0 {
            ops_mem::event_record(&self.ev_strata_h2d_done, stream)?;
            self.strata_h2d_pending = true;
            self.total_strata_swaps = self.total_strata_swaps.saturating_add(committed as u64);
        }
        Ok(committed)
    }

    /// Records per-layer prefill routing heat into Strata EMA without blocking prefill TTFT.
    /// Actual Hot<->Cold VRAM promotions run asynchronously between decode steps via
    /// [`Self::drain_strata_and_promote`] so prefill never stalls on synchronous PCIe swaps.
    pub(super) fn record_prefill_heat(&mut self, local_layer: usize, expert_counts: &[usize]) {
        if self.doorbell_armed || !self.strata_enabled {
            return;
        }
        if local_layer == 0 {
            self.strata_round = self.strata_round.wrapping_add(1);
        }
        let layer = &mut self.layers[local_layer];
        for v in &mut layer.ema_hits {
            *v *= EXL3_PREFILL_EMA_DECAY;
        }
        for (eid, &cnt) in expert_counts.iter().enumerate() {
            if cnt > 0 && eid < layer.ema_hits.len() {
                layer.ema_hits[eid] += (cnt as f32).min(12.0);
            }
        }
    }

    /// Submits an async AVX-512 BF16 CPU cold-expert job for a prefill chunk on `local_layer`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn submit_prefill_cpu_cold(
        &mut self,
        local_layer: usize,
        num_tokens: i32,
        hidden_size: usize,
        cold_toks: &[i32],
        cold_cidxs: &[i32],
        cold_ws: &[f32],
    ) -> Result<()> {
        let n = num_tokens as usize;
        let layer = &self.layers[local_layer];
        let job = Exl3CpuJobArgs {
            out_fp32: HostMutPtr::from_mut_slice(
                &mut self.h_cpu_out_fp32.as_mut_slice()[..n * hidden_size],
            ),
            x_fp16: HostPtr::from_slice(&self.h_x_fp16.as_slice()[..n * hidden_size]),
            route_tok_idx: cold_toks,
            route_cold_idx: cold_cidxs,
            route_weights: cold_ws,
            cold_packed: HostPtr::from_slice(layer.cold_slabs.as_slice()),
            slab_bytes: layer.layout.slab_bytes,
            num_tokens,
            num_cold: layer.n_cold as i32,
            geom: layer.geom,
            offsets: layer.offsets(),
        }
        .to_desc()?;
        self.cpu_pool.submit(&job)
    }

    /// Stages one prefill cold slab into `ovf_gpu[ring_slot]` on `h2d_stream`. Pinned layers DMA
    /// directly from read-only `cold_slabs` (zero host stall; GPU-side `ev_ovf_done` is exact).
    pub(super) fn stage_prefill_cold_slot(
        &mut self,
        local_layer: usize,
        cidx: usize,
        ring_slot: usize,
        wait_ovf_done: bool,
        wait_h2d_bounce: bool,
    ) -> Result<()> {
        let h2d = self.h2d_stream.raw();
        let is_pinned = self.layers[local_layer].cold_slabs.is_pinned();
        if !is_pinned && wait_h2d_bounce {
            self.ev_h2d_ring[ring_slot].sync()?;
        }
        if wait_ovf_done {
            ops_mem::stream_wait_event(h2d, &self.ev_ovf_done[ring_slot])?;
        }
        let ring_off = ring_slot * self.max_slab_bytes;
        let ovf = self
            .ovf_gpu
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("EXL3 overflow bank missing"))?;
        let layer = &mut self.layers[local_layer];
        let off = cidx * layer.layout.slab_bytes;
        let slab_slice = &mut layer.cold_slabs.as_mut_slice()[off..off + layer.layout.slab_bytes];
        let pin_bounce = if is_pinned {
            None
        } else {
            Some(HostMutPtr::from_mut_slice(
                &mut self.h_pin_bounce.as_mut_slice()[ring_off..ring_off + layer.layout.slab_bytes],
            ))
        };
        let xfer = Exl3SlabTransferArgs {
            host_slab: HostMutPtr::from_mut_slice(slab_slice),
            host_pin_bounce: pin_bounce,
            gpu_bounce: DeviceMutPtr::from_buf_offset(&self.d_gpu_bounce, ring_off),
            bank: ovf.mut_ptrs(),
            sizes: layer.gpu.sizes(),
            slot: ring_slot as i32,
        }
        .to_desc();
        ops_exl3::stage_slab_h2d(&xfer, h2d)?;
        ops_mem::event_record(&self.ev_h2d_ring[ring_slot], h2d)
    }

    /// Updates Strata EMA heat & rolling hit-rate during Dual-Lane decode (`4 <= n <= 24`,
    /// e.g. DSpark K=3..5 verify and C=4..8 decode) directly from `h_topk_ids` (zero allocs).
    pub(super) fn record_dual_lane_hits(
        &mut self,
        local_layer: usize,
        n_hot_routes: usize,
        n_total_routes: usize,
    ) {
        if local_layer == 0 {
            self.strata_round = self.strata_round.wrapping_add(1);
        }
        if n_total_routes > 0 {
            let ratio = (n_hot_routes as f32) / (n_total_routes as f32);
            self.hit_ema = self.hit_ema * 0.992 + ratio * 0.008;
        }
        let ids = &self.h_topk_ids.as_slice()[..n_total_routes];
        let layer = &mut self.layers[local_layer];
        for v in &mut layer.ema_hits {
            *v *= EXL3_STRATA_EMA_DECAY;
        }
        for &eid in ids {
            if eid >= 0 && (eid as usize) < layer.ema_hits.len() {
                layer.ema_hits[eid as usize] += 1.0;
            }
        }
    }

    /// Stages one Dual-Lane cold expert `(eid, cidx)` asynchronously on `h2d_stream` using ring
    /// slot `ring_slot`: prefers a non-active LRU slot (`lru_last_tick != current_tick`), falling
    /// back to transient `ovf_gpu[ring_slot]` (returned as `-(ring_slot + 1)`).
    pub(super) fn stage_dual_lane_cold_async(
        &mut self,
        local_layer: usize,
        eid: usize,
        cidx: usize,
        ring_slot: usize,
        current_tick: u64,
    ) -> Result<(i32, bool)> {
        debug_assert!(ring_slot < EXL3_H2D_RING_SLOTS);
        let h2d = self.h2d_stream.raw();
        let ring_off = ring_slot * self.max_slab_bytes;
        let lru_victim = self.layers[local_layer].pick_lru_victim(current_tick);
        let (bank_mut, target_slot, ret_id, updated_map) = if let Some(lru_idx) = lru_victim {
            let layer = &mut self.layers[local_layer];
            let gpu_slot = layer.n_hot + lru_idx;
            let prev_eid = layer.lru_owner_eid[lru_idx];
            if prev_eid >= 0
                && let Some(pc) = layer
                    .cold_expert_ids
                    .iter()
                    .position(|&id| id == prev_eid as usize)
            {
                layer.slot_map_host[prev_eid as usize] = -((pc as i32) + 1);
            }
            layer.lru_owner_eid[lru_idx] = eid as i32;
            layer.lru_last_tick[lru_idx] = current_tick;
            layer.slot_map_host[eid] = gpu_slot as i32;
            (layer.gpu.mut_ptrs(), gpu_slot as i32, gpu_slot as i32, true)
        } else {
            let ovf = self
                .ovf_gpu
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("EXL3 overflow bank missing"))?;
            (
                ovf.mut_ptrs(),
                ring_slot as i32,
                -((ring_slot as i32) + 1),
                false,
            )
        };
        let layer = &mut self.layers[local_layer];
        let slab_bytes = layer.layout.slab_bytes;
        let off = cidx * slab_bytes;
        let pin_bounce = (!layer.cold_slabs.is_pinned()).then(|| {
            HostMutPtr::from_mut_slice(
                &mut self.h_pin_bounce.as_mut_slice()[ring_off..ring_off + slab_bytes],
            )
        });
        let xfer = Exl3SlabTransferArgs {
            host_slab: HostMutPtr::from_mut_slice(
                &mut layer.cold_slabs.as_mut_slice()[off..off + slab_bytes],
            ),
            host_pin_bounce: pin_bounce,
            gpu_bounce: DeviceMutPtr::from_buf_offset(&self.d_gpu_bounce, ring_off),
            bank: bank_mut,
            sizes: layer.gpu.sizes(),
            slot: target_slot,
        }
        .to_desc();
        ops_exl3::stage_slab_h2d(&xfer, h2d)?;
        ops_mem::event_record(&self.ev_h2d_ring[ring_slot], h2d)?;
        Ok((ret_id, updated_map))
    }

    /// Drains the GPU-Doorbell seen ring (strictly when disarmed!) and advances zero-sync
    /// 2-phase async Strata Hot<->Cold VRAM swaps (plus zero-sync LRU fallback promotions).
    pub(super) fn drain_strata_and_promote(&mut self, stream: OnecatStream) -> Result<()> {
        if self.doorbell_armed {
            return Ok(());
        }
        // Complete any ready Phase-1 D2H batch without blocking `stream` or CPU.
        let _ = self.poll_complete_strata_swaps(stream)?;

        let st = self.doorbell.poll_status()?;
        if st.fault != 0 {
            warn!(
                rank = self.rank,
                fault = st.fault,
                fault_layer = st.fault_layer,
                fault_turn = st.fault_turn,
                "EXL3 GPU-doorbell reported a fault"
            );
        }
        if st.seen_round_seq != self.last_seen_round {
            let mut buf = [0i32; 144];
            let mut seq = self.last_seen_round.wrapping_add(1);
            let max_drain = 8u32;
            let mut drained = 0u32;
            while drained < max_drain {
                self.strata_round = self.strata_round.wrapping_add(1);
                let mut round_seen = 0usize;
                let mut round_hot = 0usize;
                for layer in &mut self.layers {
                    for v in &mut layer.ema_hits {
                        *v *= EXL3_STRATA_EMA_DECAY;
                    }
                    if let Ok((n_seen, n_hot)) =
                        self.doorbell
                            .copy_seen(seq, layer.global_layer_id as i32, &mut buf)
                    {
                        round_seen += n_seen;
                        round_hot += n_hot;
                        for &eid in &buf[..n_seen] {
                            if eid >= 0 && (eid as usize) < layer.ema_hits.len() {
                                layer.ema_hits[eid as usize] += 1.0;
                            }
                        }
                    }
                }
                if round_seen > 0 {
                    let ratio = (round_hot as f32) / (round_seen as f32);
                    self.hit_ema = self.hit_ema * 0.96 + ratio * 0.04;
                }
                drained += 1;
                if seq == st.seen_round_seq {
                    break;
                }
                seq = seq.wrapping_add(1);
            }
            self.last_seen_round = st.seen_round_seq;
        }

        if !self.strata_enabled
            || !self.pending_strata_swaps.is_empty()
            || self.strata_round == self.last_strata_eval_round
        {
            return Ok(());
        }
        self.last_strata_eval_round = self.strata_round;

        let cadence = resolve_strata_cadence(self.hit_ema);
        let max_ops = cadence.max_swaps_per_step.min(EXL3_STRATA_BATCH);
        let mut top_swaps: [(f32, usize, usize, usize); EXL3_STRATA_BATCH] =
            [(f32::NEG_INFINITY, 0, 0, 0); EXL3_STRATA_BATCH];
        let mut n_swaps = 0usize;
        let mut top_lrus: [(f32, usize, usize, usize); EXL3_STRATA_BATCH] =
            [(f32::NEG_INFINITY, 0, 0, 0); EXL3_STRATA_BATCH];
        let mut n_lrus = 0usize;
        for (li, layer) in self.layers.iter().enumerate() {
            if layer.n_hot == 0
                || layer.n_cold == 0
                || self.strata_round.saturating_sub(layer.last_swap_round) < cadence.min_gap_rounds
            {
                continue;
            }
            if let Some((hot_slot, cold_idx)) =
                find_best_strata_swap(layer, cadence.ratio_thresh, cadence.min_cold_heat)
            {
                let gain = layer.ema_hits[layer.cold_expert_ids[cold_idx]]
                    - layer.ema_hits[layer.hot_expert_ids[hot_slot]];
                insert_top_k(
                    &mut top_swaps,
                    &mut n_swaps,
                    max_ops,
                    (gain, li, hot_slot, cold_idx),
                );
            } else if layer.n_lru > 0 {
                let mut best_layer_lru: Option<(f32, usize, usize)> = None;
                for (cidx, &eid) in layer.cold_expert_ids.iter().enumerate() {
                    if layer.slot_map_host[eid] < 0 {
                        let score = layer.ema_hits[eid];
                        if score >= 1.5 && best_layer_lru.is_none_or(|(bs, _, _)| score > bs) {
                            best_layer_lru = Some((score, eid, cidx));
                        }
                    }
                }
                if let Some((score, eid, cidx)) = best_layer_lru {
                    insert_top_k(&mut top_lrus, &mut n_lrus, max_ops, (score, li, eid, cidx));
                }
            }
        }
        let mut swap_args = [(0usize, 0usize, 0usize); EXL3_STRATA_BATCH];
        for i in 0..n_swaps {
            swap_args[i] = (top_swaps[i].1, top_swaps[i].2, top_swaps[i].3);
        }
        let started = self.start_async_strata_batch(&swap_args[..n_swaps], stream)?;
        let lru_budget = max_ops.saturating_sub(started);
        for &(_, li, eid, cidx) in top_lrus[..n_lrus].iter().take(lru_budget) {
            let _ = self.promote_cold_into_lru(li, eid, cidx, stream)?;
            self.layers[li].last_swap_round = self.strata_round;
        }
        Ok(())
    }
}

/// Inserts a scored candidate into a small fixed-size descending top-K buffer (zero heap allocs).
fn insert_top_k<const K: usize>(
    buf: &mut [(f32, usize, usize, usize); K],
    len: &mut usize,
    cap: usize,
    item: (f32, usize, usize, usize),
) {
    let lim = cap.min(K);
    if lim == 0 {
        return;
    }
    let mut pos = *len;
    if pos < lim {
        *len += 1;
    } else if item.0 <= buf[lim - 1].0 {
        return;
    } else {
        pos = lim - 1;
    }
    while pos > 0 && item.0 > buf[pos - 1].0 {
        buf[pos] = buf[pos - 1];
        pos -= 1;
    }
    buf[pos] = item;
}

/// Finds the highest-gain `(hot_slot, cold_idx)` swap pair in `layer`.
fn find_best_strata_swap(
    layer: &super::exl3_bank::Exl3LayerBank,
    ratio_thresh: f32,
    min_cold_heat: f32,
) -> Option<(usize, usize)> {
    let (cold_idx, cold_heat) = layer
        .cold_expert_ids
        .iter()
        .enumerate()
        .map(|(i, &eid)| (i, layer.ema_hits[eid]))
        .filter(|&(_, h)| h >= min_cold_heat)
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let (hot_slot, hot_heat) = layer
        .hot_expert_ids
        .iter()
        .enumerate()
        .map(|(i, &eid)| (i, layer.ema_hits[eid]))
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    (cold_heat > hot_heat * ratio_thresh + 0.4).then_some((hot_slot, cold_idx))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strata_cadence_throttles_as_hot_hit_ema_rises() {
        let cold_domain = resolve_strata_cadence(0.75);
        let warming = resolve_strata_cadence(0.89);
        let steady = resolve_strata_cadence(0.93);
        assert!(cold_domain.min_gap_rounds < warming.min_gap_rounds);
        assert!(warming.min_gap_rounds < steady.min_gap_rounds);
        assert!(cold_domain.max_swaps_per_step >= warming.max_swaps_per_step);
        assert!(warming.max_swaps_per_step >= steady.max_swaps_per_step);
        assert!(cold_domain.ratio_thresh < steady.ratio_thresh);
    }

    #[test]
    fn build_decode_tiles_groups_up_to_four_routes_per_slot() {
        let slots = [5, 2, 5, 5, 5, 5, 2];
        let mut pairs = Vec::new();
        let mut ts = [0i32; 8];
        let mut tm = [0i32; 8];
        let mut tr = [0i32; 32];
        let (nt, max_m) = build_decode_tiles_into(&slots, &mut pairs, &mut ts, &mut tm, &mut tr);
        assert_eq!(&ts[..nt], &[2, 5, 5]);
        assert_eq!(&tm[..nt], &[2, 4, 1]);
        assert_eq!(max_m, 4);
        assert_eq!(nt * 4, 12);
    }

    #[test]
    fn yoco_tail_trim_triggers_only_on_final_layer_tail_indices() {
        assert_eq!(yoco_tail_start(2048, false, Some(&[2047])), 0);
        assert_eq!(yoco_tail_start(256, true, Some(&[255])), 0);
        assert_eq!(yoco_tail_start(2048, true, None), 0);
        assert_eq!(yoco_tail_start(2048, true, Some(&[100, 2047])), 0);
        assert_eq!(yoco_tail_start(2048, true, Some(&[1536, 2047])), 1536);
    }

    #[test]
    fn insert_top_k_keeps_highest_scored_items_descending() {
        let mut buf = [(f32::NEG_INFINITY, 0, 0, 0); 4];
        let mut len = 0;
        for (i, s) in [1.0, 5.0, 3.0, 9.0, 2.0, 7.0].into_iter().enumerate() {
            insert_top_k(&mut buf, &mut len, 3, (s, i, 0, 0));
        }
        assert_eq!(len, 3);
        assert_eq!([buf[0].0, buf[1].0, buf[2].0], [9.0, 7.0, 5.0]);
    }
}
