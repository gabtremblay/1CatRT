// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — EXL3 Strata Adaptive Hot/Cold VRAM Swapper, Prefill Pre-Warming,
// and Dual-Lane Async 9-Slot LRU Staging.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe_exl3::{self as ops_exl3, Exl3CpuJobArgs, Exl3SlabTransferArgs};
use onecat_ops::{DeviceMutPtr, HostMutPtr, HostPtr, OnecatStream};
use tracing::warn;

use super::exl3_bank::{EXL3_H2D_RING_SLOTS, EXL3_YOCO_TAIL_ROWS, Exl3TieredBank};

/// Packs grouped GPU routes into up-to-4-token tiles for `decode_grouped_forward`.
pub(super) fn build_decode_tiles(route_slots: &[i32]) -> (Vec<i32>, Vec<i32>, Vec<i32>, i32) {
    let mut pairs: Vec<(i32, i32)> = route_slots
        .iter()
        .enumerate()
        .map(|(r_idx, &slot)| (slot, r_idx as i32))
        .collect();
    pairs.sort_unstable_by_key(|&(slot, r_idx)| (slot, r_idx));

    let mut tile_slot = Vec::with_capacity(pairs.len());
    let mut tile_m = Vec::with_capacity(pairs.len());
    let mut tile_routes = Vec::with_capacity(pairs.len() * 4);
    let mut max_m = 1i32;

    let mut i = 0usize;
    while i < pairs.len() {
        let slot = pairs[i].0;
        let mut end = i + 1;
        while end < pairs.len() && pairs[end].0 == slot {
            end += 1;
        }
        for chunk in pairs[i..end].chunks(4) {
            let m = chunk.len() as i32;
            max_m = max_m.max(m);
            tile_slot.push(slot);
            tile_m.push(m);
            for j in 0..4 {
                tile_routes.push(chunk.get(j).map_or(0, |&(_, r)| r));
            }
        }
        i = end;
    }
    (tile_slot, tile_m, tile_routes, max_m)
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
    if !is_final_layer || n <= EXL3_YOCO_TAIL_ROWS {
        return 0;
    }
    let Some(indices) = logit_token_indices else {
        return 0;
    };
    if indices.is_empty() {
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

/// Self-throttling Strata swap parameters chosen from the live hot-hit EMA.
#[derive(Debug, Copy, Clone, PartialEq)]
pub(super) struct StrataCadence {
    pub(super) min_gap_rounds: u64,
    pub(super) max_swaps_per_step: usize,
    pub(super) ratio_thresh: f32,
    pub(super) min_cold_heat: f32,
}

/// Computes self-throttling Strata swap cadence from the rolling hot-hit rate EMA.
/// Adapts aggressively on domain shift (`hit_ema < 0.87`) and goes nearly silent once
/// warm (`hit_ema >= 0.91`), matching ReVolta Stage 2 Hybrid Strata behavior.
#[inline]
pub(super) fn resolve_strata_cadence(hit_ema: f32) -> StrataCadence {
    if hit_ema < 0.87 {
        StrataCadence {
            min_gap_rounds: 6,
            max_swaps_per_step: 4,
            ratio_thresh: 1.35,
            min_cold_heat: 1.5,
        }
    } else if hit_ema < 0.91 {
        StrataCadence {
            min_gap_rounds: 16,
            max_swaps_per_step: 2,
            ratio_thresh: 1.60,
            min_cold_heat: 2.0,
        }
    } else {
        StrataCadence {
            min_gap_rounds: 48,
            max_swaps_per_step: 1,
            ratio_thresh: 2.20,
            min_cold_heat: 2.5,
        }
    }
}

impl Exl3TieredBank {
    /// Promotes cold expert `eid` (at `cold_idx`) into a layer's LRU slot via `stage_slab_h2d`.
    pub(super) fn promote_cold_into_lru(
        &mut self,
        local_layer: usize,
        eid: usize,
        cold_idx: usize,
        stream: OnecatStream,
    ) -> Result<Option<i32>> {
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
            gpu_bounce: DeviceMutPtr::from_buf(&self.d_gpu_bounce),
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
        layer
            .d_slot_map
            .copy_from_host_slice(&layer.slot_map_host, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(Some(gpu_slot as i32))
    }

    /// Performs an in-place Hot VRAM <-> Cold RAM swap for `(hot_slot, cold_idx)` on `local_layer`
    /// using `pack_slab_d2h` + `stage_slab_h2d`. Caller MUST guarantee `doorbell_armed == false`
    /// and no CPU cold job is in flight on `self.cpu_pool`.
    pub(super) fn swap_vram_cold_inplace(
        &mut self,
        local_layer: usize,
        hot_slot: usize,
        cold_idx: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        if self.doorbell_armed {
            return Ok(false);
        }
        let layer = &mut self.layers[local_layer];
        if hot_slot >= layer.n_hot || cold_idx >= layer.n_cold {
            return Ok(false);
        }
        let hot_eid = layer.hot_expert_ids[hot_slot];
        let cold_eid = layer.cold_expert_ids[cold_idx];
        if hot_eid == cold_eid {
            return Ok(false);
        }

        // If `cold_eid` is currently resident in an LRU slot, invalidate that LRU entry so
        // `slot_map_host[cold_eid]` maps uniquely to `hot_slot`.
        let cur_cold_slot = layer.slot_map_host[cold_eid];
        if cur_cold_slot >= layer.n_hot as i32 {
            let lru_idx = (cur_cold_slot as usize) - layer.n_hot;
            if lru_idx < layer.n_lru && layer.lru_owner_eid[lru_idx] == cold_eid as i32 {
                layer.lru_owner_eid[lru_idx] = -1;
                layer.lru_last_tick[lru_idx] = 0;
            }
        }

        let slab_bytes = layer.layout.slab_bytes;
        let bank_mut = layer.gpu.mut_ptrs();
        let bank_sizes = layer.gpu.sizes();

        // 1. Pack evicted Hot VRAM slot -> pinned `h_swap_d2h` via `d_gpu_bounce[0]`.
        //    No intermediate `stream_sync` needed before step 2: both run in order on `stream`
        //    and touch disjoint host buffers (`h_swap_d2h` vs `cold_slabs`/`h_pin_bounce`).
        let d2h_xfer = Exl3SlabTransferArgs {
            host_slab: HostMutPtr::from_mut_slice(
                &mut self.h_swap_d2h.as_mut_slice()[..slab_bytes],
            ),
            host_pin_bounce: None,
            gpu_bounce: DeviceMutPtr::from_buf(&self.d_gpu_bounce),
            bank: bank_mut,
            sizes: bank_sizes,
            slot: hot_slot as i32,
        }
        .to_desc();
        ops_exl3::pack_slab_d2h(&d2h_xfer, stream)?;

        // 2. Stage promoted Cold RAM slab -> Hot VRAM `hot_slot` via `d_gpu_bounce[0]`.
        let off = cold_idx * slab_bytes;
        let is_pinned = layer.cold_slabs.is_pinned();
        let pin_bounce = if is_pinned {
            None
        } else {
            Some(HostMutPtr::from_mut_slice(
                &mut self.h_pin_bounce.as_mut_slice()[..slab_bytes],
            ))
        };
        let h2d_xfer = Exl3SlabTransferArgs {
            host_slab: HostMutPtr::from_mut_slice(
                &mut layer.cold_slabs.as_mut_slice()[off..off + slab_bytes],
            ),
            host_pin_bounce: pin_bounce,
            gpu_bounce: DeviceMutPtr::from_buf(&self.d_gpu_bounce),
            bank: bank_mut,
            sizes: bank_sizes,
            slot: hot_slot as i32,
        }
        .to_desc();
        ops_exl3::stage_slab_h2d(&h2d_xfer, stream)?;
        ops_mem::stream_sync(stream)?;

        // 3. Overwrite Cold RAM slot in-place with evicted Hot slab (CPU pool reads same address).
        layer.cold_slabs.as_mut_slice()[off..off + slab_bytes]
            .copy_from_slice(&self.h_swap_d2h.as_slice()[..slab_bytes]);

        // 4. Update bidirectional slot tables and upload `d_slot_map`.
        layer.hot_expert_ids[hot_slot] = cold_eid;
        layer.cold_expert_ids[cold_idx] = hot_eid;
        layer.slot_map_host[cold_eid] = hot_slot as i32;
        layer.slot_map_host[hot_eid] = -((cold_idx as i32) + 1);
        layer
            .d_slot_map
            .copy_from_host_slice(&layer.slot_map_host, stream)?;
        ops_mem::stream_sync(stream)?;
        self.total_strata_swaps = self.total_strata_swaps.saturating_add(1);
        Ok(true)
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
    /// e.g. DSpark K=3..5 verify and C=4..8 decode) so Strata adapts without Doorbell active.
    pub(super) fn record_dual_lane_hits(
        &mut self,
        local_layer: usize,
        route_eids: &[i32],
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
        let layer = &mut self.layers[local_layer];
        for v in &mut layer.ema_hits {
            *v *= EXL3_STRATA_EMA_DECAY;
        }
        for &eid in route_eids {
            if eid >= 0 && (eid as usize) < layer.ema_hits.len() {
                layer.ema_hits[eid as usize] += 1.0;
            }
        }
    }

    /// Stages one Dual-Lane cold expert `(eid, cidx)` asynchronously on `h2d_stream` using ring
    /// buffer slot `ring_slot` (`0..EXL3_H2D_RING_SLOTS`):
    /// - Prefers a free or non-active LRU slot (`n_hot..n_hot+n_lru`, never evicting an LRU slot
    ///   with `lru_last_tick == current_tick` that `hot_slots` is reading on `stream`!).
    /// - Falls back to `ovf_gpu` slot `ring_slot` (encoded as `-(ring_slot + 1)`) if all LRU
    ///   slots are busy in the current step.
    ///
    /// Returns `(gpu_slot_id, updated_slot_map)` where `gpu_slot_id >= 0` is an LRU slot and
    /// `gpu_slot_id < 0` is an overflow slot.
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
        let layer = &mut self.layers[local_layer];
        let slab_bytes = layer.layout.slab_bytes;
        let off = cidx * slab_bytes;
        let is_pinned = layer.cold_slabs.is_pinned();
        let pin_bounce = if is_pinned {
            None
        } else {
            Some(HostMutPtr::from_mut_slice(
                &mut self.h_pin_bounce.as_mut_slice()[ring_off..ring_off + slab_bytes],
            ))
        };

        if let Some(lru_idx) = layer.pick_lru_victim(current_tick) {
            let gpu_slot = layer.n_hot + lru_idx;
            let prev_eid = layer.lru_owner_eid[lru_idx];
            if prev_eid >= 0 {
                let prev_u = prev_eid as usize;
                if let Some(prev_cidx) = layer.cold_expert_ids.iter().position(|&id| id == prev_u) {
                    layer.slot_map_host[prev_u] = -((prev_cidx as i32) + 1);
                }
            }
            let bank_mut = layer.gpu.mut_ptrs();
            let bank_sizes = layer.gpu.sizes();
            let slab_slice = &mut layer.cold_slabs.as_mut_slice()[off..off + slab_bytes];
            let xfer = Exl3SlabTransferArgs {
                host_slab: HostMutPtr::from_mut_slice(slab_slice),
                host_pin_bounce: pin_bounce,
                gpu_bounce: DeviceMutPtr::from_buf_offset(&self.d_gpu_bounce, ring_off),
                bank: bank_mut,
                sizes: bank_sizes,
                slot: gpu_slot as i32,
            }
            .to_desc();
            ops_exl3::stage_slab_h2d(&xfer, h2d)?;
            ops_mem::event_record(&self.ev_h2d_ring[ring_slot], h2d)?;

            layer.lru_owner_eid[lru_idx] = eid as i32;
            layer.lru_last_tick[lru_idx] = current_tick;
            layer.slot_map_host[eid] = gpu_slot as i32;
            return Ok((gpu_slot as i32, true));
        }

        // Fallback: stage into transient `ovf_gpu` slot `ring_slot` (negative slot ID).
        let ovf = self
            .ovf_gpu
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("EXL3 overflow bank missing"))?;
        let bank_sizes = layer.gpu.sizes();
        let slab_slice = &mut layer.cold_slabs.as_mut_slice()[off..off + slab_bytes];
        let xfer = Exl3SlabTransferArgs {
            host_slab: HostMutPtr::from_mut_slice(slab_slice),
            host_pin_bounce: pin_bounce,
            gpu_bounce: DeviceMutPtr::from_buf_offset(&self.d_gpu_bounce, ring_off),
            bank: ovf.mut_ptrs(),
            sizes: bank_sizes,
            slot: ring_slot as i32,
        }
        .to_desc();
        ops_exl3::stage_slab_h2d(&xfer, h2d)?;
        ops_mem::event_record(&self.ev_h2d_ring[ring_slot], h2d)?;
        Ok((-((ring_slot as i32) + 1), false))
    }

    /// Drains the GPU-Doorbell seen ring (strictly when disarmed!) and applies self-throttling
    /// Strata Hot<->Cold VRAM swaps (plus LRU fallback promotions).
    pub(super) fn drain_strata_and_promote(&mut self, stream: OnecatStream) -> Result<()> {
        if self.doorbell_armed {
            return Ok(());
        }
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

        if !self.strata_enabled || self.strata_round == self.last_strata_eval_round {
            return Ok(());
        }
        self.last_strata_eval_round = self.strata_round;

        let cadence = resolve_strata_cadence(self.hit_ema);
        let mut swaps: Vec<(f32, usize, usize, usize)> = Vec::new();
        let mut lru_promos: Vec<(f32, usize, usize, usize)> = Vec::new();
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
                let cold_eid = layer.cold_expert_ids[cold_idx];
                let hot_eid = layer.hot_expert_ids[hot_slot];
                let gain = layer.ema_hits[cold_eid] - layer.ema_hits[hot_eid];
                swaps.push((gain, li, hot_slot, cold_idx));
            } else if layer.n_lru > 0 {
                let mut best_lru: Option<(f32, usize, usize)> = None;
                for (cidx, &eid) in layer.cold_expert_ids.iter().enumerate() {
                    if layer.slot_map_host[eid] < 0 {
                        let score = layer.ema_hits[eid];
                        if score >= 1.5 && best_lru.is_none_or(|(bs, _, _)| score > bs) {
                            best_lru = Some((score, eid, cidx));
                        }
                    }
                }
                if let Some((score, eid, cidx)) = best_lru {
                    lru_promos.push((score, li, eid, cidx));
                }
            }
        }
        swaps.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut did_swap = 0usize;
        for (_, li, hot_slot, cold_idx) in swaps.into_iter().take(cadence.max_swaps_per_step) {
            if self.swap_vram_cold_inplace(li, hot_slot, cold_idx, stream)? {
                self.layers[li].last_swap_round = self.strata_round;
                did_swap += 1;
            }
        }
        if did_swap < cadence.max_swaps_per_step {
            lru_promos.sort_by(|a, b| b.0.total_cmp(&a.0));
            let rem = cadence.max_swaps_per_step - did_swap;
            for (_, li, eid, cidx) in lru_promos.into_iter().take(rem) {
                let _ = self.promote_cold_into_lru(li, eid, cidx, stream)?;
                self.layers[li].last_swap_round = self.strata_round;
            }
        }
        Ok(())
    }
}

/// Finds the highest-gain `(hot_slot, cold_idx)` swap pair in `layer` if the hottest cold
/// expert beats the coldest hot VRAM slot by `ratio_thresh` and meets `min_cold_heat`.
fn find_best_strata_swap(
    layer: &super::exl3_bank::Exl3LayerBank,
    ratio_thresh: f32,
    min_cold_heat: f32,
) -> Option<(usize, usize)> {
    if layer.n_hot == 0 || layer.n_cold == 0 {
        return None;
    }
    let mut best_cold: Option<(f32, usize)> = None;
    for (cidx, &eid) in layer.cold_expert_ids.iter().enumerate() {
        let h = layer.ema_hits[eid];
        if h >= min_cold_heat && best_cold.is_none_or(|(bh, _)| h > bh) {
            best_cold = Some((h, cidx));
        }
    }
    let (cold_heat, cold_idx) = best_cold?;

    let mut coldest_hot: Option<(f32, usize)> = None;
    for (hslot, &eid) in layer.hot_expert_ids.iter().enumerate() {
        let h = layer.ema_hits[eid];
        if coldest_hot.is_none_or(|(ch, _)| h < ch) {
            coldest_hot = Some((h, hslot));
        }
    }
    let (hot_heat, hot_slot) = coldest_hot?;
    if cold_heat > hot_heat * ratio_thresh + 0.4 {
        Some((hot_slot, cold_idx))
    } else {
        None
    }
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
        let (ts, tm, tr, max_m) = build_decode_tiles(&slots);
        assert_eq!(ts, vec![2, 5, 5]);
        assert_eq!(tm, vec![2, 4, 1]);
        assert_eq!(max_m, 4);
        assert_eq!(tr.len(), 12);
    }

    #[test]
    fn yoco_tail_trim_triggers_only_on_final_layer_tail_indices() {
        assert_eq!(yoco_tail_start(2048, false, Some(&[2047])), 0);
        assert_eq!(yoco_tail_start(256, true, Some(&[255])), 0);
        assert_eq!(yoco_tail_start(2048, true, None), 0);
        assert_eq!(yoco_tail_start(2048, true, Some(&[100, 2047])), 0);
        assert_eq!(yoco_tail_start(2048, true, Some(&[1536, 2047])), 1536);
    }
}
