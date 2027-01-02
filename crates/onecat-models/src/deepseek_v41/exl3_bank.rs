// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Per-Rank Tiered EXL3 Expert Bank (Hot VRAM + LRU=9 + Shared Overflow
// + Pinned/Cold Host RAM + Per-Rank AVX-512 CPU Pool + Zero-Sync GPU-Doorbell + Strata).

use std::path::Path;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe_exl3::{
    Exl3BankMutPtrs, Exl3BankPtrs, Exl3CpuIsa, Exl3CpuLayerArgs, Exl3CpuPool, Exl3Doorbell,
    Exl3DoorbellColdLayerArgs, Exl3DoorbellGpuShare, Exl3LayerGeometry,
};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, HostPtr, OnecatStream, PinnedBuf, Session,
    Stream, device_free_vram,
};
use onecat_weights::{Exl3SlabLayout, h128_tp_bounds};
use tracing::info;

use super::types::DSV41_SWIGLU_LIMIT;

pub(super) const EXL3_LRU_SLOTS: usize = 9;
pub(super) const EXL3_OVF_SLOTS: usize = 9;
pub(super) const EXL3_H2D_RING_SLOTS: usize = 9;
pub(super) const EXL3_STRATA_BATCH: usize = 4;
pub(super) const EXL3_DOORBELL_DEFAULT_MAX_TOKENS: i32 = 3;
pub(super) const EXL3_DUAL_LANE_MAX_TOKENS: i32 = 24;
pub(super) const EXL3_PREFILL_CHUNK_ROWS: usize = 512;
pub(super) const EXL3_YOCO_TAIL_ROWS: usize = 512;
pub(super) const EXL3_DOORBELL_SPIN_US: i64 = 2500;
pub(super) const EXL3_DOORBELL_TIMEOUT_MS: i32 = 4000;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

fn parse_exl3_cpu_isa_env() -> Result<Exl3CpuIsa> {
    match std::env::var("ONECAT_EXL3_CPU_ISA") {
        Err(_) => Ok(Exl3CpuIsa::Auto),
        Ok(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Exl3CpuIsa::Auto),
            "avx512" | "avx512_bf16" | "avx-512" => Ok(Exl3CpuIsa::Avx512Bf16),
            "avx2" | "avx2_fma" | "avx-2" => Ok(Exl3CpuIsa::Avx2Fma),
            "scalar" => Ok(Exl3CpuIsa::Scalar),
            other => {
                bail!("invalid ONECAT_EXL3_CPU_ISA='{other}' (expected auto|avx512|avx2|scalar)")
            }
        },
    }
}

pub(super) fn parse_exl3_doorbell_gpu_share_str(raw: &str) -> Result<Exl3DoorbellGpuShare> {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "" | "learn" | "auto" => Ok(Exl3DoorbellGpuShare::Learn),
        "0" | "off" | "false" | "none" => Ok(Exl3DoorbellGpuShare::Off),
        _ => {
            let trimmed = s.strip_suffix('%').unwrap_or(&s);
            let pct = trimmed.parse::<i32>().map_err(|_| {
                anyhow::anyhow!(
                    "invalid ONECAT_EXL3_DOORBELL_GPU_SHARE='{raw}' (expected learn|off|0..=100)"
                )
            })?;
            if !(0..=100).contains(&pct) {
                bail!("invalid ONECAT_EXL3_DOORBELL_GPU_SHARE='{raw}' (expected 0..=100)");
            }
            if pct == 0 {
                Ok(Exl3DoorbellGpuShare::Off)
            } else {
                Ok(Exl3DoorbellGpuShare::Fixed(pct))
            }
        }
    }
}

fn parse_exl3_doorbell_gpu_share_env() -> Result<Exl3DoorbellGpuShare> {
    match std::env::var("ONECAT_EXL3_DOORBELL_GPU_SHARE") {
        Err(_) => Ok(Exl3DoorbellGpuShare::Learn),
        Ok(raw) => parse_exl3_doorbell_gpu_share_str(&raw),
    }
}

/// Parses a Linux sysfs CPU list (e.g. `"0-5,24-29"` or `"0,24"`) into sorted CPU IDs.
fn parse_cpu_list(s: &str) -> Vec<i32> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((a, b)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (a.trim().parse::<i32>(), b.trim().parse::<i32>()) {
                for c in lo..=hi {
                    out.push(c);
                }
            }
        } else if let Ok(c) = part.parse::<i32>() {
            out.push(c);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Discovers physical (non-SMT-sibling) cores grouped by shared L3 cache (CCD on AMD EPYC/Ryzen).
/// Returns `None` if sysfs topology is unavailable or empty.
fn discover_ccd_physical_cores(n_cpus: usize) -> Option<Vec<Vec<i32>>> {
    use std::collections::BTreeMap;

    let mut ccd_groups: BTreeMap<Vec<i32>, Vec<i32>> = BTreeMap::new();
    for c in 0..n_cpus {
        let sib_path = format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list");
        let sib_txt = std::fs::read_to_string(&sib_path).ok()?;
        let sibs = parse_cpu_list(&sib_txt);
        // Keep only the primary logical CPU of each physical core to avoid SMT contention.
        if sibs.first().copied() != Some(c as i32) {
            continue;
        }
        let l3_path = format!("/sys/devices/system/cpu/cpu{c}/cache/index3/shared_cpu_list");
        let l3_key = std::fs::read_to_string(&l3_path)
            .ok()
            .map(|t| parse_cpu_list(&t))
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec![0]);
        ccd_groups.entry(l3_key).or_default().push(c as i32);
    }

    let mut groups: Vec<Vec<i32>> = ccd_groups.into_values().filter(|g| !g.is_empty()).collect();
    groups.sort_by_key(|g| g[0]);
    if groups.is_empty() {
        None
    } else {
        Some(groups)
    }
}

/// Computes core affinity `(num_threads, decode_threads, cpu_ids)` for `rank`,
/// using CCD-grouped physical cores when available (e.g., 4× 6-core CCDs on EPYC 7413 Milan)
/// while preserving the exact 8C/16T Zen 4 layout when `tp_size == 4 && n_cpus == 16`.
pub(super) fn resolve_cpu_pinning_with_topology(
    rank: usize,
    tp_size: usize,
    n_cpus: usize,
    ccds: Option<&[Vec<i32>]>,
) -> (usize, usize, Vec<i32>) {
    let env_th = std::env::var("ONECAT_EXL3_CPU_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok());
    let pin_enabled = std::env::var("ONECAT_EXL3_CPU_PIN")
        .ok()
        .is_none_or(|v| !matches!(v.trim(), "0" | "false" | "off"));

    let (n_th, default_dec_th, cpu_ids) = if let Some(th) = env_th {
        (th.max(1), th.max(1), Vec::new())
    } else if tp_size == 4 && n_cpus == 16 {
        let r = rank % 4;
        let asym31 = std::env::var("ONECAT_EXL3_CPU_LAYOUT")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("asym31"));
        if asym31 {
            let ids = if pin_enabled {
                match r {
                    0 => vec![0, 1, 2, 8, 9, 10],
                    1 => vec![3, 4, 5, 11, 12, 13],
                    2 => vec![6, 14],
                    _ => vec![7, 15],
                }
            } else {
                Vec::new()
            };
            let n_rank = if r < 2 { 6 } else { 2 };
            (n_rank, n_rank, ids)
        } else {
            let ids = if pin_enabled {
                match r {
                    0 => vec![0, 1, 8, 9],
                    1 => vec![2, 3, 10, 11],
                    2 => vec![4, 5, 12, 13],
                    _ => vec![6, 7, 14, 15],
                }
            } else {
                Vec::new()
            };
            (4, if r < 2 { 4 } else { 2 }, ids)
        }
    } else if tp_size > 1 && n_cpus >= tp_size * 8 {
        // High-core-count host (e.g., 16C/32T, 24C/48T EPYC 7413, 32C/64T+):
        // Pin each TP rank to dedicated physical cores inside a single L3/CCD whenever possible
        // to eliminate cross-CCD spin-barrier traffic and SMT port contention.
        const MAX_DEFAULT_CORES_PER_RANK: usize = 8;
        let selected: Vec<i32> = if let Some(groups) = ccds
            && groups.iter().map(|g| g.len()).sum::<usize>() >= tp_size * 4
        {
            if groups.len() >= tp_size {
                let g = &groups[rank % groups.len()];
                let take = g.len().min(MAX_DEFAULT_CORES_PER_RANK);
                g[..take].to_vec()
            } else {
                let flat: Vec<i32> = groups.iter().flatten().copied().collect();
                let per = (flat.len() / tp_size).clamp(1, MAX_DEFAULT_CORES_PER_RANK);
                let start = (rank % tp_size) * per;
                flat[start..(start + per).min(flat.len())].to_vec()
            }
        } else {
            let phys_total = n_cpus / 2;
            let per = (phys_total / tp_size).clamp(1, MAX_DEFAULT_CORES_PER_RANK);
            let start = (rank % tp_size) * per;
            (start..(start + per).min(phys_total))
                .map(|c| c as i32)
                .collect()
        };
        let n_rank = selected.len().max(1);
        let ids = if pin_enabled { selected } else { Vec::new() };
        (n_rank, n_rank, ids)
    } else if tp_size > 1 {
        let per = (n_cpus / tp_size).max(1);
        let ids = if pin_enabled {
            (rank * per..((rank + 1) * per).min(n_cpus))
                .map(|c| c as i32)
                .collect()
        } else {
            Vec::new()
        };
        (per, per, ids)
    } else {
        let n = n_cpus.clamp(1, 8);
        let ids = if pin_enabled {
            (0..n).map(|c| c as i32).collect()
        } else {
            Vec::new()
        };
        (n, n, ids)
    };

    let decode_th = env_usize("ONECAT_EXL3_CPU_DECODE_THREADS", default_dec_th).clamp(1, n_th);
    (n_th, decode_th, cpu_ids)
}

/// Computes core affinity `(num_threads, decode_threads, cpu_ids)` for `rank`.
pub(super) fn resolve_zen4_cpu_pinning(
    rank: usize,
    tp_size: usize,
    n_cpus: usize,
) -> (usize, usize, Vec<i32>) {
    let ccds = if tp_size > 1 && n_cpus >= tp_size * 8 {
        discover_ccd_physical_cores(n_cpus)
    } else {
        None
    };
    resolve_cpu_pinning_with_topology(rank, tp_size, n_cpus, ccds.as_deref())
}

pub(super) enum Exl3HostSlabs {
    Pinned(PinnedBuf<u8>),
    Pageable(Vec<u8>),
}

impl Exl3HostSlabs {
    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Pinned(b) => b.as_slice(),
            Self::Pageable(v) => v.as_slice(),
        }
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Pinned(b) => b.as_mut_slice(),
            Self::Pageable(v) => v.as_mut_slice(),
        }
    }

    #[inline]
    pub(super) fn is_pinned(&self) -> bool {
        matches!(self, Self::Pinned(_))
    }
}

pub(super) struct Exl3SlotPtrs {
    pub(super) w1_tr: DevicePtr,
    pub(super) w3_tr: DevicePtr,
    pub(super) w2_tr: DevicePtr,
    pub(super) w13_suh: DevicePtr,
    pub(super) w13_svh: DevicePtr,
    pub(super) w2_suh: DevicePtr,
    pub(super) w2_svh: DevicePtr,
}

/// Single contiguous 256B-aligned GPU allocation holding all 6 EXL3 tensor arrays for `n_slots`
/// experts. Packing all 6 arrays into one `DeviceBuffer` cuts 240 CUDA allocations to 40 and
/// eliminates ~160–200 MiB/GPU of small-buffer rounding fragmentation.
pub(super) struct Exl3GpuSlotBank {
    buf: DeviceBuffer,
    offs: [usize; 6],
    pub(super) layout: Exl3SlabLayout,
}

impl Exl3GpuSlotBank {
    #[inline]
    pub(super) fn compute_offsets(layout: &Exl3SlabLayout, n_slots: usize) -> ([usize; 6], usize) {
        let align256 = |x: usize| (x + 255) & !255;
        let off0 = 0usize;
        let off1 = align256(off0 + n_slots * layout.b0);
        let off2 = align256(off1 + n_slots * layout.b1);
        let off3 = align256(off2 + n_slots * layout.b2);
        let off4 = align256(off3 + n_slots * layout.b3);
        let off5 = align256(off4 + n_slots * layout.b4);
        let total = align256(off5 + n_slots * layout.b5).max(256);
        ([off0, off1, off2, off3, off4, off5], total)
    }

    #[inline]
    pub(super) fn total_bytes(layout: &Exl3SlabLayout, n_slots: usize) -> usize {
        Self::compute_offsets(layout, n_slots).1
    }

    pub(super) fn alloc(sess: &Session, layout: Exl3SlabLayout, n_slots: usize) -> Result<Self> {
        let (offs, total) = Self::compute_offsets(&layout, n_slots);
        Ok(Self {
            buf: sess.alloc_buffer(total)?,
            offs,
            layout,
        })
    }

    #[inline]
    pub(super) fn ptrs(&self) -> Exl3BankPtrs {
        Exl3BankPtrs {
            w13_trellis: DevicePtr::from_buf_offset(&self.buf, self.offs[0]),
            w13_suh_fp16: DevicePtr::from_buf_offset(&self.buf, self.offs[2]),
            w13_svh_fp16: DevicePtr::from_buf_offset(&self.buf, self.offs[3]),
            w2_trellis: DevicePtr::from_buf_offset(&self.buf, self.offs[1]),
            w2_suh_fp16: DevicePtr::from_buf_offset(&self.buf, self.offs[4]),
            w2_svh_fp16: DevicePtr::from_buf_offset(&self.buf, self.offs[5]),
        }
    }

    #[inline]
    pub(super) fn mut_ptrs(&self) -> Exl3BankMutPtrs {
        Exl3BankMutPtrs {
            w13_trellis: DeviceMutPtr::from_buf_offset(&self.buf, self.offs[0]),
            w2_trellis: DeviceMutPtr::from_buf_offset(&self.buf, self.offs[1]),
            w13_suh: DeviceMutPtr::from_buf_offset(&self.buf, self.offs[2]),
            w13_svh: DeviceMutPtr::from_buf_offset(&self.buf, self.offs[3]),
            w2_suh: DeviceMutPtr::from_buf_offset(&self.buf, self.offs[4]),
            w2_svh: DeviceMutPtr::from_buf_offset(&self.buf, self.offs[5]),
        }
    }

    #[inline]
    pub(super) fn slot_ptrs(&self, slot: usize) -> Exl3SlotPtrs {
        let l = &self.layout;
        let w13_off = self.offs[0] + slot * l.b0;
        Exl3SlotPtrs {
            w1_tr: DevicePtr::from_buf_offset(&self.buf, w13_off),
            w3_tr: DevicePtr::from_buf_offset(&self.buf, w13_off + l.b0 / 2),
            w2_tr: DevicePtr::from_buf_offset(&self.buf, self.offs[1] + slot * l.b1),
            w13_suh: DevicePtr::from_buf_offset(&self.buf, self.offs[2] + slot * l.b2),
            w13_svh: DevicePtr::from_buf_offset(&self.buf, self.offs[3] + slot * l.b3),
            w2_suh: DevicePtr::from_buf_offset(&self.buf, self.offs[4] + slot * l.b4),
            w2_svh: DevicePtr::from_buf_offset(&self.buf, self.offs[5] + slot * l.b5),
        }
    }

    #[inline]
    pub(super) fn sizes(&self) -> [usize; 6] {
        [
            self.layout.b0,
            self.layout.b1,
            self.layout.b2,
            self.layout.b3,
            self.layout.b4,
            self.layout.b5,
        ]
    }
}

pub(super) struct Exl3LayerBank {
    pub(super) global_layer_id: usize,
    pub(super) layout: Exl3SlabLayout,
    pub(super) geom: Exl3LayerGeometry,
    pub(super) n_hot: usize,
    pub(super) n_lru: usize,
    pub(super) n_cold: usize,
    pub(super) gpu: Exl3GpuSlotBank,
    pub(super) slot_map_host: Vec<i32>,
    pub(super) lru_owner_eid: Vec<i32>,
    pub(super) lru_last_tick: Vec<u64>,
    pub(super) hot_expert_ids: Vec<usize>,
    pub(super) cold_slabs: Exl3HostSlabs,
    pub(super) cold_expert_ids: Vec<usize>,
    pub(super) ema_hits: Vec<f32>,
    pub(super) last_swap_round: u64,
    pub(super) last_lru_promote_round: u64,
}

impl Exl3LayerBank {
    #[inline]
    pub(super) fn offsets(&self) -> [usize; 6] {
        [
            self.layout.off0,
            self.layout.off1,
            self.layout.off2,
            self.layout.off3,
            self.layout.off4,
            self.layout.off5,
        ]
    }

    /// Selects the least-recently-used LRU slot (`0..n_lru`) whose `lru_last_tick != active_tick`
    /// so an in-flight GPU hot batch reading an LRU slot is never overwritten concurrently.
    pub(super) fn pick_lru_victim(&self, active_tick: u64) -> Option<usize> {
        if self.n_lru == 0 {
            return None;
        }
        let mut best_idx: Option<usize> = None;
        let mut best_tick = u64::MAX;
        for (i, &eid) in self.lru_owner_eid.iter().enumerate() {
            if eid < 0 {
                return Some(i);
            }
            let t = self.lru_last_tick[i];
            if t == active_tick {
                continue;
            }
            if t < best_tick {
                best_tick = t;
                best_idx = Some(i);
            }
        }
        best_idx
    }
}

pub(super) struct Exl3TieredBank {
    // Drop `cpu_pool` FIRST so worker threads stop & join before `layers` or `doorbell` free memory.
    pub(super) cpu_pool: Exl3CpuPool,
    pub(super) doorbell: Exl3Doorbell,
    pub(super) rank: usize,
    pub(super) max_slab_bytes: usize,
    pub(super) layers: Vec<Exl3LayerBank>,
    pub(super) d_slot_maps: DeviceBuffer,
    pub(super) slot_map_stride_bytes: usize,
    pub(super) ovf_gpu: Option<Exl3GpuSlotBank>,
    pub(super) d_gpu_bounce: DeviceBuffer,
    pub(super) h_pin_bounce: PinnedBuf<u8>,
    pub(super) h_swap_d2h: PinnedBuf<u8>,
    pub(super) h_swap_h2d: PinnedBuf<u8>,
    pub(super) h2d_stream: Stream,
    pub(super) ev_h2d_ring: Vec<Event>,
    pub(super) ev_ovf_done: Vec<Event>,
    pub(super) ev_prefill_start: Event,
    pub(super) ev_x_d2h: Event,
    pub(super) ev_strata_compute_done: Event,
    pub(super) ev_strata_d2h_done: Event,
    pub(super) ev_strata_h2d_done: Event,
    pub(super) strata_h2d_pending: bool,
    pub(super) pending_strata_swaps: Vec<super::exl3_strata::PendingStrataSwap>,
    pub(super) dl_scratch: super::exl3_strata::DualLaneScratch,
    pub(super) tile_pairs: Vec<(i32, i32)>,
    pub(super) doorbell_max_tokens: i32,
    pub(super) doorbell_gpu_share_active: bool,
    pub(super) doorbell_armed: bool,
    pub(super) last_seen_round: u32,
    pub(super) lru_tick: u64,
    pub(super) strata_round: u64,
    pub(super) last_strata_eval_round: u64,
    pub(super) hit_ema: f32,
    pub(super) strata_enabled: bool,
    pub(super) strata_max_swaps: usize,
    pub(super) total_strata_swaps: u64,
    pub(super) prefill_cpu_frac: f32,
    pub(super) prefill_cpu_max_n: usize,
    pub(super) prefill_cpu_max_m: usize,
    pub(super) avx2_prefill_max_m: usize,
    pub(super) active_cpu_isa: Exl3CpuIsa,
    pub(super) prefill_compact_max_u: usize,
    pub(super) tp_width_class: i8,
    pub(super) dl_wide_gpu_pct: usize,
    pub(super) dl_narrow_gpu_pct: usize,

    // Reusable GPU decode/doorbell scratch
    pub(super) d_ws_x_rot: DeviceBuffer,
    pub(super) d_ws_partial: DeviceBuffer,
    pub(super) d_ws_inter_rot: DeviceBuffer,
    pub(super) d_route_slots: DeviceBuffer,
    pub(super) d_route_tokens: DeviceBuffer,
    pub(super) d_route_weights: DeviceBuffer,
    pub(super) d_tile_slot: DeviceBuffer,
    pub(super) d_tile_m: DeviceBuffer,
    pub(super) d_tile_routes: DeviceBuffer,
    pub(super) h_route_slots: PinnedBuf<i32>,
    pub(super) h_route_tokens: PinnedBuf<i64>,
    pub(super) h_route_weights: PinnedBuf<f32>,
    pub(super) h_tile_slot: PinnedBuf<i32>,
    pub(super) h_tile_m: PinnedBuf<i32>,
    pub(super) h_tile_routes: PinnedBuf<i32>,

    // Reusable GPU prefill scratch (single-shot pinned H2D + chunked cuBLAS TensorCore GEMM)
    pub(super) d_prefill_w_fp16: DeviceBuffer,
    pub(super) d_prefill_x_rot: DeviceBuffer,
    pub(super) d_prefill_gu: DeviceBuffer,
    pub(super) d_prefill_inter: DeviceBuffer,
    pub(super) d_prefill_y_rot: DeviceBuffer,
    pub(super) d_prefill_tidx: DeviceBuffer,
    pub(super) d_prefill_rw: DeviceBuffer,
    pub(super) d_prefill_u_toks: DeviceBuffer,
    pub(super) h_prefill_tidx: PinnedBuf<i64>,
    pub(super) h_prefill_rw: PinnedBuf<f32>,
    pub(super) h_prefill_u_toks: PinnedBuf<i32>,

    // Pinned host staging for Dual-Lane CPU+GPU (decode 4..=24 and prefill > 24).
    // Device staging for CPU output reuses `DeepseekV41Rank::d_moe_out_fp32` (disjoint lifetime).
    pub(super) h_topk_ids: PinnedBuf<i32>,
    pub(super) h_topk_weights: PinnedBuf<f32>,
    pub(super) h_x_fp16: PinnedBuf<u16>,
    pub(super) h_cpu_out_fp32: PinnedBuf<f32>,
}

impl Exl3TieredBank {
    #[inline]
    pub(super) fn prefill_cpu_enabled(&self) -> bool {
        match self.active_cpu_isa {
            Exl3CpuIsa::Avx512Bf16 => true,
            Exl3CpuIsa::Avx2Fma => self.avx2_prefill_max_m > 0,
            Exl3CpuIsa::Auto | Exl3CpuIsa::Scalar => false,
        }
    }

    #[inline]
    pub(super) fn effective_prefill_cpu_max_m(&self) -> usize {
        match self.active_cpu_isa {
            Exl3CpuIsa::Avx512Bf16 => self.prefill_cpu_max_m,
            Exl3CpuIsa::Avx2Fma => self.prefill_cpu_max_m.min(self.avx2_prefill_max_m),
            Exl3CpuIsa::Auto | Exl3CpuIsa::Scalar => 0,
        }
    }

    #[inline]
    pub(super) fn slot_map_ptr(&self, local_layer: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_slot_maps, local_layer * self.slot_map_stride_bytes)
    }

    #[inline]
    pub(super) fn upload_slot_map(&self, local_layer: usize, stream: OnecatStream) -> Result<()> {
        let dst = DeviceMutPtr::from_buf_offset(
            &self.d_slot_maps,
            local_layer * self.slot_map_stride_bytes,
        );
        ops_mem::memcpy_h2d_slice_async(dst, &self.layers[local_layer].slot_map_host, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        sess: &Session,
        tp_comm: Option<&Comm>,
        model_dir: &Path,
        rank: usize,
        tp_size: usize,
        start_layer: usize,
        end_layer: usize,
        hidden_size: usize,
        moe_inter_full: usize,
        num_experts: usize,
        top_k: usize,
        max_step_tokens: usize,
        extra_vram_reserve_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let store = super::exl3_loader::shared_exl3_store(model_dir)?;
        let bounds = h128_tp_bounds(moe_inter_full, tp_size)?;
        let (i0, i1) = bounds[rank];
        let inter_local = i1 - i0;
        let max_inter = bounds
            .iter()
            .map(|&(a, b)| b - a)
            .max()
            .unwrap_or(inter_local);
        let min_inter = bounds
            .iter()
            .map(|&(a, b)| b - a)
            .min()
            .unwrap_or(inter_local);
        let tp_width_class: i8 = if max_inter == min_inter {
            0
        } else if inter_local == max_inter {
            1
        } else {
            -1
        };
        let layer_ids: Vec<usize> = (start_layer..end_layer).collect();
        let n_local = layer_ids.len();

        // Detect per-layer K2 and whether w1.suh == w3.suh (shared suh saves H*2 bytes/slot).
        let mut layer_k2 = Vec::with_capacity(n_local);
        let mut shared_suh = true;
        for &lid in &layer_ids {
            let k = format!("layers.{lid}.ffn.experts.0.w1.trellis");
            let m = store
                .meta(&k)
                .ok_or_else(|| anyhow::anyhow!("missing EXL3 routed expert tensor '{k}'"))?;
            if m.shape.len() != 3 || !m.shape[2].is_multiple_of(8) {
                bail!("invalid EXL3 expert trellis shape {:?} for '{k}'", m.shape);
            }
            layer_k2.push(m.shape[2] / 8);
            if shared_suh {
                let s1 = store.read_tensor(&format!("layers.{lid}.ffn.experts.0.w1.suh"))?;
                let s3 = store.read_tensor(&format!("layers.{lid}.ffn.experts.0.w3.suh"))?;
                if s1 != s3 {
                    shared_suh = false;
                }
            }
        }
        let num_suh_projs = if shared_suh { 1 } else { 2 };
        let layouts: Vec<Exl3SlabLayout> = layer_k2
            .iter()
            .map(|&k2| Exl3SlabLayout::compute(k2, num_suh_projs, hidden_size, inter_local))
            .collect::<Result<Vec<_>>>()?;
        let max_k2 = layer_k2.iter().copied().max().unwrap_or(6);
        let max_layout = Exl3SlabLayout::compute(max_k2, num_suh_projs, hidden_size, inter_local)?;

        let free_vram_before = device_free_vram(sess.device_id())? as usize;
        let freq_path = super::exl3_loader::resolve_exl3_freq_path(model_dir);
        let solved = super::exl3_loader::solve_exl3_tier_plan_converged(
            sess,
            tp_comm,
            tp_size,
            freq_path.as_deref(),
            &layer_ids,
            &layer_k2,
            &layouts,
            &max_layout,
            num_experts,
            top_k,
            hidden_size,
            inter_local,
            num_suh_projs,
            max_step_tokens,
            free_vram_before,
            extra_vram_reserve_bytes,
            stream,
        )?;
        let plan = solved.plan;
        let pin_budget_bytes = solved.pin_budget_bytes;

        let n_cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(8);
        let (n_th, decode_th, cpu_ids) = resolve_zen4_cpu_pinning(rank, tp_size, n_cpus);
        let requested_isa = parse_exl3_cpu_isa_env()?;
        let cpu_pool = Exl3CpuPool::new_with_isa(n_th, decode_th, &cpu_ids, requested_isa)?;
        let active_cpu_isa = cpu_pool.active_isa();
        let avx2_prefill_max_m = env_usize("ONECAT_EXL3_AVX2_PREFILL_MAX_M", 3);
        let requested_gpu_share = parse_exl3_doorbell_gpu_share_env()?;
        let doorbell = Exl3Doorbell::new(sess)?;
        cpu_pool.attach_doorbell(Some(&doorbell), EXL3_DOORBELL_SPIN_US)?;

        let max_slab_bytes = max_layout.slab_bytes;
        let d_gpu_bounce = sess.alloc_buffer((EXL3_H2D_RING_SLOTS + 2) * max_slab_bytes)?;
        let mut h_pin_bounce = PinnedBuf::<u8>::zeroed(EXL3_H2D_RING_SLOTS * max_slab_bytes)?;
        let h_swap_d2h = PinnedBuf::<u8>::zeroed(EXL3_STRATA_BATCH * max_slab_bytes)?;
        let h_swap_h2d = PinnedBuf::<u8>::zeroed(EXL3_STRATA_BATCH * max_slab_bytes)?;
        let h2d_stream = Stream::new(sess, false)?;
        let mut ev_h2d_ring = Vec::with_capacity(EXL3_H2D_RING_SLOTS);
        let mut ev_ovf_done = Vec::with_capacity(EXL3_H2D_RING_SLOTS);
        for _ in 0..EXL3_H2D_RING_SLOTS {
            ev_h2d_ring.push(Event::new(sess, false)?);
            ev_ovf_done.push(Event::new(sess, false)?);
        }
        let ev_prefill_start = Event::new(sess, false)?;
        let ev_x_d2h = Event::new(sess, false)?;
        let ev_strata_compute_done = Event::new(sess, false)?;
        let ev_strata_d2h_done = Event::new(sess, false)?;
        let ev_strata_h2d_done = Event::new(sess, false)?;
        let slot_map_stride_bytes = (num_experts * 4).next_multiple_of(256);
        let d_slot_maps = sess.alloc_buffer((n_local * slot_map_stride_bytes).max(256))?;
        let mut layers = Vec::with_capacity(n_local);
        let mut uva_mapped_layers = 0usize;
        let mut rem_pin_bytes = pin_budget_bytes;
        let mut scratch = Vec::with_capacity(4 * 1024 * 1024);

        for (li, &lid) in layer_ids.iter().enumerate() {
            let k2 = layer_k2[li];
            let layout = layouts[li];
            let hot_ids = &plan.hot_ids[li];
            let cold_ids = &plan.cold_ids[li];
            let n_hot = hot_ids.len();
            let n_cold = cold_ids.len();
            let n_lru = if n_cold > 0 {
                EXL3_LRU_SLOTS.min(n_cold)
            } else {
                0
            };
            let n_slots = n_hot + n_lru;
            let gpu = Exl3GpuSlotBank::alloc(sess, layout, n_slots.max(1))?;

            let mut slot_map_host = vec![-1i32; num_experts];
            let cold_total_bytes = n_cold * layout.slab_bytes;
            let mut cold_slabs = if cold_total_bytes > 0 && cold_total_bytes <= rem_pin_bytes {
                match PinnedBuf::<u8>::prefaulted(sess.device_id(), cold_total_bytes) {
                    Ok(buf) => {
                        rem_pin_bytes = rem_pin_bytes.saturating_sub(cold_total_bytes);
                        Exl3HostSlabs::Pinned(buf)
                    }
                    Err(_) => Exl3HostSlabs::Pageable(vec![0u8; cold_total_bytes]),
                }
            } else {
                Exl3HostSlabs::Pageable(vec![0u8; cold_total_bytes])
            };

            super::exl3_loader::load_exl3_layer_slabs(
                &store,
                lid,
                i0,
                i1,
                &layout,
                max_slab_bytes,
                hot_ids,
                cold_ids,
                &gpu,
                &d_gpu_bounce,
                &mut h_pin_bounce,
                cold_slabs.as_mut_slice(),
                &mut slot_map_host,
                &mut scratch,
                stream,
            )?;

            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf_offset(&d_slot_maps, li * slot_map_stride_bytes),
                &slot_map_host,
                stream,
            )?;

            let geom = Exl3LayerGeometry {
                num_suh_projs: num_suh_projs as i32,
                hidden_size: hidden_size as i32,
                inter_size: inter_local as i32,
                k2: k2 as i32,
                swiglu_limit: DSV41_SWIGLU_LIMIT,
            };
            let offsets = [
                layout.off0,
                layout.off1,
                layout.off2,
                layout.off3,
                layout.off4,
                layout.off5,
            ];
            if n_cold > 0 {
                let ldesc = Exl3CpuLayerArgs {
                    layer_id: lid as i32,
                    cold_packed: HostPtr::from_slice(cold_slabs.as_slice()),
                    slab_bytes: layout.slab_bytes,
                    num_cold: n_cold as i32,
                    geom,
                    offsets,
                }
                .to_desc();
                cpu_pool.register_layer(&ldesc)?;
                if cold_slabs.is_pinned() {
                    let cl_desc = Exl3DoorbellColdLayerArgs {
                        layer_id: lid as i32,
                        cold_packed: HostPtr::from_slice(cold_slabs.as_slice()),
                        slab_bytes: layout.slab_bytes,
                        num_cold: n_cold as i32,
                        inter_size: inter_local as i32,
                        offsets,
                    }
                    .to_desc();
                    if doorbell.register_cold_layer(&cl_desc)? {
                        uva_mapped_layers += 1;
                    }
                }
            }

            layers.push(Exl3LayerBank {
                global_layer_id: lid,
                layout,
                geom,
                n_hot,
                n_lru,
                n_cold,
                gpu,
                slot_map_host,
                lru_owner_eid: vec![-1i32; n_lru],
                lru_last_tick: vec![0u64; n_lru],
                hot_expert_ids: hot_ids.clone(),
                cold_slabs,
                cold_expert_ids: cold_ids.clone(),
                ema_hits: vec![0.0f32; num_experts],
                last_swap_round: 0,
                last_lru_promote_round: 0,
            });
        }

        let ovf_gpu = if layers.iter().any(|l| l.n_cold > 0) {
            Some(Exl3GpuSlotBank::alloc(sess, max_layout, EXL3_OVF_SLOTS)?)
        } else {
            None
        };

        let max_routes = (EXL3_DUAL_LANE_MAX_TOKENS as usize) * top_k;
        let max_split_k = 4usize;
        let d_ws_x_rot = sess.alloc_buffer(max_routes * num_suh_projs * hidden_size * 2)?;
        let d_ws_partial = sess.alloc_buffer(max_split_k * max_routes * 2 * inter_local * 4)?;
        let d_ws_inter_rot = sess.alloc_buffer(max_routes * inter_local * 2)?;
        let d_route_slots = sess.alloc_buffer(max_routes * 4)?;
        let d_route_tokens = sess.alloc_buffer(max_routes * 8)?;
        let d_route_weights = sess.alloc_buffer(max_routes * 4)?;
        let d_tile_slot = sess.alloc_buffer(max_routes * 4)?;
        let d_tile_m = sess.alloc_buffer(max_routes * 4)?;
        let d_tile_routes = sess.alloc_buffer(max_routes * 4 * 4)?;
        let h_route_slots = PinnedBuf::<i32>::zeroed(max_routes)?;
        let h_route_tokens = PinnedBuf::<i64>::zeroed(max_routes)?;
        let h_route_weights = PinnedBuf::<f32>::zeroed(max_routes)?;
        let h_tile_slot = PinnedBuf::<i32>::zeroed(max_routes)?;
        let h_tile_m = PinnedBuf::<i32>::zeroed(max_routes)?;
        let h_tile_routes = PinnedBuf::<i32>::zeroed(max_routes * 4)?;

        let prefill_w_elems = 3 * inter_local * hidden_size;
        let max_prefill_routes = max_step_tokens * top_k;
        let d_prefill_w_fp16 = sess.alloc_buffer(prefill_w_elems * 2)?;
        let d_prefill_x_rot =
            sess.alloc_buffer(num_suh_projs * EXL3_PREFILL_CHUNK_ROWS * hidden_size * 2)?;
        let d_prefill_gu = sess.alloc_buffer(2 * EXL3_PREFILL_CHUNK_ROWS * inter_local * 2)?;
        let d_prefill_inter = sess.alloc_buffer(EXL3_PREFILL_CHUNK_ROWS * inter_local * 2)?;
        let d_prefill_y_rot = sess.alloc_buffer(EXL3_PREFILL_CHUNK_ROWS * hidden_size * 2)?;
        let d_prefill_tidx = sess.alloc_buffer(max_prefill_routes * 8)?;
        let d_prefill_rw = sess.alloc_buffer(max_prefill_routes * 4)?;
        let d_prefill_u_toks = sess.alloc_buffer((max_step_tokens * 4).max(256))?;
        let h_prefill_tidx = PinnedBuf::<i64>::zeroed(max_prefill_routes)?;
        let h_prefill_rw = PinnedBuf::<f32>::zeroed(max_prefill_routes)?;
        let h_prefill_u_toks = PinnedBuf::<i32>::zeroed(max_step_tokens.max(1))?;

        let h_topk_ids = PinnedBuf::<i32>::zeroed(max_step_tokens * top_k)?;
        let h_topk_weights = PinnedBuf::<f32>::zeroed(max_step_tokens * top_k)?;
        let h_x_fp16 = PinnedBuf::<u16>::zeroed(max_step_tokens * hidden_size)?;
        let h_cpu_out_fp32 = PinnedBuf::<f32>::zeroed(max_step_tokens * hidden_size)?;

        ops_mem::stream_sync(stream)?;
        let free_vram_after = device_free_vram(sess.device_id())? as usize;
        let effective_gpu_share = if uva_mapped_layers > 0 {
            requested_gpu_share
        } else {
            Exl3DoorbellGpuShare::Off
        };
        doorbell.set_gpu_share(effective_gpu_share)?;
        let doorbell_max_tokens = (env_usize(
            "ONECAT_EXL3_DOORBELL_MAX_TOKENS",
            EXL3_DOORBELL_DEFAULT_MAX_TOKENS as usize,
        ) as i32)
            .clamp(1, EXL3_DUAL_LANE_MAX_TOKENS);
        let strata_max_swaps = env_usize("ONECAT_EXL3_STRATA_MAX_SWAPS", EXL3_STRATA_BATCH)
            .clamp(1, EXL3_STRATA_BATCH);

        let total_hot: usize = layers.iter().map(|l| l.n_hot).sum();
        let total_cold: usize = layers.iter().map(|l| l.n_cold).sum();
        let pinned_layers = layers.iter().filter(|l| l.cold_slabs.is_pinned()).count();
        info!(
            rank,
            tp_size,
            inter_local,
            total_hot,
            total_lru = solved.total_lru_slots,
            total_cold,
            pinned_layers,
            uva_mapped_layers,
            doorbell_max_tokens,
            doorbell_gpu_share = effective_gpu_share.as_display(),
            strata_max_swaps,
            pin_budget_gib = format_args!("{:.2}", pin_budget_bytes as f64 / 1_073_741_824.0),
            kv_reserve_gb = format_args!("{:.2}", solved.kv_reserve_gb),
            free_vram_before_mib = free_vram_before / (1024 * 1024),
            free_vram_after_mib = free_vram_after / (1024 * 1024),
            vram_gib = format_args!("{:.2}", plan.used_vram_bytes as f64 / 1_073_741_824.0),
            cold_gib = format_args!("{:.2}", plan.total_cold_bytes as f64 / 1_073_741_824.0),
            hot_hit_pct = format_args!("{:.1}%", plan.hot_hit_ratio * 100.0),
            cpu_threads = n_th,
            decode_threads = decode_th,
            cpu_isa = active_cpu_isa.as_str(),
            avx512_bf16 = active_cpu_isa == Exl3CpuIsa::Avx512Bf16,
            avx2_prefill_max_m,
            "loaded EXL3 tiered VRAM+RAM expert bank"
        );

        Ok(Self {
            cpu_pool,
            doorbell,
            rank,
            max_slab_bytes,
            layers,
            d_slot_maps,
            slot_map_stride_bytes,
            ovf_gpu,
            d_gpu_bounce,
            h_pin_bounce,
            h_swap_d2h,
            h_swap_h2d,
            h2d_stream,
            ev_h2d_ring,
            ev_ovf_done,
            ev_prefill_start,
            ev_x_d2h,
            ev_strata_compute_done,
            ev_strata_d2h_done,
            ev_strata_h2d_done,
            strata_h2d_pending: false,
            pending_strata_swaps: Vec::with_capacity(EXL3_STRATA_BATCH),
            dl_scratch: super::exl3_strata::DualLaneScratch::with_capacity(max_routes),
            tile_pairs: Vec::with_capacity(max_routes),
            doorbell_max_tokens,
            doorbell_gpu_share_active: effective_gpu_share.is_active(),
            doorbell_armed: false,
            last_seen_round: 0,
            lru_tick: 0,
            strata_round: 0,
            last_strata_eval_round: 0,
            hit_ema: plan.hot_hit_ratio.clamp(0.5, 0.99) as f32,
            strata_enabled: std::env::var("ONECAT_EXL3_STRATA")
                .ok()
                .is_none_or(|v| !matches!(v.trim(), "0" | "false" | "off")),
            strata_max_swaps,
            total_strata_swaps: 0,
            prefill_cpu_frac: 0.54,
            prefill_cpu_max_n: env_usize("ONECAT_EXL3_PREFILL_CPU_MAX_N", 16384),
            prefill_cpu_max_m: env_usize("ONECAT_EXL3_PREFILL_CPU_MAX_M", 64),
            avx2_prefill_max_m,
            active_cpu_isa,
            prefill_compact_max_u: env_usize("ONECAT_EXL3_PREFILL_COMPACT_MAX_U", 4096),
            tp_width_class,
            dl_wide_gpu_pct: env_usize("ONECAT_EXL3_DL_WIDE_GPU_PCT", 60).clamp(20, 90),
            dl_narrow_gpu_pct: env_usize("ONECAT_EXL3_DL_NARROW_GPU_PCT", 65).clamp(20, 95),
            d_ws_x_rot,
            d_ws_partial,
            d_ws_inter_rot,
            d_route_slots,
            d_route_tokens,
            d_route_weights,
            d_tile_slot,
            d_tile_m,
            d_tile_routes,
            h_route_slots,
            h_route_tokens,
            h_route_weights,
            h_tile_slot,
            h_tile_m,
            h_tile_routes,
            d_prefill_w_fp16,
            d_prefill_x_rot,
            d_prefill_gu,
            d_prefill_inter,
            d_prefill_y_rot,
            d_prefill_tidx,
            d_prefill_rw,
            d_prefill_u_toks,
            h_prefill_tidx,
            h_prefill_rw,
            h_prefill_u_toks,
            h_topk_ids,
            h_topk_weights,
            h_x_fp16,
            h_cpu_out_fp32,
        })
    }

    /// Arms or disarms the CPU doorbell spin loop strictly around GPU-doorbell decode rounds.
    pub(super) fn set_doorbell_armed(&mut self, armed: bool) -> Result<()> {
        if self.doorbell_armed != armed {
            self.cpu_pool.set_doorbell_armed(armed)?;
            self.doorbell_armed = armed;
        }
        Ok(())
    }
}

impl Drop for Exl3TieredBank {
    fn drop(&mut self) {
        let _ = ops_mem::stream_sync(self.h2d_stream.raw());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zen4_tp4_pinning_assigns_disjoint_cores_and_physical_decode_threads() {
        let mut all = Vec::new();
        for r in 0..4 {
            let (nth, dth, ids) = resolve_cpu_pinning_with_topology(r, 4, 16, None);
            assert_eq!(nth, 4);
            assert_eq!(dth, if r < 2 { 4 } else { 2 });
            assert_eq!(ids.len(), 4);
            all.extend(ids);
        }
        all.sort_unstable();
        assert_eq!(all, (0..16).collect::<Vec<i32>>());
    }

    #[test]
    fn milan_7413_tp4_pinning_assigns_one_6core_ccd_per_rank() {
        let ccds = vec![
            vec![0, 1, 2, 3, 4, 5],
            vec![6, 7, 8, 9, 10, 11],
            vec![12, 13, 14, 15, 16, 17],
            vec![18, 19, 20, 21, 22, 23],
        ];
        let mut all = Vec::new();
        for r in 0..4 {
            let (nth, dth, ids) = resolve_cpu_pinning_with_topology(r, 4, 48, Some(&ccds));
            assert_eq!(nth, 6);
            assert_eq!(dth, 6);
            assert_eq!(ids, ccds[r]);
            all.extend(ids);
        }
        all.sort_unstable();
        assert_eq!(all, (0..24).collect::<Vec<i32>>());
    }

    #[test]
    fn high_core_tp4_fallback_without_sysfs_uses_physical_cores() {
        let mut all = Vec::new();
        for r in 0..4 {
            let (nth, dth, ids) = resolve_cpu_pinning_with_topology(r, 4, 48, None);
            assert_eq!(nth, 6);
            assert_eq!(dth, 6);
            assert_eq!(ids.len(), 6);
            all.extend(ids);
        }
        all.sort_unstable();
        assert_eq!(all, (0..24).collect::<Vec<i32>>());
    }

    #[test]
    fn doorbell_gpu_share_env_parses_learn_off_and_fixed_percentages() {
        assert_eq!(
            parse_exl3_doorbell_gpu_share_str("").unwrap(),
            Exl3DoorbellGpuShare::Learn
        );
        assert_eq!(
            parse_exl3_doorbell_gpu_share_str("learn").unwrap(),
            Exl3DoorbellGpuShare::Learn
        );
        assert_eq!(
            parse_exl3_doorbell_gpu_share_str("off").unwrap(),
            Exl3DoorbellGpuShare::Off
        );
        assert_eq!(
            parse_exl3_doorbell_gpu_share_str("0").unwrap(),
            Exl3DoorbellGpuShare::Off
        );
        assert_eq!(
            parse_exl3_doorbell_gpu_share_str("50").unwrap(),
            Exl3DoorbellGpuShare::Fixed(50)
        );
        assert_eq!(
            parse_exl3_doorbell_gpu_share_str("100%").unwrap(),
            Exl3DoorbellGpuShare::Fixed(100)
        );
        assert!(parse_exl3_doorbell_gpu_share_str("101").is_err());
        assert!(parse_exl3_doorbell_gpu_share_str("invalid").is_err());
    }

    #[test]
    fn two_ccd_16core_tp4_splits_ccds_cleanly() {
        let ccds = vec![
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![8, 9, 10, 11, 12, 13, 14, 15],
        ];
        let expected = [
            vec![0, 1, 2, 3],
            vec![4, 5, 6, 7],
            vec![8, 9, 10, 11],
            vec![12, 13, 14, 15],
        ];
        for r in 0..4 {
            let (nth, dth, ids) = resolve_cpu_pinning_with_topology(r, 4, 32, Some(&ccds));
            assert_eq!(nth, 4);
            assert_eq!(dth, 4);
            assert_eq!(ids, expected[r]);
        }
    }
}
