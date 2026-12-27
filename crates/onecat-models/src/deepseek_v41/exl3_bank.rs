// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Per-Rank Tiered EXL3 Expert Bank (Hot VRAM + LRU=9 + Shared Overflow
// + Pinned/Cold Host RAM + Per-Rank AVX-512 CPU Pool + Zero-Sync GPU-Doorbell + Strata).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::moe_exl3::{
    self as ops_exl3, Exl3BankMutPtrs, Exl3BankPtrs, Exl3CpuLayerArgs, Exl3CpuPool, Exl3Doorbell,
    Exl3LayerGeometry, Exl3SlabTransferArgs,
};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, HostMutPtr, HostPtr, OnecatStream, PinnedBuf, Session,
    device_query,
};
use onecat_plan::model_config::ModelSources;
use onecat_weights::{
    Exl3SlabLayout, RawSafetensorsStore, compute_exl3_global_tier_plan, h128_tp_bounds,
    pack_exl3_expert_slab_into,
};
use serde_json::Value;
use tracing::{info, warn};

use super::types::DSV41_SWIGLU_LIMIT;

pub(super) const EXL3_LRU_SLOTS: usize = 9;
pub(super) const EXL3_OVF_SLOTS: usize = 32;
pub(super) const EXL3_DOORBELL_DEFAULT_MAX_TOKENS: i32 = 6;
pub(super) const EXL3_DUAL_LANE_MAX_TOKENS: i32 = 24;
pub(super) const EXL3_PREFILL_CHUNK_ROWS: usize = 512;
pub(super) const EXL3_YOCO_TAIL_ROWS: usize = 512;
pub(super) const EXL3_DOORBELL_SPIN_US: i64 = 2500;
pub(super) const EXL3_DOORBELL_TIMEOUT_MS: i32 = 4000;
const EXL3_STRATA_HYSTERESIS_ROUNDS: u64 = 64;
const EXL3_STRATA_EMA_DECAY: f32 = 0.985;

/// Resolves the source directory containing EXL3 safetensors (`layers.*.ffn.experts.*.w1.trellis`).
pub(super) fn resolve_exl3_source_dir(sources: &ModelSources) -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("ONECAT_EXL3_MODEL_DIR") {
        let p = PathBuf::from(env_dir.trim());
        if p.is_dir() {
            return Some(p);
        }
    }
    if has_safetensors(&sources.model_dir) {
        return Some(sources.model_dir.clone());
    }
    for cand in [&sources.pack_dir, &sources.model_dir] {
        let meta_path = cand.join("stage_info.json");
        if let Ok(raw) = fs::read_to_string(&meta_path)
            && let Ok(val) = serde_json::from_str::<Value>(&raw)
            && let Some(src) = val
                .get("exl3_source_dir")
                .or_else(|| val.get("model_dir"))
                .and_then(Value::as_str)
        {
            let p = PathBuf::from(src);
            if has_safetensors(&p) {
                return Some(p);
            }
        }
    }
    None
}

fn has_safetensors(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    if dir.join("model.safetensors.index.json").is_file() || dir.join("model.safetensors").is_file()
    {
        return true;
    }
    fs::read_dir(dir).ok().is_some_and(|rd| {
        rd.flatten().any(|e| {
            e.path()
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|ext| ext == "safetensors")
        })
    })
}

/// Computes symmetric Zen 4 core affinity `(num_threads, decode_threads, cpu_ids)` for `rank`.
pub(super) fn resolve_zen4_cpu_pinning(
    rank: usize,
    tp_size: usize,
    n_cpus: usize,
) -> (usize, usize, Vec<i32>) {
    let env_th = std::env::var("ONECAT_EXL3_CPU_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok());
    let pin_enabled = std::env::var("ONECAT_EXL3_CPU_PIN")
        .ok()
        .is_none_or(|v| !matches!(v.trim(), "0" | "false" | "off"));

    let (n_th, cpu_ids) = if let Some(th) = env_th {
        (th.max(1), Vec::new())
    } else if tp_size == 4 && n_cpus >= 16 {
        let map: [[i32; 4]; 4] = [[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13], [6, 7, 14, 15]];
        let ids = if pin_enabled {
            map[rank % 4].to_vec()
        } else {
            Vec::new()
        };
        (4, ids)
    } else if tp_size > 1 {
        let per = (n_cpus / tp_size).max(1);
        let ids = if pin_enabled {
            (rank * per..((rank + 1) * per).min(n_cpus))
                .map(|c| c as i32)
                .collect()
        } else {
            Vec::new()
        };
        (per, ids)
    } else {
        let n = n_cpus.clamp(1, 8);
        let ids = if pin_enabled {
            (0..n).map(|c| c as i32).collect()
        } else {
            Vec::new()
        };
        (n, ids)
    };

    let env_dec = std::env::var("ONECAT_EXL3_CPU_DECODE_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok());
    let decode_th = if let Some(d) = env_dec {
        d.clamp(1, n_th)
    } else if tp_size == 4 && n_cpus >= 16 && matches!(rank, 2 | 3) {
        // Ranks 2-3 have inter_local=512: cap decode to 2 physical cores to cut SMT spin cost.
        2.min(n_th)
    } else {
        n_th
    };
    (n_th, decode_th, cpu_ids)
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

pub(super) struct Exl3GpuSlotBank {
    pub(super) w13_trellis: DeviceBuffer,
    pub(super) w2_trellis: DeviceBuffer,
    pub(super) w13_suh: DeviceBuffer,
    pub(super) w13_svh: DeviceBuffer,
    pub(super) w2_suh: DeviceBuffer,
    pub(super) w2_svh: DeviceBuffer,
    pub(super) layout: Exl3SlabLayout,
}

impl Exl3GpuSlotBank {
    pub(super) fn alloc(sess: &Session, layout: Exl3SlabLayout, n_slots: usize) -> Result<Self> {
        Ok(Self {
            w13_trellis: sess.alloc_buffer(n_slots * layout.b0)?,
            w2_trellis: sess.alloc_buffer(n_slots * layout.b1)?,
            w13_suh: sess.alloc_buffer(n_slots * layout.b2)?,
            w13_svh: sess.alloc_buffer(n_slots * layout.b3)?,
            w2_suh: sess.alloc_buffer(n_slots * layout.b4)?,
            w2_svh: sess.alloc_buffer(n_slots * layout.b5)?,
            layout,
        })
    }

    #[inline]
    pub(super) fn ptrs(&self) -> Exl3BankPtrs {
        Exl3BankPtrs {
            w13_trellis: DevicePtr::from_buf(&self.w13_trellis),
            w13_suh_fp16: DevicePtr::from_buf(&self.w13_suh),
            w13_svh_fp16: DevicePtr::from_buf(&self.w13_svh),
            w2_trellis: DevicePtr::from_buf(&self.w2_trellis),
            w2_suh_fp16: DevicePtr::from_buf(&self.w2_suh),
            w2_svh_fp16: DevicePtr::from_buf(&self.w2_svh),
        }
    }

    #[inline]
    pub(super) fn mut_ptrs(&self) -> Exl3BankMutPtrs {
        Exl3BankMutPtrs {
            w13_trellis: DeviceMutPtr::from_buf(&self.w13_trellis),
            w2_trellis: DeviceMutPtr::from_buf(&self.w2_trellis),
            w13_suh: DeviceMutPtr::from_buf(&self.w13_suh),
            w13_svh: DeviceMutPtr::from_buf(&self.w13_svh),
            w2_suh: DeviceMutPtr::from_buf(&self.w2_suh),
            w2_svh: DeviceMutPtr::from_buf(&self.w2_svh),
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
    pub(super) d_slot_map: DeviceBuffer,
    pub(super) slot_map_host: Vec<i32>,
    pub(super) lru_owner_eid: Vec<i32>,
    pub(super) lru_last_tick: Vec<u64>,
    pub(super) cold_slabs: Exl3HostSlabs,
    pub(super) cold_expert_ids: Vec<usize>,
    pub(super) ema_hits: Vec<f32>,
    pub(super) last_swap_round: u64,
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

    /// Selects the least-recently-used LRU slot index (`0..n_lru`) for a promotion.
    pub(super) fn pick_lru_victim(&self) -> Option<usize> {
        if self.n_lru == 0 {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_tick = u64::MAX;
        for (i, &eid) in self.lru_owner_eid.iter().enumerate() {
            if eid < 0 {
                return Some(i);
            }
            if self.lru_last_tick[i] < best_tick {
                best_tick = self.lru_last_tick[i];
                best_idx = i;
            }
        }
        Some(best_idx)
    }
}

pub(super) struct Exl3TieredBank {
    pub(super) rank: usize,
    pub(super) layers: Vec<Exl3LayerBank>,
    pub(super) ovf_gpu: Option<Exl3GpuSlotBank>,
    pub(super) d_gpu_bounce: DeviceBuffer,
    pub(super) h_pin_bounce: PinnedBuf<u8>,
    pub(super) cpu_pool: Exl3CpuPool,
    pub(super) doorbell: Exl3Doorbell,
    pub(super) doorbell_max_tokens: i32,
    pub(super) doorbell_armed: bool,
    pub(super) last_seen_round: u32,
    pub(super) lru_tick: u64,
    pub(super) strata_round: u64,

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

    // Reusable GPU prefill scratch (chunked to EXL3_PREFILL_CHUNK_ROWS)
    pub(super) d_prefill_w_fp16: DeviceBuffer,
    pub(super) d_prefill_x_rot: DeviceBuffer,
    pub(super) d_prefill_gu: DeviceBuffer,
    pub(super) d_prefill_inter: DeviceBuffer,
    pub(super) d_prefill_y_rot: DeviceBuffer,
    pub(super) d_prefill_tidx: DeviceBuffer,
    pub(super) d_prefill_rw: DeviceBuffer,

    // Pinned host staging for Dual-Lane CPU+GPU (decode 4..=24 and prefill > 24)
    pub(super) h_topk_ids: PinnedBuf<i32>,
    pub(super) h_topk_weights: PinnedBuf<f32>,
    pub(super) h_x_fp16: PinnedBuf<u16>,
    pub(super) h_cpu_out_fp32: PinnedBuf<f32>,
    pub(super) d_cpu_out_fp32: DeviceBuffer,
}

impl Exl3TieredBank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        sess: &Session,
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
        let store = RawSafetensorsStore::open(model_dir)?;
        let bounds = h128_tp_bounds(moe_inter_full, tp_size)?;
        let (i0, i1) = bounds[rank];
        let inter_local = i1 - i0;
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
        let max_k2 = layer_k2.iter().copied().max().unwrap_or(6);
        let max_layout = Exl3SlabLayout::compute(max_k2, num_suh_projs, hidden_size, inter_local)?;

        // Query free VRAM and reserve budget for KV cache + prefix rings + scratch + LRU + overflow.
        let dev_info = device_query(sess.device_id())?;
        let kv_reserve_gb: f64 = std::env::var("ONECAT_EXL3_KV_RESERVE_GB")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(4.5);
        let lru_ovf_bytes = (n_local * EXL3_LRU_SLOTS + EXL3_OVF_SLOTS) * max_layout.payload_bytes
            + 64 * 1024 * 1024;
        let auto_vram_budget = (dev_info.free_vram_bytes as usize)
            .saturating_sub((kv_reserve_gb * 1_073_741_824.0) as usize)
            .saturating_sub(extra_vram_reserve_bytes)
            .saturating_sub(lru_ovf_bytes);
        let vram_budget_bytes = std::env::var("ONECAT_EXL3_VRAM_GB")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .map_or(auto_vram_budget, |gb| {
                ((gb.max(0.5) * 1_073_741_824.0) as usize).min(auto_vram_budget)
            });
        let pin_budget_gb: f64 = std::env::var("ONECAT_EXL3_PIN_GB")
            .ok()
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(14.0);
        let pin_budget_bytes = (pin_budget_gb.max(0.0) * 1_073_741_824.0) as usize;

        let freq_path = std::env::var("ONECAT_EXL3_FREQ_JSON")
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                let p = model_dir.join("expert_freq.json");
                p.is_file().then_some(p)
            });

        let plan = compute_exl3_global_tier_plan(
            freq_path.as_deref(),
            &layer_ids,
            &layer_k2,
            num_experts,
            vram_budget_bytes,
            pin_budget_bytes,
            hidden_size,
            inter_local,
            num_suh_projs,
        )?;

        let n_cpus = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(8);
        let (n_th, decode_th, cpu_ids) = resolve_zen4_cpu_pinning(rank, tp_size, n_cpus);
        let cpu_pool = Exl3CpuPool::new(n_th, decode_th, &cpu_ids)?;
        let doorbell = Exl3Doorbell::new(sess)?;
        cpu_pool.attach_doorbell(Some(&doorbell), EXL3_DOORBELL_SPIN_US)?;

        let d_gpu_bounce = sess.alloc_buffer(max_layout.slab_bytes)?;
        let mut h_pin_bounce = PinnedBuf::<u8>::zeroed(max_layout.slab_bytes)?;
        let mut layers = Vec::with_capacity(n_local);
        let mut rem_pin_bytes = pin_budget_bytes;

        for (li, &lid) in layer_ids.iter().enumerate() {
            let k2 = layer_k2[li];
            let layout = Exl3SlabLayout::compute(k2, num_suh_projs, hidden_size, inter_local)?;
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
            // Stage Hot VRAM experts into slots 0..n_hot.
            for (slot, &eid) in hot_ids.iter().enumerate() {
                pack_exl3_expert_slab_into(
                    &store,
                    lid,
                    eid,
                    i0,
                    i1,
                    &layout,
                    h_pin_bounce.as_mut_slice(),
                )?;
                let xfer = Exl3SlabTransferArgs {
                    host_slab: HostMutPtr::from_mut_slice(h_pin_bounce.as_mut_slice()),
                    host_pin_bounce: None,
                    gpu_bounce: DeviceMutPtr::from_buf(&d_gpu_bounce),
                    bank: gpu.mut_ptrs(),
                    sizes: gpu.sizes(),
                    slot: slot as i32,
                }
                .to_desc();
                ops_exl3::stage_slab_h2d(&xfer, stream)?;
                ops_mem::stream_sync(stream)?;
                slot_map_host[eid] = slot as i32;
            }

            // Pack cold experts into one contiguous per-layer host buffer (Pinned when budget allows).
            let cold_total_bytes = n_cold * layout.slab_bytes;
            let mut cold_slabs = if cold_total_bytes > 0 && cold_total_bytes <= rem_pin_bytes {
                match PinnedBuf::<u8>::zeroed(cold_total_bytes) {
                    Ok(buf) => {
                        rem_pin_bytes = rem_pin_bytes.saturating_sub(cold_total_bytes);
                        Exl3HostSlabs::Pinned(buf)
                    }
                    Err(_) => Exl3HostSlabs::Pageable(vec![0u8; cold_total_bytes]),
                }
            } else {
                Exl3HostSlabs::Pageable(vec![0u8; cold_total_bytes])
            };

            for (cidx, &eid) in cold_ids.iter().enumerate() {
                let off = cidx * layout.slab_bytes;
                let dst = &mut cold_slabs.as_mut_slice()[off..off + layout.slab_bytes];
                pack_exl3_expert_slab_into(&store, lid, eid, i0, i1, &layout, dst)?;
                slot_map_host[eid] = -((cidx as i32) + 1);
            }

            let d_slot_map = sess.alloc_buffer(num_experts * 4)?;
            d_slot_map.copy_from_host_slice(&slot_map_host, stream)?;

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
            }

            layers.push(Exl3LayerBank {
                global_layer_id: lid,
                layout,
                geom,
                n_hot,
                n_lru,
                n_cold,
                gpu,
                d_slot_map,
                slot_map_host,
                lru_owner_eid: vec![-1i32; n_lru],
                lru_last_tick: vec![0u64; n_lru],
                cold_slabs,
                cold_expert_ids: cold_ids.clone(),
                ema_hits: vec![0.0f32; num_experts],
                last_swap_round: 0,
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

        let prefill_w_elems = 3 * inter_local * hidden_size;
        let d_prefill_w_fp16 = sess.alloc_buffer(prefill_w_elems * 2)?;
        let d_prefill_x_rot =
            sess.alloc_buffer(num_suh_projs * EXL3_PREFILL_CHUNK_ROWS * hidden_size * 2)?;
        let d_prefill_gu = sess.alloc_buffer(2 * EXL3_PREFILL_CHUNK_ROWS * inter_local * 2)?;
        let d_prefill_inter = sess.alloc_buffer(EXL3_PREFILL_CHUNK_ROWS * inter_local * 2)?;
        let d_prefill_y_rot = sess.alloc_buffer(EXL3_PREFILL_CHUNK_ROWS * hidden_size * 2)?;
        let d_prefill_tidx = sess.alloc_buffer(EXL3_PREFILL_CHUNK_ROWS * 8)?;
        let d_prefill_rw = sess.alloc_buffer(EXL3_PREFILL_CHUNK_ROWS * 4)?;

        let h_topk_ids = PinnedBuf::<i32>::zeroed(max_step_tokens * top_k)?;
        let h_topk_weights = PinnedBuf::<f32>::zeroed(max_step_tokens * top_k)?;
        let h_x_fp16 = PinnedBuf::<u16>::zeroed(max_step_tokens * hidden_size)?;
        let h_cpu_out_fp32 = PinnedBuf::<f32>::zeroed(max_step_tokens * hidden_size)?;
        let d_cpu_out_fp32 = sess.alloc_buffer(max_step_tokens * hidden_size * 4)?;

        ops_mem::stream_sync(stream)?;
        let total_hot: usize = layers.iter().map(|l| l.n_hot).sum();
        let total_cold: usize = layers.iter().map(|l| l.n_cold).sum();
        let pinned_layers = layers.iter().filter(|l| l.cold_slabs.is_pinned()).count();
        info!(
            rank,
            tp_size,
            inter_local,
            total_hot,
            total_cold,
            pinned_layers,
            vram_gib = format_args!("{:.2}", plan.used_vram_bytes as f64 / 1_073_741_824.0),
            cold_gib = format_args!("{:.2}", plan.total_cold_bytes as f64 / 1_073_741_824.0),
            hot_hit_pct = format_args!("{:.1}%", plan.hot_hit_ratio * 100.0),
            cpu_threads = n_th,
            decode_threads = decode_th,
            avx512_bf16 = ops_exl3::cpu_has_avx512_bf16(),
            "loaded EXL3 tiered VRAM+RAM expert bank"
        );

        Ok(Self {
            rank,
            layers,
            ovf_gpu,
            d_gpu_bounce,
            h_pin_bounce,
            cpu_pool,
            doorbell,
            doorbell_max_tokens: std::env::var("ONECAT_EXL3_DOORBELL_MAX_TOKENS")
                .ok()
                .and_then(|s| s.trim().parse::<i32>().ok())
                .unwrap_or(EXL3_DOORBELL_DEFAULT_MAX_TOKENS)
                .clamp(1, EXL3_DUAL_LANE_MAX_TOKENS),
            doorbell_armed: false,
            last_seen_round: 0,
            lru_tick: 0,
            strata_round: 0,
            d_ws_x_rot,
            d_ws_partial,
            d_ws_inter_rot,
            d_route_slots,
            d_route_tokens,
            d_route_weights,
            d_tile_slot,
            d_tile_m,
            d_tile_routes,
            d_prefill_w_fp16,
            d_prefill_x_rot,
            d_prefill_gu,
            d_prefill_inter,
            d_prefill_y_rot,
            d_prefill_tidx,
            d_prefill_rw,
            h_topk_ids,
            h_topk_weights,
            h_x_fp16,
            h_cpu_out_fp32,
            d_cpu_out_fp32,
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

    /// Promotes a cold expert `eid` (at `cold_idx`) into a layer's LRU slot via `stage_slab_h2d`.
    pub(super) fn promote_cold_into_lru(
        &mut self,
        local_layer: usize,
        eid: usize,
        cold_idx: usize,
        stream: OnecatStream,
    ) -> Result<Option<i32>> {
        let layer = &mut self.layers[local_layer];
        let Some(lru_idx) = layer.pick_lru_victim() else {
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
        Ok(Some(gpu_slot as i32))
    }

    /// Drains the GPU-Doorbell seen ring (strictly when disarmed!) and applies Strata EMA promotions.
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
        if st.seen_round_seq == self.last_seen_round {
            return Ok(());
        }
        let mut buf = [0i32; 144];
        let mut seq = self.last_seen_round.wrapping_add(1);
        let max_drain = 8u32;
        let mut drained = 0u32;
        while drained < max_drain {
            self.strata_round = self.strata_round.wrapping_add(1);
            for layer in &mut self.layers {
                for v in &mut layer.ema_hits {
                    *v *= EXL3_STRATA_EMA_DECAY;
                }
                if let Ok((n_seen, _)) =
                    self.doorbell
                        .copy_seen(seq, layer.global_layer_id as i32, &mut buf)
                {
                    for &eid in &buf[..n_seen] {
                        if eid >= 0 && (eid as usize) < layer.ema_hits.len() {
                            layer.ema_hits[eid as usize] += 1.0;
                        }
                    }
                }
            }
            drained += 1;
            if seq == st.seen_round_seq {
                break;
            }
            seq = seq.wrapping_add(1);
        }
        self.last_seen_round = st.seen_round_seq;

        // Hysteresis-gated promotion: at most 1 expert per layer every 64 rounds.
        let mut promotions: Vec<(usize, usize, usize)> = Vec::new();
        for (li, layer) in self.layers.iter().enumerate() {
            if layer.n_lru == 0
                || self.strata_round.saturating_sub(layer.last_swap_round)
                    < EXL3_STRATA_HYSTERESIS_ROUNDS
            {
                continue;
            }
            let mut best_cold: Option<(f32, usize, usize)> = None;
            for (cidx, &eid) in layer.cold_expert_ids.iter().enumerate() {
                if layer.slot_map_host[eid] < 0 {
                    let score = layer.ema_hits[eid];
                    if score > 2.5 && best_cold.is_none_or(|(bs, _, _)| score > bs) {
                        best_cold = Some((score, eid, cidx));
                    }
                }
            }
            if let Some((_, eid, cidx)) = best_cold {
                promotions.push((li, eid, cidx));
            }
        }
        for (li, eid, cidx) in promotions {
            let _ = self.promote_cold_into_lru(li, eid, cidx, stream)?;
            self.layers[li].last_swap_round = self.strata_round;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zen4_tp4_pinning_assigns_disjoint_cores_and_asymmetric_decode_threads() {
        let mut all = Vec::new();
        for r in 0..4 {
            let (nth, dth, ids) = resolve_zen4_cpu_pinning(r, 4, 16);
            assert_eq!(nth, 4);
            assert_eq!(dth, if r < 2 { 4 } else { 2 });
            assert_eq!(ids.len(), 4);
            all.extend(ids);
        }
        all.sort_unstable();
        assert_eq!(all, (0..16).collect::<Vec<i32>>());
    }
}
