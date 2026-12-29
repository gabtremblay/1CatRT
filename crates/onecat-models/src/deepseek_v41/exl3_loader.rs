// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — DeepSeek-V4.1 EXL3 Shared Safetensors Store, Parallel Slab Loader,
// and Tiered Bank Loader Helper.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe_exl3::{self as ops_exl3, Exl3SlabTransferArgs};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, HostMutPtr, OnecatDtype, OnecatStream, PinnedBuf,
    Session,
};
use onecat_plan::ModelConfig;
use onecat_plan::model_config::ModelSources;
use onecat_weights::{
    Exl3SlabLayout, Exl3TierPlan, RawSafetensorsStore, compute_exl3_global_tier_plan,
    pack_exl3_expert_slab_with_scratch,
};
use serde_json::Value;

use super::exl3_bank::{
    EXL3_DUAL_LANE_MAX_TOKENS, EXL3_H2D_RING_SLOTS, EXL3_LRU_SLOTS, EXL3_OVF_SLOTS,
    EXL3_PREFILL_CHUNK_ROWS, Exl3GpuSlotBank, Exl3TieredBank,
};

pub(super) const EXL3_DEFAULT_KV_RESERVE_GB: f64 = 0.57;
pub(super) const EXL3_DEFAULT_HOST_RESERVE_GB: f64 = 24.0;
const EXL3_FALLBACK_PIN_GB: f64 = 16.5;
const EXL3_SCRATCH_ALLOC_PAD_BYTES: usize = 16 * 1024 * 1024;

type SharedExl3StoreEntry = (PathBuf, Arc<RawSafetensorsStore>);

static SHARED_EXL3_STORE: OnceLock<Mutex<Option<SharedExl3StoreEntry>>> = OnceLock::new();

/// Shares one parsed `RawSafetensorsStore` across all local TP ranks to avoid 4x header parses.
pub(super) fn shared_exl3_store(model_dir: &Path) -> Result<Arc<RawSafetensorsStore>> {
    let cell = SHARED_EXL3_STORE.get_or_init(|| Mutex::new(None));
    let mut guard = cell
        .lock()
        .map_err(|_| anyhow::anyhow!("SHARED_EXL3_STORE mutex poisoned"))?;
    if let Some((cached_dir, store)) = guard.as_ref()
        && cached_dir == model_dir
    {
        return Ok(Arc::clone(store));
    }
    let store = Arc::new(RawSafetensorsStore::open(model_dir)?);
    *guard = Some((model_dir.to_path_buf(), Arc::clone(&store)));
    Ok(store)
}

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

/// Resolves an optional calibrated expert-frequency JSON for global hits/byte tiering.
pub(super) fn resolve_exl3_freq_path(model_dir: &Path) -> Option<PathBuf> {
    let env_freq = std::env::var("ONECAT_EXL3_FREQ_JSON")
        .ok()
        .map(|s| PathBuf::from(s.trim()));
    let engram_freq = std::env::var("ONECAT_ENGRAM_DIR")
        .ok()
        .map(|s| PathBuf::from(s.trim()).join("expert_frequencies_131k.json"));
    let candidates = [
        env_freq,
        Some(model_dir.join("expert_freq.json")),
        Some(model_dir.join("expert_frequencies_131k.json")),
        engram_freq,
    ];
    candidates.into_iter().flatten().find(|p| p.is_file())
}

/// Packs one layer's hot experts via 4-slot overlapped H2D ring and cold experts across 2 threads.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_exl3_layer_slabs(
    store: &RawSafetensorsStore,
    lid: usize,
    i0: usize,
    i1: usize,
    layout: &Exl3SlabLayout,
    max_slab_bytes: usize,
    hot_ids: &[usize],
    cold_ids: &[usize],
    gpu: &Exl3GpuSlotBank,
    d_gpu_bounce: &DeviceBuffer,
    h_pin_bounce: &mut PinnedBuf<u8>,
    cold_slabs: &mut [u8],
    slot_map_host: &mut [i32],
    scratch: &mut Vec<u8>,
    stream: OnecatStream,
) -> Result<()> {
    let gpu_mut = gpu.mut_ptrs();
    let gpu_sizes = gpu.sizes();
    for (slot, &eid) in hot_ids.iter().enumerate() {
        let r = slot % EXL3_H2D_RING_SLOTS;
        if slot >= EXL3_H2D_RING_SLOTS && r == 0 {
            ops_mem::stream_sync(stream)?;
        }
        let ring_off = r * max_slab_bytes;
        let pin_slice = &mut h_pin_bounce.as_mut_slice()[ring_off..ring_off + layout.slab_bytes];
        pack_exl3_expert_slab_with_scratch(store, lid, eid, i0, i1, layout, pin_slice, scratch)?;
        let xfer = Exl3SlabTransferArgs {
            host_slab: HostMutPtr::from_mut_slice(pin_slice),
            host_pin_bounce: None,
            gpu_bounce: DeviceMutPtr::from_buf_offset(d_gpu_bounce, ring_off),
            bank: gpu_mut,
            sizes: gpu_sizes,
            slot: slot as i32,
        }
        .to_desc();
        ops_exl3::stage_slab_h2d(&xfer, stream)?;
        slot_map_host[eid] = slot as i32;
    }
    if !hot_ids.is_empty() {
        ops_mem::stream_sync(stream)?;
    }

    let n_cold = cold_ids.len();
    for (cidx, &eid) in cold_ids.iter().enumerate() {
        slot_map_host[eid] = -((cidx as i32) + 1);
    }
    if n_cold == 0 {
        return Ok(());
    }
    let split = n_cold / 2;
    if split == 0 {
        for (cidx, &eid) in cold_ids.iter().enumerate() {
            let off = cidx * layout.slab_bytes;
            let dst = &mut cold_slabs[off..off + layout.slab_bytes];
            pack_exl3_expert_slab_with_scratch(store, lid, eid, i0, i1, layout, dst, scratch)?;
        }
        return Ok(());
    }
    let (left_ids, right_ids) = cold_ids.split_at(split);
    let (left_buf, right_buf) = cold_slabs.split_at_mut(split * layout.slab_bytes);
    let (res_l, res_r) = std::thread::scope(|s| {
        let h_r = s.spawn(move || -> Result<()> {
            let mut sc = Vec::with_capacity(4 * 1024 * 1024);
            for (i, &eid) in right_ids.iter().enumerate() {
                let off = i * layout.slab_bytes;
                pack_exl3_expert_slab_with_scratch(
                    store,
                    lid,
                    eid,
                    i0,
                    i1,
                    layout,
                    &mut right_buf[off..off + layout.slab_bytes],
                    &mut sc,
                )?;
            }
            Ok(())
        });
        let mut r_l = Ok(());
        for (i, &eid) in left_ids.iter().enumerate() {
            let off = i * layout.slab_bytes;
            if let Err(e) = pack_exl3_expert_slab_with_scratch(
                store,
                lid,
                eid,
                i0,
                i1,
                layout,
                &mut left_buf[off..off + layout.slab_bytes],
                scratch,
            ) {
                r_l = Err(e);
                break;
            }
        }
        let r_r = h_r
            .join()
            .unwrap_or_else(|_| Err(anyhow::anyhow!("EXL3 cold slab worker panicked")));
        (r_l, r_r)
    });
    res_l?;
    res_r?;
    Ok(())
}

/// Parses Linux `/proc/meminfo` text and returns `MemAvailable` (fallback `MemTotal`) in bytes.
pub(super) fn parse_proc_meminfo_bytes(raw: &str) -> Option<usize> {
    let mut mem_avail_kib: Option<u64> = None;
    let mut mem_total_kib: Option<u64> = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            mem_avail_kib = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemTotal:") {
            mem_total_kib = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    let kib = mem_avail_kib.or(mem_total_kib)?;
    usize::try_from(kib.saturating_mul(1024)).ok()
}

/// Reads host available RAM from `/proc/meminfo` (returns `None` on non-Linux / unreadable procfs).
pub(super) fn read_host_mem_available_bytes() -> Option<usize> {
    let raw = fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo_bytes(&raw)
}

/// Estimates CUDA GPU page-table VRAM overhead for `cudaHostRegister` pinned cold slabs.
#[inline]
pub(super) fn estimate_pin_pt_reserve_bytes(pin_budget_bytes: usize) -> usize {
    if pin_budget_bytes == 0 {
        return 0;
    }
    ((pin_budget_bytes / 1024) + 32 * 1024 * 1024).clamp(32 * 1024 * 1024, 80 * 1024 * 1024)
}

/// Computes exact VRAM needed by all post-plan EXL3 buffers (`d_gpu_bounce`, `ovf_gpu`,
/// packed `d_slot_maps`, decode/doorbell scratch, and prefill cuBLAS scratch) plus a small
/// allocator rounding pad.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_post_plan_scratch_bytes(
    n_local: usize,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    inter_local: usize,
    num_suh_projs: usize,
    max_step_tokens: usize,
    max_layout: &Exl3SlabLayout,
    has_cold: bool,
) -> usize {
    let align256 = |x: usize| (x + 255) & !255;
    let bounce = (EXL3_H2D_RING_SLOTS + 2) * max_layout.slab_bytes;
    let ovf = if has_cold {
        Exl3GpuSlotBank::total_bytes(max_layout, EXL3_OVF_SLOTS)
    } else {
        0
    };
    let slot_maps = n_local * align256(num_experts * 4);
    let max_routes = (EXL3_DUAL_LANE_MAX_TOKENS as usize) * top_k;
    let dec_ws = max_routes * num_suh_projs * hidden_size * 2
        + 4 * max_routes * 2 * inter_local * 4
        + max_routes * inter_local * 2
        + max_routes * (4 + 8 + 4 + 4 + 4 + 16);
    let pref_ws = 3 * inter_local * hidden_size * 2
        + num_suh_projs * EXL3_PREFILL_CHUNK_ROWS * hidden_size * 2
        + 2 * EXL3_PREFILL_CHUNK_ROWS * inter_local * 2
        + EXL3_PREFILL_CHUNK_ROWS * inter_local * 2
        + EXL3_PREFILL_CHUNK_ROWS * hidden_size * 2
        + max_step_tokens * top_k * (8 + 4)
        + max_step_tokens * 4;
    bounce + ovf + slot_maps + dec_ws + pref_ws + EXL3_SCRATCH_ALLOC_PAD_BYTES
}

/// Computes this rank's host pinned-RAM budget proportionally to each rank's cold slab footprint
/// while keeping at least `host_reserve_bytes` of OS/runtime headroom.
pub(super) fn compute_proportional_pin_budget(
    my_cold_bytes: usize,
    all_cold_bytes: &[usize],
    host_avail_bytes: Option<usize>,
    host_reserve_bytes: usize,
    env_override_bytes: Option<usize>,
) -> usize {
    if let Some(ov) = env_override_bytes {
        return ov;
    }
    let Some(avail_ram) = host_avail_bytes else {
        return (EXL3_FALLBACK_PIN_GB * 1_073_741_824.0) as usize;
    };
    let avail_pin = avail_ram.saturating_sub(host_reserve_bytes);
    let sum_cold = all_cold_bytes
        .iter()
        .copied()
        .fold(0usize, usize::saturating_add);
    if avail_pin == 0 || sum_cold == 0 || my_cold_bytes == 0 {
        return 0;
    }
    if sum_cold <= avail_pin {
        let slack = ((avail_pin - sum_cold) / all_cold_bytes.len().max(1)).min(64 * 1024 * 1024);
        my_cold_bytes.saturating_add(slack)
    } else {
        ((avail_pin as u128 * my_cold_bytes as u128) / (sum_cold as u128)) as usize
    }
}

/// Exchanges each TP rank's estimated cold footprint and pre-pinning host `MemAvailable` via
/// `tp_comm` so all ranks agree on a single pre-pinning RAM snapshot and split proportionally.
#[allow(clippy::too_many_arguments)]
fn sync_tp_cold_and_ram(
    sess: &Session,
    tp_comm: Option<&Comm>,
    tp_size: usize,
    my_cold_bytes: usize,
    my_avail_ram_bytes: Option<usize>,
    stream: OnecatStream,
) -> Result<(Vec<usize>, Option<usize>)> {
    let Some(comm) = tp_comm else {
        return Ok((vec![my_cold_bytes], my_avail_ram_bytes));
    };
    if tp_size <= 1 {
        return Ok((vec![my_cold_bytes], my_avail_ram_bytes));
    }
    const MIB: f64 = 1_048_576.0;
    let payload = [
        (my_cold_bytes as f64 / MIB) as f32,
        my_avail_ram_bytes.map_or(-1.0f32, |b| (b as f64 / MIB) as f32),
        0.0f32,
        0.0f32,
    ];
    let d_send = sess.alloc_buffer(std::mem::size_of_val(&payload))?;
    let d_recv = sess.alloc_buffer(std::mem::size_of_val(&payload) * tp_size)?;
    d_send.copy_from_host_slice(&payload, stream)?;
    ops_comm::all_gather(
        comm,
        DevicePtr::from_buf(&d_send),
        DeviceMutPtr::from_buf(&d_recv),
        4,
        OnecatDtype::ONECAT_DTYPE_FP32,
        stream,
    )?;
    let mut gathered = vec![0.0f32; 4 * tp_size];
    ops_mem::memcpy_d2h_slice_async(&mut gathered, DevicePtr::from_buf(&d_recv), stream)?;
    ops_mem::stream_sync(stream)?;

    let mut all_cold = Vec::with_capacity(tp_size);
    let mut min_avail: Option<usize> = None;
    for r in 0..tp_size {
        let cold_b = ((gathered[r * 4].max(0.0) as f64) * MIB).round() as usize;
        all_cold.push(cold_b);
        let ram_mib = gathered[r * 4 + 1];
        if ram_mib >= 0.0 {
            let ram_b = ((ram_mib as f64) * MIB).round() as usize;
            min_avail = Some(min_avail.map_or(ram_b, |cur| cur.min(ram_b)));
        }
    }
    Ok((all_cold, min_avail))
}

pub(super) struct ConvergedExl3Plan {
    pub(super) plan: Exl3TierPlan,
    pub(super) pin_budget_bytes: usize,
    pub(super) kv_reserve_gb: f64,
    pub(super) total_lru_slots: usize,
}

/// Runs fixed-point 2-pass LRU convergence + cross-rank smart pin-budget coordination so:
/// 1. Layers that fit 100% hot (`n_cold == 0`) immediately donate their 9 LRU slots to Hot VRAM.
/// 2. Default host pin budget auto-sizes from `/proc/meminfo` (keeping >= 24 GiB OS headroom)
///    and splits proportionally to each rank's cold slab bytes (`ONECAT_EXL3_PIN_GB` overrides).
/// 3. Exact post-plan scratch + proportional `pin_pt` accounting replaces blind fudge factors.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve_exl3_tier_plan_converged(
    sess: &Session,
    tp_comm: Option<&Comm>,
    tp_size: usize,
    freq_path: Option<&Path>,
    layer_ids: &[usize],
    layer_k2: &[usize],
    layouts: &[Exl3SlabLayout],
    max_layout: &Exl3SlabLayout,
    num_experts: usize,
    top_k: usize,
    hidden_size: usize,
    inter_local: usize,
    num_suh_projs: usize,
    max_step_tokens: usize,
    free_vram_bytes: usize,
    extra_vram_reserve_bytes: usize,
    stream: OnecatStream,
) -> Result<ConvergedExl3Plan> {
    let kv_reserve_gb: f64 = std::env::var("ONECAT_EXL3_KV_RESERVE_GB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(EXL3_DEFAULT_KV_RESERVE_GB)
        .max(0.0);
    let kv_reserve_bytes = (kv_reserve_gb * 1_073_741_824.0) as usize;
    let host_reserve_gb: f64 = std::env::var("ONECAT_EXL3_HOST_RESERVE_GB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .unwrap_or(EXL3_DEFAULT_HOST_RESERVE_GB)
        .max(4.0);
    let host_reserve_bytes = (host_reserve_gb * 1_073_741_824.0) as usize;
    let env_pin_override: Option<usize> = std::env::var("ONECAT_EXL3_PIN_GB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|gb| (gb.max(0.0) * 1_073_741_824.0) as usize);
    let env_vram_cap: Option<usize> = std::env::var("ONECAT_EXL3_VRAM_GB")
        .ok()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .map(|gb| (gb.max(0.5) * 1_073_741_824.0) as usize);

    let run_fixed_point = |pin_budget_bytes: usize,
                           pin_pt_reserve: usize|
     -> Result<(Exl3TierPlan, usize)> {
        let mut lru_and_bank_overhead: usize = layouts
            .iter()
            .map(|l| l.payload_bytes * EXL3_LRU_SLOTS)
            .sum();
        let mut has_cold = true;
        let mut last_plan: Option<Exl3TierPlan> = None;
        let mut last_lru_slots = layouts.len() * EXL3_LRU_SLOTS;

        for _ in 0..3 {
            let scratch_bytes = compute_post_plan_scratch_bytes(
                layouts.len(),
                num_experts,
                top_k,
                hidden_size,
                inter_local,
                num_suh_projs,
                max_step_tokens,
                max_layout,
                has_cold,
            );
            let auto_vram = free_vram_bytes
                .saturating_sub(kv_reserve_bytes)
                .saturating_sub(extra_vram_reserve_bytes)
                .saturating_sub(pin_pt_reserve)
                .saturating_sub(lru_and_bank_overhead)
                .saturating_sub(scratch_bytes);
            let vram_budget = env_vram_cap.map_or(auto_vram, |cap| cap.min(auto_vram));

            let plan = compute_exl3_global_tier_plan(
                freq_path,
                layer_ids,
                layer_k2,
                num_experts,
                vram_budget,
                pin_budget_bytes,
                hidden_size,
                inter_local,
                num_suh_projs,
            )?;

            let mut actual_bank_total = 0usize;
            let mut total_lru = 0usize;
            for (li, layout) in layouts.iter().enumerate() {
                let n_hot = plan.hot_ids[li].len();
                let n_cold = plan.cold_ids[li].len();
                let n_lru = if n_cold > 0 {
                    EXL3_LRU_SLOTS.min(n_cold)
                } else {
                    0
                };
                total_lru += n_lru;
                actual_bank_total += Exl3GpuSlotBank::total_bytes(layout, (n_hot + n_lru).max(1));
            }
            let next_overhead = actual_bank_total.saturating_sub(plan.used_vram_bytes);
            let next_has_cold = plan.total_cold_bytes > 0;
            let converged = next_has_cold == has_cold
                && next_overhead.abs_diff(lru_and_bank_overhead) < 4 * 1024 * 1024;
            lru_and_bank_overhead = next_overhead;
            has_cold = next_has_cold;
            last_lru_slots = total_lru;
            last_plan = Some(plan);
            if converged {
                break;
            }
        }
        let plan = last_plan.ok_or_else(|| anyhow::anyhow!("EXL3 tier plan loop empty"))?;
        Ok((plan, last_lru_slots))
    };

    // Pass A: estimate per-rank cold footprint before host pinning starts.
    let init_pin = env_pin_override.unwrap_or((EXL3_FALLBACK_PIN_GB * 1_073_741_824.0) as usize);
    let init_pt = estimate_pin_pt_reserve_bytes(init_pin);
    let (est_plan, _) = run_fixed_point(init_pin, init_pt)?;

    // Synchronize all TP ranks on a single pre-pinning host RAM snapshot + proportional split.
    let my_avail_ram = read_host_mem_available_bytes();
    let (all_cold, synced_avail_ram) = sync_tp_cold_and_ram(
        sess,
        tp_comm,
        tp_size,
        est_plan.total_cold_bytes,
        my_avail_ram,
        stream,
    )?;
    let pin_budget_bytes = compute_proportional_pin_budget(
        est_plan.total_cold_bytes,
        &all_cold,
        synced_avail_ram,
        host_reserve_bytes,
        env_pin_override,
    );
    let final_pt = estimate_pin_pt_reserve_bytes(pin_budget_bytes);

    // Pass B: finalize tier plan with exact rank pin budget and proportional page-table reserve.
    let (plan, total_lru_slots) = run_fixed_point(pin_budget_bytes, final_pt)?;
    Ok(ConvergedExl3Plan {
        plan,
        pin_budget_bytes,
        kv_reserve_gb,
        total_lru_slots,
    })
}

/// Conditionally loads the per-rank tiered EXL3 expert bank when running in EXL3 hybrid mode.
#[allow(clippy::too_many_arguments)]
pub(super) fn maybe_load_exl3_bank(
    is_exl3_hybrid: bool,
    sess: &Session,
    tp_comm: Option<&Comm>,
    model_cfg: &ModelConfig,
    rank: usize,
    tp_size: usize,
    start_layer: usize,
    end_layer: usize,
    hidden_size: i32,
    num_experts: i32,
    top_k: i32,
    max_step_tokens: usize,
    extra_vram_reserve_bytes: usize,
    stream: OnecatStream,
) -> Result<Option<Exl3TieredBank>> {
    if !is_exl3_hybrid {
        return Ok(None);
    }
    let exl3_dir = resolve_exl3_source_dir(&model_cfg.sources)
        .ok_or_else(|| anyhow::anyhow!("EXL3 hybrid mode requires source safetensors dir"))?;
    let bank = Exl3TieredBank::load(
        sess,
        tp_comm,
        &exl3_dir,
        rank,
        tp_size,
        start_layer,
        end_layer,
        hidden_size as usize,
        model_cfg.moe_intermediate_size.max(2304),
        num_experts as usize,
        top_k as usize,
        max_step_tokens,
        extra_vram_reserve_bytes,
        stream,
    )?;
    Ok(Some(bank))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_proc_meminfo_prefers_mem_available_and_falls_back_to_total() {
        let sample = "MemTotal:       129527176 kB\nMemFree:         5000000 kB\nMemAvailable:   118000000 kB\n";
        assert_eq!(parse_proc_meminfo_bytes(sample), Some(118_000_000 * 1024));
        let fallback = "MemTotal:       64000000 kB\n";
        assert_eq!(parse_proc_meminfo_bytes(fallback), Some(64_000_000 * 1024));
    }

    #[test]
    fn proportional_pin_budget_auto_pins_100pct_when_room_and_splits_when_tight() {
        let gib = 1_073_741_824usize;
        let reserve = 24 * gib;
        // 2.50 bpw on 123 GiB host: 23.7 + 23.7 + 14.7 + 14.7 = 76.8 GiB <= 99 GiB -> all pinned.
        let colds_25 = [24 * gib, 24 * gib, 15 * gib, 15 * gib];
        let b0 =
            compute_proportional_pin_budget(colds_25[0], &colds_25, Some(123 * gib), reserve, None);
        let b2 =
            compute_proportional_pin_budget(colds_25[2], &colds_25, Some(123 * gib), reserve, None);
        assert!(b0 >= colds_25[0]);
        assert!(b2 >= colds_25[2]);

        // 2.92 bpw on 123 GiB host: 32 + 32 + 24 + 24 = 112 GiB > 99 GiB -> proportional split.
        let colds_29 = [32 * gib, 32 * gib, 24 * gib, 24 * gib];
        let p0 =
            compute_proportional_pin_budget(colds_29[0], &colds_29, Some(123 * gib), reserve, None);
        let p2 =
            compute_proportional_pin_budget(colds_29[2], &colds_29, Some(123 * gib), reserve, None);
        assert!(p0 > p2);
        assert!(2 * p0 + 2 * p2 <= 99 * gib);

        // Explicit env override always wins.
        let ov = compute_proportional_pin_budget(
            colds_25[0],
            &colds_25,
            Some(123 * gib),
            reserve,
            Some(10 * gib),
        );
        assert_eq!(ov, 10 * gib);
    }

    #[test]
    fn pin_pt_reserve_scales_with_pin_budget() {
        let gib = 1_073_741_824usize;
        assert_eq!(estimate_pin_pt_reserve_bytes(0), 0);
        let pt15 = estimate_pin_pt_reserve_bytes(15 * gib);
        let pt24 = estimate_pin_pt_reserve_bytes(24 * gib);
        assert!(pt24 > pt15);
        assert!(pt15 >= 32 * 1024 * 1024 && pt24 <= 160 * 1024 * 1024);
    }
}
