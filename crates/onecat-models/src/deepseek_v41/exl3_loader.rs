// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — DeepSeek-V4.1 EXL3 Shared Safetensors Store, Parallel Slab Loader,
// and Tiered Bank Loader Helper.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe_exl3::{self as ops_exl3, Exl3SlabTransferArgs};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, HostMutPtr, OnecatStream, PinnedBuf, Session};
use onecat_plan::ModelConfig;
use onecat_plan::model_config::ModelSources;
use onecat_weights::{Exl3SlabLayout, RawSafetensorsStore, pack_exl3_expert_slab_with_scratch};
use serde_json::Value;

use super::exl3_bank::{EXL3_H2D_RING_SLOTS, Exl3GpuSlotBank, Exl3TieredBank};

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

/// Conditionally loads the per-rank tiered EXL3 expert bank when running in EXL3 hybrid mode.
#[allow(clippy::too_many_arguments)]
pub(super) fn maybe_load_exl3_bank(
    is_exl3_hybrid: bool,
    sess: &Session,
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
