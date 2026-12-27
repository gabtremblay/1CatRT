// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — DeepSeek-V4.1 EXL3 Dual-Lane Prefill (GPU cuBLAS TensorCore + Async AVX-512 BF16),
// Shared Safetensors Store, Parallel Slab Loader, and Tiered Bank Loader Helper.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe_exl3::{
    self as ops_exl3, Exl3CpuJobArgs, Exl3PrefillEpilogueArgs, Exl3SlabTransferArgs,
    make_prefill_gather_desc, make_prefill_scatter_desc, make_reconstruct_desc,
};
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, HostMutPtr, HostPtr, OnecatGemmFp16Desc, OnecatStream,
    PinnedBuf, Session,
};
use onecat_plan::ModelConfig;
use onecat_plan::model_config::ModelSources;
use onecat_weights::{Exl3SlabLayout, RawSafetensorsStore, pack_exl3_expert_slab_with_scratch};
use serde_json::Value;

use super::DeepseekV41Rank;
use super::exl3_bank::{
    EXL3_H2D_RING_SLOTS, EXL3_OVF_SLOTS, EXL3_PREFILL_CHUNK_ROWS, Exl3GpuSlotBank, Exl3TieredBank,
};
use super::types::DSV41_SWIGLU_LIMIT;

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

impl DeepseekV41Rank {
    /// Regime 3 (`n > 24`): Dual-Lane Prefill (GPU cuBLAS TensorCore + Balanced Async AVX-512).
    pub(super) fn run_exl3_dual_lane_prefill(
        &mut self,
        sess: &Session,
        local_layer: usize,
        x_in_ptr: DevicePtr,
        out_fp32_ptr: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let bank = self
            .exl3_bank
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("EXL3 bank not initialized"))?;
        bank.set_doorbell_armed(false)?;

        let n = num_tokens as usize;
        let k = self.top_k as usize;
        let h = self.hidden_size as usize;
        let n_routes_total = n * k;

        ops_mem::memcpy_d2h_slice_async(
            &mut bank.h_topk_ids.as_mut_slice()[..n_routes_total],
            DevicePtr::from_buf(&self.d_expert_ids),
            stream,
        )?;
        ops_mem::memcpy_d2h_slice_async(
            &mut bank.h_topk_weights.as_mut_slice()[..n_routes_total],
            DevicePtr::from_buf(&self.d_expert_weights),
            stream,
        )?;
        ops_mem::memcpy_d2h_slice_async(
            &mut bank.h_x_fp16.as_mut_slice()[..n * h],
            x_in_ptr,
            stream,
        )?;
        ops_mem::stream_sync(stream)?;

        let mut by_expert: HashMap<usize, (Vec<i64>, Vec<f32>)> = HashMap::new();
        {
            let ids = &bank.h_topk_ids.as_slice()[..n_routes_total];
            let ws = &bank.h_topk_weights.as_slice()[..n_routes_total];
            for t in 0..n {
                for j in 0..k {
                    let idx = t * k + j;
                    let eid = ids[idx];
                    if eid >= 0 && (eid as usize) < (self.num_experts as usize) {
                        let entry = by_expert.entry(eid as usize).or_default();
                        entry.0.push(t as i64);
                        entry.1.push(ws[idx]);
                    }
                }
            }
        }

        let total_active = by_expert.len();
        let cpu_cap = (total_active / 6).clamp(8, 48);
        let cpu_has_bf16 = ops_exl3::cpu_has_avx512_bf16();
        let mut gpu_hot_list: Vec<(i32, Vec<i64>, Vec<f32>)> = Vec::new();
        let mut cold_all: Vec<(usize, Vec<i64>, Vec<f32>)> = Vec::new();
        {
            let layer = &bank.layers[local_layer];
            let mut eids: Vec<usize> = by_expert.keys().copied().collect();
            eids.sort_unstable();
            for eid in eids {
                let Some((toks, rws)) = by_expert.remove(&eid) else {
                    continue;
                };
                let s = layer.slot_map_host[eid];
                if s >= 0 {
                    gpu_hot_list.push((s, toks, rws));
                } else {
                    cold_all.push(((-(s + 1)) as usize, toks, rws));
                }
            }
        }

        // Send up to `cpu_cap` medium-sized cold experts (`4 <= m <= 24`) to Zen 4 AVX-512 so CPU
        // overlaps cleanly with GPU Tensor Cores without becoming the prefill bottleneck.
        let mut gpu_cold_stage_list: Vec<(usize, Vec<i64>, Vec<f32>)> = Vec::new();
        let mut cold_toks = Vec::new();
        let mut cold_cidxs = Vec::new();
        let mut cold_ws = Vec::new();
        let mut cpu_experts_assigned = 0usize;
        for (cidx, toks, rws) in cold_all {
            if cpu_has_bf16 && cpu_experts_assigned < cpu_cap && toks.len() >= 4 && toks.len() <= 24
            {
                cpu_experts_assigned += 1;
                for (&t, &w) in toks.iter().zip(rws.iter()) {
                    cold_toks.push(t as i32);
                    cold_cidxs.push(cidx as i32);
                    cold_ws.push(w);
                }
            } else {
                gpu_cold_stage_list.push((cidx, toks, rws));
            }
        }

        let has_cpu_cold = !cold_toks.is_empty();
        if has_cpu_cold {
            let layer = &bank.layers[local_layer];
            let job = Exl3CpuJobArgs {
                out_fp32: HostMutPtr::from_mut_slice(
                    &mut bank.h_cpu_out_fp32.as_mut_slice()[..n * h],
                ),
                x_fp16: HostPtr::from_slice(&bank.h_x_fp16.as_slice()[..n * h]),
                route_tok_idx: &cold_toks,
                route_cold_idx: &cold_cidxs,
                route_weights: &cold_ws,
                cold_packed: HostPtr::from_slice(layer.cold_slabs.as_slice()),
                slab_bytes: layer.layout.slab_bytes,
                num_tokens,
                num_cold: layer.n_cold as i32,
                geom: layer.geom,
                offsets: layer.offsets(),
            }
            .to_desc()?;
            bank.cpu_pool.submit(&job)?;
        }

        // Pack ALL GPU experts' token indices & weights into pinned memory once -> ONE async H2D!
        let mut gpu_hot_spans: Vec<(i32, usize, usize)> = Vec::with_capacity(gpu_hot_list.len());
        let mut gpu_cold_spans: Vec<(usize, usize, usize)> =
            Vec::with_capacity(gpu_cold_stage_list.len());
        let mut cursor = 0usize;
        {
            let h_tidx = bank.h_prefill_tidx.as_mut_slice();
            let h_rw = bank.h_prefill_rw.as_mut_slice();
            for (slot, toks, rws) in &gpu_hot_list {
                let len = toks.len();
                h_tidx[cursor..cursor + len].copy_from_slice(toks);
                h_rw[cursor..cursor + len].copy_from_slice(rws);
                gpu_hot_spans.push((*slot, cursor, len));
                cursor += len;
            }
            for (cidx, toks, rws) in &gpu_cold_stage_list {
                let len = toks.len();
                h_tidx[cursor..cursor + len].copy_from_slice(toks);
                h_rw[cursor..cursor + len].copy_from_slice(rws);
                gpu_cold_spans.push((*cidx, cursor, len));
                cursor += len;
            }
        }
        if cursor > 0 {
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf(&bank.d_prefill_tidx),
                &bank.h_prefill_tidx.as_slice()[..cursor],
                stream,
            )?;
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf(&bank.d_prefill_rw),
                &bank.h_prefill_rw.as_slice()[..cursor],
                stream,
            )?;
        }

        ops_mem::memset_async(out_fp32_ptr, 0, n * h * 4, stream)?;

        // Process GPU hot experts via reconstruct_fp16 + cuBLAS Tensor Cores (zero syncs!).
        for &(slot, span_off, span_len) in &gpu_hot_spans {
            Self::run_prefill_one_gpu_slot(
                sess,
                bank,
                local_layer,
                slot,
                false,
                x_in_ptr,
                out_fp32_ptr,
                span_off,
                span_len,
                stream,
            )?;
        }

        // Stage remaining cold experts into rotating overflow slots using the 4-slot bounce ring.
        if bank.ovf_gpu.is_some() {
            let max_slab = bank.max_slab_bytes;
            for (idx, &(cidx, span_off, span_len)) in gpu_cold_spans.iter().enumerate() {
                let ovf_slot = (idx % EXL3_OVF_SLOTS) as i32;
                let ring_slot = idx % EXL3_H2D_RING_SLOTS;
                if idx >= EXL3_H2D_RING_SLOTS && ring_slot == 0 {
                    ops_mem::stream_sync(stream)?;
                }
                let ring_off = ring_slot * max_slab;
                {
                    let ovf = bank
                        .ovf_gpu
                        .as_ref()
                        .ok_or_else(|| anyhow::anyhow!("EXL3 overflow bank missing"))?;
                    let layer = &mut bank.layers[local_layer];
                    let off = cidx * layer.layout.slab_bytes;
                    let is_pinned = layer.cold_slabs.is_pinned();
                    let slab_slice =
                        &mut layer.cold_slabs.as_mut_slice()[off..off + layer.layout.slab_bytes];
                    let pin_bounce = if is_pinned {
                        None
                    } else {
                        Some(HostMutPtr::from_mut_slice(
                            &mut bank.h_pin_bounce.as_mut_slice()
                                [ring_off..ring_off + layer.layout.slab_bytes],
                        ))
                    };
                    let xfer = Exl3SlabTransferArgs {
                        host_slab: HostMutPtr::from_mut_slice(slab_slice),
                        host_pin_bounce: pin_bounce,
                        gpu_bounce: DeviceMutPtr::from_buf_offset(&bank.d_gpu_bounce, ring_off),
                        bank: ovf.mut_ptrs(),
                        sizes: layer.gpu.sizes(),
                        slot: ovf_slot,
                    }
                    .to_desc();
                    ops_exl3::stage_slab_h2d(&xfer, stream)?;
                }
                Self::run_prefill_one_gpu_slot(
                    sess,
                    bank,
                    local_layer,
                    ovf_slot,
                    true,
                    x_in_ptr,
                    out_fp32_ptr,
                    span_off,
                    span_len,
                    stream,
                )?;
            }
        }

        if has_cpu_cold {
            let _cpu_ms = bank.cpu_pool.wait()?;
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf(&bank.d_cpu_out_fp32),
                &bank.h_cpu_out_fp32.as_slice()[..n * h],
                stream,
            )?;
            ops_exl3::add_fp32_inplace(
                out_fp32_ptr,
                DevicePtr::from_buf(&bank.d_cpu_out_fp32),
                (n * h) as i64,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_one_gpu_slot(
        sess: &Session,
        bank: &Exl3TieredBank,
        local_layer: usize,
        slot: i32,
        use_ovf: bool,
        x_in_ptr: DevicePtr,
        out_fp32_ptr: DeviceMutPtr,
        span_off: usize,
        span_len: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let layer = &bank.layers[local_layer];
        let gpu_bank = if use_ovf {
            bank.ovf_gpu
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("EXL3 overflow bank missing"))?
        } else {
            &layer.gpu
        };
        let layout = layer.layout;
        let s = slot as usize;
        let h = layout.hidden_size as i32;
        let inter = layout.inter_local as i32;
        let k2 = layout.k2 as i32;
        let sp = layout.num_suh_projs as i32;
        let kb_w13 = h / 16;
        let nb_w13 = inter / 16;
        let half_w13_bytes = layout.b0 / 2;

        let w1_tr = DevicePtr::from_buf_offset(&gpu_bank.w13_trellis, s * layout.b0);
        let w3_tr =
            DevicePtr::from_buf_offset(&gpu_bank.w13_trellis, s * layout.b0 + half_w13_bytes);
        let w2_tr = DevicePtr::from_buf_offset(&gpu_bank.w2_trellis, s * layout.b1);
        let w13_suh = DevicePtr::from_buf_offset(&gpu_bank.w13_suh, s * layout.b2);
        let w13_svh = DevicePtr::from_buf_offset(&gpu_bank.w13_svh, s * layout.b3);
        let w2_suh = DevicePtr::from_buf_offset(&gpu_bank.w2_suh, s * layout.b4);
        let w2_svh = DevicePtr::from_buf_offset(&gpu_bank.w2_svh, s * layout.b5);

        let w1_fp16 = DeviceMutPtr::from_buf(&bank.d_prefill_w_fp16);
        let w3_off = (inter as usize) * (h as usize) * 2;
        let w2_off = 2 * w3_off;
        let w3_fp16 = DeviceMutPtr::from_buf_offset(&bank.d_prefill_w_fp16, w3_off);
        let w2_fp16 = DeviceMutPtr::from_buf_offset(&bank.d_prefill_w_fp16, w2_off);

        ops_exl3::reconstruct_fp16(
            &make_reconstruct_desc(w1_fp16, w1_tr, kb_w13, nb_w13, nb_w13, 0, k2),
            stream,
        )?;
        ops_exl3::reconstruct_fp16(
            &make_reconstruct_desc(w3_fp16, w3_tr, kb_w13, nb_w13, nb_w13, 0, k2),
            stream,
        )?;
        ops_exl3::reconstruct_fp16(
            &make_reconstruct_desc(w2_fp16, w2_tr, nb_w13, kb_w13, kb_w13, 0, k2),
            stream,
        )?;

        let w1_ro = DevicePtr::from_buf(&bank.d_prefill_w_fp16);
        let w3_ro = DevicePtr::from_buf_offset(&bank.d_prefill_w_fp16, w3_off);
        let w2_ro = DevicePtr::from_buf_offset(&bank.d_prefill_w_fp16, w2_off);

        let mut pos = 0usize;
        while pos < span_len {
            let chunk_len = (span_len - pos).min(EXL3_PREFILL_CHUNK_ROWS);
            let m = chunk_len as i32;
            let tidx_ptr = DevicePtr::from_buf_offset(&bank.d_prefill_tidx, (span_off + pos) * 8);
            let rw_ptr = DevicePtr::from_buf_offset(&bank.d_prefill_rw, (span_off + pos) * 4);

            ops_exl3::prefill_gather_had128(
                &make_prefill_gather_desc(
                    DeviceMutPtr::from_buf(&bank.d_prefill_x_rot),
                    x_in_ptr,
                    tidx_ptr,
                    w13_suh,
                    m,
                    sp,
                    h,
                ),
                stream,
            )?;

            let x0 = DevicePtr::from_buf(&bank.d_prefill_x_rot);
            let x1 = if sp == 1 {
                x0
            } else {
                DevicePtr::from_buf_offset(&bank.d_prefill_x_rot, (m as usize) * (h as usize) * 2)
            };
            let g_out = DeviceMutPtr::from_buf(&bank.d_prefill_gu);
            let u_out = DeviceMutPtr::from_buf_offset(
                &bank.d_prefill_gu,
                (m as usize) * (inter as usize) * 2,
            );
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: x0.as_ptr(),
                    b: w1_ro.as_ptr(),
                    bias: ptr::null(),
                    c: g_out.as_mut_ptr(),
                    m,
                    n: inter,
                    k: h,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                },
                stream,
            )?;
            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: x1.as_ptr(),
                    b: w3_ro.as_ptr(),
                    bias: ptr::null(),
                    c: u_out.as_mut_ptr(),
                    m,
                    n: inter,
                    k: h,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                },
                stream,
            )?;

            ops_exl3::prefill_w13_epilogue(
                &Exl3PrefillEpilogueArgs {
                    inter_rot_fp16: DeviceMutPtr::from_buf(&bank.d_prefill_inter),
                    g_rot_fp16: DevicePtr::from_buf(&bank.d_prefill_gu),
                    u_rot_fp16: DevicePtr::from_buf_offset(
                        &bank.d_prefill_gu,
                        (m as usize) * (inter as usize) * 2,
                    ),
                    route_weights: rw_ptr,
                    w13_svh_fp16: w13_svh,
                    w2_suh_fp16: w2_suh,
                    swiglu_limit: DSV41_SWIGLU_LIMIT,
                    num_tokens: m,
                    inter_size: inter,
                    stride_gu: inter,
                }
                .to_desc(),
                stream,
            )?;

            ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: bank.d_prefill_inter.as_ptr(),
                    b: w2_ro.as_ptr(),
                    bias: ptr::null(),
                    c: bank.d_prefill_y_rot.as_mut_ptr(),
                    m,
                    n: h,
                    k: inter,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                },
                stream,
            )?;
            ops_exl3::prefill_w2_scatter_add(
                &make_prefill_scatter_desc(
                    out_fp32_ptr,
                    DevicePtr::from_buf(&bank.d_prefill_y_rot),
                    tidx_ptr,
                    w2_svh,
                    m,
                    h,
                ),
                stream,
            )?;
            pos += chunk_len;
        }
        Ok(())
    }
}
