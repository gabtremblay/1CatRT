// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — DeepSeek-V4.1 EXL3 Dual-Lane Prefill (GPU cuBLAS TensorCore + Async AVX-512 BF16).

use std::collections::HashMap;
use std::ptr;

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe_exl3::{
    self as ops_exl3, Exl3CpuJobArgs, Exl3PrefillEpilogueArgs, Exl3SlabTransferArgs,
    make_prefill_gather_desc, make_prefill_scatter_desc, make_reconstruct_desc,
};
use onecat_ops::{
    DeviceMutPtr, DevicePtr, HostMutPtr, HostPtr, OnecatGemmFp16Desc, OnecatStream, Session,
};

use super::DeepseekV41Rank;
use super::exl3_bank::{EXL3_H2D_RING_SLOTS, EXL3_PREFILL_CHUNK_ROWS, Exl3TieredBank};
use super::types::DSV41_SWIGLU_LIMIT;

const EXL3_PREFILL_SMALL_GEMV_MAX_M: usize = 10;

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

        // Overlap 41.8 MB `h_x_fp16` D2H on `h2d_stream` behind `ev_prefill_start` while
        // `stream` syncs only 98 KB `h_topk_ids/weights` and launches GPU hot experts immediately!
        ops_mem::event_record(&bank.ev_prefill_start, stream)?;
        ops_mem::stream_wait_event(bank.h2d_stream.raw(), &bank.ev_prefill_start)?;
        ops_mem::memcpy_d2h_slice_async(
            &mut bank.h_x_fp16.as_mut_slice()[..n * h],
            x_in_ptr,
            bank.h2d_stream.raw(),
        )?;
        ops_mem::event_record(&bank.ev_x_d2h, bank.h2d_stream.raw())?;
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

        let cpu_has_bf16 = ops_exl3::cpu_has_avx512_bf16();
        let mut expert_counts: Vec<(usize, usize)> = Vec::with_capacity(by_expert.len());
        let mut gpu_hot_small: Vec<(i32, Vec<i64>, Vec<f32>)> = Vec::new();
        let mut gpu_hot_large: Vec<(i32, Vec<i64>, Vec<f32>)> = Vec::new();
        let mut cold_all: Vec<(usize, Vec<i64>, Vec<f32>)> = Vec::new();
        let layer_is_pinned = bank.layers[local_layer].cold_slabs.is_pinned();
        {
            let layer = &bank.layers[local_layer];
            let mut eids: Vec<usize> = by_expert.keys().copied().collect();
            eids.sort_unstable();
            for eid in eids {
                let Some((toks, rws)) = by_expert.remove(&eid) else {
                    continue;
                };
                expert_counts.push((eid, toks.len()));
                let s = layer.slot_map_host[eid];
                if s >= 0 {
                    if toks.len() <= EXL3_PREFILL_SMALL_GEMV_MAX_M {
                        gpu_hot_small.push((s, toks, rws));
                    } else {
                        gpu_hot_large.push((s, toks, rws));
                    }
                } else {
                    cold_all.push(((-(s + 1)) as usize, toks, rws));
                }
            }
        }

        // Sort cold experts ascending by token count: offload lightest cold experts to Zen 4
        // AVX-512 BF16 (4 threads per rank). Pinned layers stream at ~6.3 GiB/s direct PCIe DMA
        // (zero bounce memcpy) so GPU absorbs ~58% of cold experts; pageable layers stay balanced.
        cold_all.sort_unstable_by_key(|(_, toks, _)| toks.len());
        let (cpu_pct, cpu_min, cpu_max) = if n <= 256 {
            (60, 16, 128)
        } else if layer_is_pinned {
            (
                ((bank.prefill_cpu_frac * 100.0) as usize).clamp(32, 54),
                16,
                112,
            )
        } else {
            (48, 16, 112)
        };
        let cpu_cap = (cold_all.len() * cpu_pct / 100).clamp(cpu_min, cpu_max);
        let mut gpu_cold_small: Vec<(usize, Vec<i64>, Vec<f32>)> = Vec::new();
        let mut gpu_cold_stage_list: Vec<(usize, Vec<i64>, Vec<f32>)> = Vec::new();
        let mut cold_toks = Vec::new();
        let mut cold_cidxs = Vec::new();
        let mut cold_ws = Vec::new();
        let mut cpu_experts_assigned = 0usize;
        for (cidx, toks, rws) in cold_all {
            if cpu_has_bf16
                && cpu_experts_assigned < cpu_cap
                && !toks.is_empty()
                && toks.len() <= 64
            {
                cpu_experts_assigned += 1;
                for (&t, &w) in toks.iter().zip(rws.iter()) {
                    cold_toks.push(t as i32);
                    cold_cidxs.push(cidx as i32);
                    cold_ws.push(w);
                }
            } else if toks.len() <= EXL3_PREFILL_SMALL_GEMV_MAX_M {
                gpu_cold_small.push((cidx, toks, rws));
            } else {
                gpu_cold_stage_list.push((cidx, toks, rws));
            }
        }

        let has_cpu_cold = !cold_toks.is_empty();

        // Pack large-m GPU experts' token indices & weights into pinned memory once -> ONE async H2D!
        let mut gpu_hot_spans: Vec<(i32, usize, usize)> = Vec::with_capacity(gpu_hot_large.len());
        let mut gpu_cold_spans: Vec<(usize, usize, usize)> =
            Vec::with_capacity(gpu_cold_stage_list.len());
        let mut cursor = 0usize;
        {
            let h_tidx = bank.h_prefill_tidx.as_mut_slice();
            let h_rw = bank.h_prefill_rw.as_mut_slice();
            for (slot, toks, rws) in &gpu_hot_large {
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

        // Async-pipeline large-m cold expert H2D on `bank.h2d_stream` (ordered behind `ev_x_d2h`).
        // Small-m cold experts (`m <= 10`) run via fused EXL3 grouped GEMV in `ovf_gpu` waves
        // (zero FP16 weight reconstruction!).
        let has_cold_small = bank.ovf_gpu.is_some() && !gpu_cold_small.is_empty();
        let has_cold_pipeline = bank.ovf_gpu.is_some() && !gpu_cold_spans.is_empty();
        let prestage_depth = 4usize.min(EXL3_H2D_RING_SLOTS);
        if has_cold_pipeline && !has_cold_small {
            for (s_idx, &(cidx, _, _)) in gpu_cold_spans.iter().enumerate().take(prestage_depth) {
                Self::stage_prefill_cold_async(bank, local_layer, cidx, s_idx)?;
            }
        }

        // Launch GPU hot experts IMMEDIATELY while `h_x_fp16` D2H completes on `h2d_stream`!
        if !gpu_hot_small.is_empty() {
            Self::run_prefill_small_hot_grouped(
                bank,
                local_layer,
                &gpu_hot_small,
                x_in_ptr,
                out_fp32_ptr,
                stream,
            )?;
        }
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
        if has_cpu_cold {
            bank.ev_x_d2h.sync()?;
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

        // Run small-m (`m <= 10`) GPU cold experts via fused EXL3 grouped GEMV (zero FP16 dequant).
        if has_cold_small {
            Self::run_prefill_small_cold_grouped(
                bank,
                local_layer,
                &gpu_cold_small,
                !gpu_hot_small.is_empty(),
                x_in_ptr,
                out_fp32_ptr,
                stream,
            )?;
            if has_cold_pipeline {
                ops_mem::stream_sync(stream)?;
                for (s_idx, &(cidx, _, _)) in gpu_cold_spans.iter().enumerate().take(prestage_depth)
                {
                    Self::stage_prefill_cold_async(bank, local_layer, cidx, s_idx)?;
                }
            }
        }

        // Consume async-staged large-m cold experts while staying `prestage_depth` ahead.
        if has_cold_pipeline {
            for (idx, &(_cidx, span_off, span_len)) in gpu_cold_spans.iter().enumerate() {
                let lookahead = idx + prestage_depth;
                if lookahead < gpu_cold_spans.len() {
                    Self::stage_prefill_cold_async(
                        bank,
                        local_layer,
                        gpu_cold_spans[lookahead].0,
                        lookahead,
                    )?;
                }
                let ring_slot = idx % EXL3_H2D_RING_SLOTS;
                ops_mem::stream_wait_event(stream, &bank.ev_h2d_ring[ring_slot])?;
                Self::run_prefill_one_gpu_slot(
                    sess,
                    bank,
                    local_layer,
                    ring_slot as i32,
                    true,
                    x_in_ptr,
                    out_fp32_ptr,
                    span_off,
                    span_len,
                    stream,
                )?;
                ops_mem::event_record(&bank.ev_ovf_done[ring_slot], stream)?;
            }
        }

        if has_cpu_cold {
            let t_wait = std::time::Instant::now();
            let cpu_ms = bank.cpu_pool.wait()?;
            let wait_ms = t_wait.elapsed().as_secs_f64() * 1000.0;
            if layer_is_pinned && n > 256 && cpu_ms > 1.0 {
                // Auto-balance CPU/GPU cold split: if CPU stalled past GPU queue by >2ms, trim
                // CPU share; if CPU finished before GPU enqueue with zero wait, gently raise it.
                if wait_ms > 2.0 {
                    bank.prefill_cpu_frac = (bank.prefill_cpu_frac - 0.02).clamp(0.32, 0.54);
                } else if wait_ms < 0.2 {
                    bank.prefill_cpu_frac = (bank.prefill_cpu_frac + 0.01).clamp(0.32, 0.54);
                }
            }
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
        // Record prefill heat and pre-warm top domain-cold prompt experts into VRAM so decode
        // immediately starts warm on code/reasoning/domain shifts.
        bank.record_prefill_and_prewarm(local_layer, &expert_counts, n, stream)?;
        Ok(())
    }

    pub(super) fn stage_prefill_cold_async(
        bank: &mut Exl3TieredBank,
        local_layer: usize,
        cidx: usize,
        stage_idx: usize,
    ) -> Result<()> {
        let ring_slot = stage_idx % EXL3_H2D_RING_SLOTS;
        let h2d = bank.h2d_stream.raw();
        if stage_idx >= EXL3_H2D_RING_SLOTS {
            bank.ev_h2d_ring[ring_slot].sync()?;
            ops_mem::stream_wait_event(h2d, &bank.ev_ovf_done[ring_slot])?;
        }
        let ring_off = ring_slot * bank.max_slab_bytes;
        let ovf = bank
            .ovf_gpu
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("EXL3 overflow bank missing"))?;
        let layer = &mut bank.layers[local_layer];
        let off = cidx * layer.layout.slab_bytes;
        let is_pinned = layer.cold_slabs.is_pinned();
        let slab_slice = &mut layer.cold_slabs.as_mut_slice()[off..off + layer.layout.slab_bytes];
        let pin_bounce = if is_pinned {
            None
        } else {
            Some(HostMutPtr::from_mut_slice(
                &mut bank.h_pin_bounce.as_mut_slice()[ring_off..ring_off + layer.layout.slab_bytes],
            ))
        };
        let xfer = Exl3SlabTransferArgs {
            host_slab: HostMutPtr::from_mut_slice(slab_slice),
            host_pin_bounce: pin_bounce,
            gpu_bounce: DeviceMutPtr::from_buf_offset(&bank.d_gpu_bounce, ring_off),
            bank: ovf.mut_ptrs(),
            sizes: layer.gpu.sizes(),
            slot: ring_slot as i32,
        }
        .to_desc();
        ops_exl3::stage_slab_h2d(&xfer, h2d)?;
        ops_mem::event_record(&bank.ev_h2d_ring[ring_slot], h2d)
    }

    fn run_prefill_small_hot_grouped(
        bank: &mut Exl3TieredBank,
        local_layer: usize,
        small_hot: &[(i32, Vec<i64>, Vec<f32>)],
        x_in_ptr: DevicePtr,
        out_fp32_ptr: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let cap = bank.h_route_slots.len();
        let mut idx = 0usize;
        let mut batch_num = 0usize;
        while idx < small_hot.len() {
            if batch_num > 0 {
                ops_mem::stream_sync(stream)?;
            }
            let mut r_slots = Vec::with_capacity(cap);
            let mut r_toks = Vec::with_capacity(cap);
            let mut r_ws = Vec::with_capacity(cap);
            while idx < small_hot.len() {
                let (slot, toks, rws) = &small_hot[idx];
                if !r_slots.is_empty() && r_slots.len() + toks.len() > cap {
                    break;
                }
                for (&t, &w) in toks.iter().zip(rws.iter()) {
                    r_slots.push(*slot);
                    r_toks.push(t);
                    r_ws.push(w);
                }
                idx += 1;
            }
            let _ = Self::launch_exl3_grouped_batch(
                bank,
                local_layer,
                &r_slots,
                &r_toks,
                &r_ws,
                0,
                0,
                x_in_ptr,
                out_fp32_ptr,
                0,
                stream,
            )?;
            batch_num += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_small_cold_grouped(
        bank: &mut Exl3TieredBank,
        local_layer: usize,
        small_cold: &[(usize, Vec<i64>, Vec<f32>)],
        had_small_hot: bool,
        x_in_ptr: DevicePtr,
        out_fp32_ptr: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let cap = bank.h_route_slots.len();
        let mut idx = 0usize;
        let mut wave = 0usize;
        while idx < small_cold.len() {
            if wave > 0 {
                ops_mem::stream_sync(stream)?;
            }
            let mut r_slots = Vec::with_capacity(cap);
            let mut r_toks = Vec::with_capacity(cap);
            let mut r_ws = Vec::with_capacity(cap);
            let mut n_staged = 0usize;
            while idx < small_cold.len() && n_staged < EXL3_H2D_RING_SLOTS {
                let (cidx, toks, rws) = &small_cold[idx];
                if !r_slots.is_empty() && r_slots.len() + toks.len() > cap {
                    break;
                }
                Self::stage_prefill_cold_async(bank, local_layer, *cidx, n_staged)?;
                let ovf_slot = -((n_staged as i32) + 1);
                for (&t, &w) in toks.iter().zip(rws.iter()) {
                    r_slots.push(ovf_slot);
                    r_toks.push(t);
                    r_ws.push(w);
                }
                n_staged += 1;
                idx += 1;
            }
            if n_staged > 0 {
                if wave == 0 && had_small_hot {
                    ops_mem::stream_sync(stream)?;
                }
                ops_mem::stream_wait_event(stream, &bank.ev_h2d_ring[n_staged - 1])?;
                let _ = Self::launch_exl3_grouped_batch(
                    bank,
                    local_layer,
                    &r_slots,
                    &r_toks,
                    &r_ws,
                    0,
                    0,
                    x_in_ptr,
                    out_fp32_ptr,
                    0,
                    stream,
                )?;
            }
            wave += 1;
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
