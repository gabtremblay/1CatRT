// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — DeepSeek-V4.1 EXL3 Dual-Lane Prefill (GPU cuBLAS TensorCore + Async AVX-512 BF16).

use std::ptr;

use anyhow::Result;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe_exl3::{
    self as ops_exl3, Exl3PrefillEpilogueArgs, make_prefill_gather_desc, make_prefill_scatter_desc,
    make_reconstruct_desc,
};
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatGemmFp16Desc, OnecatStream, Session};

use super::DeepseekV41Rank;
use super::exl3_bank::{EXL3_H2D_RING_SLOTS, EXL3_PREFILL_CHUNK_ROWS, Exl3TieredBank};
use super::types::DSV41_SWIGLU_LIMIT;

const EXL3_PREFILL_SMALL_GEMV_MAX_M: usize = 10;
const SMALL_COLD_WAVE_SLOTS: usize = EXL3_H2D_RING_SLOTS / 2;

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
        let d_cpu_out_mut = DeviceMutPtr::from_buf(&self.d_moe_out_fp32);
        let d_cpu_out_ro = DevicePtr::from_buf(&self.d_moe_out_fp32);
        let bank = self
            .exl3_bank
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("EXL3 bank not initialized"))?;
        bank.set_doorbell_armed(false)?;

        let n = num_tokens as usize;
        let k = self.top_k as usize;
        let h = self.hidden_size as usize;
        let ne = self.num_experts as usize;
        let n_routes_total = n * k;

        // Overlap `h_x_fp16` D2H on `h2d_stream` behind `ev_prefill_start` while `stream` syncs
        // only tiny `h_topk_ids/weights` and launches GPU hot experts immediately!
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

        // Flat CSR counting-sort bucketing by expert ID (zero HashMap / per-expert Vec churn).
        let mut counts = vec![0usize; ne];
        {
            let ids = &bank.h_topk_ids.as_slice()[..n_routes_total];
            for &eid in ids {
                if eid >= 0 && (eid as usize) < ne {
                    counts[eid as usize] += 1;
                }
            }
        }
        let mut offsets = vec![0usize; ne + 1];
        for e in 0..ne {
            offsets[e + 1] = offsets[e] + counts[e];
        }
        let total_valid = offsets[ne];
        let mut flat_toks = vec![0i64; total_valid];
        let mut flat_ws = vec![0.0f32; total_valid];
        let mut write_pos = offsets[..ne].to_vec();
        {
            let ids = &bank.h_topk_ids.as_slice()[..n_routes_total];
            let ws = &bank.h_topk_weights.as_slice()[..n_routes_total];
            for t in 0..n {
                let base = t * k;
                for j in 0..k {
                    let idx = base + j;
                    let eid = ids[idx];
                    if eid >= 0 && (eid as usize) < ne {
                        let eu = eid as usize;
                        let p = write_pos[eu];
                        flat_toks[p] = t as i64;
                        flat_ws[p] = ws[idx];
                        write_pos[eu] = p + 1;
                    }
                }
            }
        }

        let cpu_has_bf16 = ops_exl3::cpu_has_avx512_bf16();
        let mut gpu_hot_small: Vec<(i32, usize, usize)> = Vec::new();
        let mut gpu_hot_large: Vec<(i32, usize, usize)> = Vec::new();
        let mut cold_all: Vec<(usize, usize, usize)> = Vec::new();
        let layer_is_pinned = bank.layers[local_layer].cold_slabs.is_pinned();
        {
            let layer = &bank.layers[local_layer];
            for eid in 0..ne {
                let len = counts[eid];
                if len == 0 {
                    continue;
                }
                let off = offsets[eid];
                let s = layer.slot_map_host[eid];
                if s >= 0 {
                    if len <= EXL3_PREFILL_SMALL_GEMV_MAX_M {
                        gpu_hot_small.push((s, off, len));
                    } else {
                        gpu_hot_large.push((s, off, len));
                    }
                } else {
                    cold_all.push(((-(s + 1)) as usize, off, len));
                }
            }
        }

        // Sort cold experts ascending by token count: offload lightest cold experts to Zen 4
        // AVX-512 BF16 (4 threads per rank). Pinned layers stream via direct PCIe DMA.
        cold_all.sort_unstable_by_key(|&(_, _, len)| len);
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
        let mut gpu_cold_small: Vec<(usize, usize, usize)> = Vec::new();
        let mut gpu_cold_stage_list: Vec<(usize, usize, usize)> = Vec::new();
        let mut cold_toks = Vec::new();
        let mut cold_cidxs = Vec::new();
        let mut cold_ws = Vec::new();
        let mut cpu_experts_assigned = 0usize;
        for (cidx, off, len) in cold_all {
            if cpu_has_bf16 && cpu_experts_assigned < cpu_cap && len > 0 && len <= 64 {
                cpu_experts_assigned += 1;
                for (&t, &w) in flat_toks[off..off + len]
                    .iter()
                    .zip(flat_ws[off..off + len].iter())
                {
                    cold_toks.push(t as i32);
                    cold_cidxs.push(cidx as i32);
                    cold_ws.push(w);
                }
            } else if len <= EXL3_PREFILL_SMALL_GEMV_MAX_M {
                gpu_cold_small.push((cidx, off, len));
            } else {
                gpu_cold_stage_list.push((cidx, off, len));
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
            for &(slot, off, len) in &gpu_hot_large {
                h_tidx[cursor..cursor + len].copy_from_slice(&flat_toks[off..off + len]);
                h_rw[cursor..cursor + len].copy_from_slice(&flat_ws[off..off + len]);
                gpu_hot_spans.push((slot, cursor, len));
                cursor += len;
            }
            for &(cidx, off, len) in &gpu_cold_stage_list {
                h_tidx[cursor..cursor + len].copy_from_slice(&flat_toks[off..off + len]);
                h_rw[cursor..cursor + len].copy_from_slice(&flat_ws[off..off + len]);
                gpu_cold_spans.push((cidx, cursor, len));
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

        // Pre-plan small-cold ping-pong 4-slot waves (`<= half_cap` routes each) and pre-stage
        // onto `h2d_stream` behind `ev_x_d2h` so cold DMA overlaps ALL hot GPU compute!
        let half_cap = (bank.h_route_slots.len() / 2).max(1);
        let has_cold_small = bank.ovf_gpu.is_some() && !gpu_cold_small.is_empty();
        let has_cold_pipeline = bank.ovf_gpu.is_some() && !gpu_cold_spans.is_empty();
        let prestage_depth = 4usize.min(EXL3_H2D_RING_SLOTS);
        let mut small_cold_waves: Vec<(usize, usize)> = Vec::new();
        if has_cold_small {
            let mut wi = 0usize;
            while wi < gpu_cold_small.len() {
                let w_start = wi;
                let mut w_routes = 0usize;
                while wi < gpu_cold_small.len() && wi - w_start < SMALL_COLD_WAVE_SLOTS {
                    let len = gpu_cold_small[wi].2;
                    if w_routes > 0 && w_routes + len > half_cap {
                        break;
                    }
                    w_routes += len;
                    wi += 1;
                }
                small_cold_waves.push((w_start, wi));
            }
        }

        let mut ovf_dirty = [false; EXL3_H2D_RING_SLOTS];
        let mut prev_h2d_staged = [false; EXL3_H2D_RING_SLOTS];
        if !small_cold_waves.is_empty() {
            for (w, &(w_start, w_end)) in small_cold_waves.iter().enumerate().take(2) {
                let slot_base = (w & 1) * SMALL_COLD_WAVE_SLOTS;
                for (j, &(cidx, _, _)) in gpu_cold_small[w_start..w_end].iter().enumerate() {
                    let rs = slot_base + j;
                    bank.stage_prefill_cold_slot(local_layer, cidx, rs, false, false)?;
                    prev_h2d_staged[rs] = true;
                }
            }
        } else if has_cold_pipeline {
            for (s_idx, &(cidx, _, _)) in gpu_cold_spans.iter().enumerate().take(prestage_depth) {
                bank.stage_prefill_cold_slot(local_layer, cidx, s_idx, false, false)?;
                prev_h2d_staged[s_idx] = true;
            }
        }

        // Launch small-m GPU hot experts via ping-pong halves (zero stream_sync for <= 2 batches).
        let hot_half_used = if !gpu_hot_small.is_empty() {
            Self::run_prefill_small_hot_grouped(
                bank,
                local_layer,
                &gpu_hot_small,
                &flat_toks,
                &flat_ws,
                half_cap,
                x_in_ptr,
                out_fp32_ptr,
                stream,
            )?
        } else {
            [false; 2]
        };

        // Launch large-m GPU hot experts immediately while polling `ev_x_d2h` so AVX-512 CPU
        // launches as early as possible without stalling GPU dispatch.
        let mut cpu_submitted = false;
        for (i, &(slot, span_off, span_len)) in gpu_hot_spans.iter().enumerate() {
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
            if has_cpu_cold && !cpu_submitted && (i & 7) == 7 && bank.ev_x_d2h.is_ready()? {
                bank.submit_prefill_cpu_cold(
                    local_layer,
                    num_tokens,
                    h,
                    &cold_toks,
                    &cold_cidxs,
                    &cold_ws,
                )?;
                cpu_submitted = true;
            }
        }
        if has_cpu_cold && !cpu_submitted {
            bank.ev_x_d2h.sync()?;
            bank.submit_prefill_cpu_cold(
                local_layer,
                num_tokens,
                h,
                &cold_toks,
                &cold_cidxs,
                &cold_ws,
            )?;
        }

        // Run small-m (`m <= 10`) GPU cold experts via ping-pong 4-slot waves (zero full-stream sync).
        if !small_cold_waves.is_empty() {
            Self::run_prefill_small_cold_waves(
                bank,
                local_layer,
                &gpu_cold_small,
                &small_cold_waves,
                &flat_toks,
                &flat_ws,
                half_cap,
                hot_half_used,
                &mut ovf_dirty,
                &mut prev_h2d_staged,
                x_in_ptr,
                out_fp32_ptr,
                stream,
            )?;
            if has_cold_pipeline {
                for (s_idx, &(cidx, _, _)) in gpu_cold_spans.iter().enumerate().take(prestage_depth)
                {
                    bank.stage_prefill_cold_slot(
                        local_layer,
                        cidx,
                        s_idx,
                        ovf_dirty[s_idx],
                        prev_h2d_staged[s_idx],
                    )?;
                    prev_h2d_staged[s_idx] = true;
                }
            }
        }

        // Consume async-staged large-m cold experts while staying `prestage_depth` ahead.
        if has_cold_pipeline {
            for (idx, &(_cidx, span_off, span_len)) in gpu_cold_spans.iter().enumerate() {
                let lookahead = idx + prestage_depth;
                if lookahead < gpu_cold_spans.len() {
                    let lr = lookahead % EXL3_H2D_RING_SLOTS;
                    bank.stage_prefill_cold_slot(
                        local_layer,
                        gpu_cold_spans[lookahead].0,
                        lr,
                        ovf_dirty[lr],
                        prev_h2d_staged[lr],
                    )?;
                    prev_h2d_staged[lr] = true;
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
                ovf_dirty[ring_slot] = true;
            }
        }

        if has_cpu_cold {
            let t_wait = std::time::Instant::now();
            let cpu_ms = bank.cpu_pool.wait()?;
            let wait_ms = t_wait.elapsed().as_secs_f64() * 1000.0;
            if layer_is_pinned && n > 256 && cpu_ms > 1.0 {
                if wait_ms > 2.0 {
                    bank.prefill_cpu_frac = (bank.prefill_cpu_frac - 0.02).clamp(0.32, 0.54);
                } else if wait_ms < 0.2 {
                    bank.prefill_cpu_frac = (bank.prefill_cpu_frac + 0.01).clamp(0.32, 0.54);
                }
            }
            ops_mem::memcpy_h2d_slice_async(
                d_cpu_out_mut,
                &bank.h_cpu_out_fp32.as_slice()[..n * h],
                stream,
            )?;
            ops_exl3::add_fp32_inplace(out_fp32_ptr, d_cpu_out_ro, (n * h) as i64, stream)?;
        }
        // Record prefill heat into Strata EMA without blocking prefill TTFT (promotions run
        // between decode steps via `drain_strata_and_promote`).
        bank.record_prefill_heat(local_layer, &counts);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_small_hot_grouped(
        bank: &mut Exl3TieredBank,
        local_layer: usize,
        small_hot: &[(i32, usize, usize)],
        flat_toks: &[i64],
        flat_ws: &[f32],
        half_cap: usize,
        x_in_ptr: DevicePtr,
        out_fp32_ptr: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<[bool; 2]> {
        let mut half_used = [false; 2];
        let mut r_slots = Vec::with_capacity(half_cap);
        let mut r_toks = Vec::with_capacity(half_cap);
        let mut r_ws = Vec::with_capacity(half_cap);
        let mut idx = 0usize;
        let mut batch_num = 0usize;
        while idx < small_hot.len() {
            let half = batch_num & 1;
            let ev_idx = half * SMALL_COLD_WAVE_SLOTS;
            if half_used[half] {
                bank.ev_ovf_done[ev_idx].sync()?;
            }
            r_slots.clear();
            r_toks.clear();
            r_ws.clear();
            while idx < small_hot.len() {
                let (slot, off, len) = small_hot[idx];
                if !r_slots.is_empty() && r_slots.len() + len > half_cap {
                    break;
                }
                for (&t, &w) in flat_toks[off..off + len]
                    .iter()
                    .zip(flat_ws[off..off + len].iter())
                {
                    r_slots.push(slot);
                    r_toks.push(t);
                    r_ws.push(w);
                }
                idx += 1;
            }
            let off_half = half * half_cap;
            let _ = Self::launch_exl3_grouped_batch(
                bank,
                local_layer,
                &r_slots,
                &r_toks,
                &r_ws,
                off_half,
                off_half,
                x_in_ptr,
                out_fp32_ptr,
                0,
                stream,
            )?;
            ops_mem::event_record(&bank.ev_ovf_done[ev_idx], stream)?;
            half_used[half] = true;
            batch_num += 1;
        }
        Ok(half_used)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_small_cold_waves(
        bank: &mut Exl3TieredBank,
        local_layer: usize,
        small_cold: &[(usize, usize, usize)],
        waves: &[(usize, usize)],
        flat_toks: &[i64],
        flat_ws: &[f32],
        half_cap: usize,
        mut half_route_busy: [bool; 2],
        ovf_dirty: &mut [bool; EXL3_H2D_RING_SLOTS],
        prev_h2d_staged: &mut [bool; EXL3_H2D_RING_SLOTS],
        x_in_ptr: DevicePtr,
        out_fp32_ptr: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<()> {
        let mut r_slots = Vec::with_capacity(half_cap);
        let mut r_toks = Vec::with_capacity(half_cap);
        let mut r_ws = Vec::with_capacity(half_cap);
        for (w, &(w_start, w_end)) in waves.iter().enumerate() {
            let half = w & 1;
            let slot_base = half * SMALL_COLD_WAVE_SLOTS;
            let n_cur = w_end - w_start;
            let off_half = half * half_cap;
            if half_route_busy[half] {
                bank.ev_ovf_done[slot_base].sync()?;
            }
            r_slots.clear();
            r_toks.clear();
            r_ws.clear();
            for (j, &(_cidx, off, len)) in small_cold[w_start..w_end].iter().enumerate() {
                let ovf_slot = -(((slot_base + j) as i32) + 1);
                for (&t, &wgt) in flat_toks[off..off + len]
                    .iter()
                    .zip(flat_ws[off..off + len].iter())
                {
                    r_slots.push(ovf_slot);
                    r_toks.push(t);
                    r_ws.push(wgt);
                }
            }
            ops_mem::stream_wait_event(stream, &bank.ev_h2d_ring[slot_base + n_cur - 1])?;
            let _ = Self::launch_exl3_grouped_batch(
                bank,
                local_layer,
                &r_slots,
                &r_toks,
                &r_ws,
                off_half,
                off_half,
                x_in_ptr,
                out_fp32_ptr,
                0,
                stream,
            )?;
            for j in 0..n_cur {
                let rs = slot_base + j;
                ops_mem::event_record(&bank.ev_ovf_done[rs], stream)?;
                ovf_dirty[rs] = true;
            }
            half_route_busy[half] = true;

            if let Some(&(n_start, n_end)) = waves.get(w + 2) {
                for (j, &(cidx, _, _)) in small_cold[n_start..n_end].iter().enumerate() {
                    let rs = slot_base + j;
                    bank.stage_prefill_cold_slot(
                        local_layer,
                        cidx,
                        rs,
                        ovf_dirty[rs],
                        prev_h2d_staged[rs],
                    )?;
                    prev_h2d_staged[rs] = true;
                }
            }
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
            let (u_rot_fp16, stride_gu) = if sp == 1 {
                // Fused [w1; w3] GEMM (`n = 2*inter`): halves cuBLAS launches and reads `x0` once!
                ops_linear::gemm_fp16(
                    sess,
                    &OnecatGemmFp16Desc {
                        a: x0.as_ptr(),
                        b: w1_ro.as_ptr(),
                        bias: ptr::null(),
                        c: bank.d_prefill_gu.as_mut_ptr(),
                        m,
                        n: 2 * inter,
                        k: h,
                        alpha: 1.0,
                        beta: 0.0,
                        out_fp32: false,
                        accumulate_fp32: true,
                    },
                    stream,
                )?;
                (
                    DevicePtr::from_buf_offset(&bank.d_prefill_gu, (inter as usize) * 2),
                    2 * inter,
                )
            } else {
                let x1 = DevicePtr::from_buf_offset(
                    &bank.d_prefill_x_rot,
                    (m as usize) * (h as usize) * 2,
                );
                let g_out = DeviceMutPtr::from_buf(&bank.d_prefill_gu);
                let u_off = (m as usize) * (inter as usize) * 2;
                let u_out = DeviceMutPtr::from_buf_offset(&bank.d_prefill_gu, u_off);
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
                (DevicePtr::from_buf_offset(&bank.d_prefill_gu, u_off), inter)
            };

            ops_exl3::prefill_w13_epilogue(
                &Exl3PrefillEpilogueArgs {
                    inter_rot_fp16: DeviceMutPtr::from_buf(&bank.d_prefill_inter),
                    g_rot_fp16: DevicePtr::from_buf(&bank.d_prefill_gu),
                    u_rot_fp16,
                    route_weights: rw_ptr,
                    w13_svh_fp16: w13_svh,
                    w2_suh_fp16: w2_suh,
                    swiglu_limit: DSV41_SWIGLU_LIMIT,
                    num_tokens: m,
                    inter_size: inter,
                    stride_gu,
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
