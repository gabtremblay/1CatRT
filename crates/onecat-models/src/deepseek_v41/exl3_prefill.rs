// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — DeepSeek-V4.1 EXL3 Dual-Lane Prefill (GPU cuBLAS TensorCore + Async AVX-512 BF16)
// and Tiered Bank Loader Helper.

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
use onecat_plan::ModelConfig;

use super::DeepseekV41Rank;
use super::exl3_bank::{EXL3_PREFILL_CHUNK_ROWS, Exl3TieredBank, resolve_exl3_source_dir};
use super::types::DSV41_SWIGLU_LIMIT;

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
    /// Regime 3 (`n > 24`): Dual-Lane Prefill (GPU cuBLAS TensorCore + Async AVX-512 BF16).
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

        // Group routes by expert ID and partition into GPU-hot vs CPU-cold lanes.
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

        let mut gpu_hot_list: Vec<(i32, Vec<i64>, Vec<f32>)> = Vec::new();
        let mut gpu_cold_stage_list: Vec<(usize, Vec<i64>, Vec<f32>)> = Vec::new();
        let mut cold_toks = Vec::new();
        let mut cold_cidxs = Vec::new();
        let mut cold_ws = Vec::new();
        let cpu_has_bf16 = ops_exl3::cpu_has_avx512_bf16();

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
                    let cidx = (-(s + 1)) as usize;
                    // Cold experts with m in [4..=96] run on Zen 4 AVX-512 BF16 concurrently with GPU!
                    // Tiny/huge cold experts stage into GPU overflow slot 0 for cuBLAS Tensor Cores.
                    if cpu_has_bf16 && toks.len() >= 4 && toks.len() <= 96 {
                        for (&t, &w) in toks.iter().zip(rws.iter()) {
                            cold_toks.push(t as i32);
                            cold_cidxs.push(cidx as i32);
                            cold_ws.push(w);
                        }
                    } else {
                        gpu_cold_stage_list.push((cidx, toks, rws));
                    }
                }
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

        ops_mem::memset_async(out_fp32_ptr, 0, n * h * 4, stream)?;

        // Process GPU hot experts via reconstruct_fp16 + cuBLAS Tensor Cores.
        for (slot, toks, rws) in &gpu_hot_list {
            Self::run_prefill_one_gpu_slot(
                sess,
                bank,
                local_layer,
                *slot,
                false,
                x_in_ptr,
                out_fp32_ptr,
                toks,
                rws,
                stream,
            )?;
        }

        // Stage remaining heavy cold experts into overflow slot 0 and run cuBLAS Tensor Cores.
        for (cidx, toks, rws) in &gpu_cold_stage_list {
            if let Some(ovf) = &bank.ovf_gpu {
                let layer = &mut bank.layers[local_layer];
                let off = cidx * layer.layout.slab_bytes;
                let is_pinned = layer.cold_slabs.is_pinned();
                let slab_slice =
                    &mut layer.cold_slabs.as_mut_slice()[off..off + layer.layout.slab_bytes];
                let pin_bounce = if is_pinned {
                    None
                } else {
                    Some(HostMutPtr::from_mut_slice(bank.h_pin_bounce.as_mut_slice()))
                };
                let xfer = Exl3SlabTransferArgs {
                    host_slab: HostMutPtr::from_mut_slice(slab_slice),
                    host_pin_bounce: pin_bounce,
                    gpu_bounce: DeviceMutPtr::from_buf(&bank.d_gpu_bounce),
                    bank: ovf.mut_ptrs(),
                    sizes: layer.gpu.sizes(),
                    slot: 0,
                }
                .to_desc();
                ops_exl3::stage_slab_h2d(&xfer, stream)?;
                Self::run_prefill_one_gpu_slot(
                    sess,
                    bank,
                    local_layer,
                    0,
                    true,
                    x_in_ptr,
                    out_fp32_ptr,
                    toks,
                    rws,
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
        toks: &[i64],
        rws: &[f32],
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

        // Reconstruct W1, W3 ([inter, H]) and W2 ([H, inter]) once into disjoint scratch regions.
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

        for (t_chunk, w_chunk) in toks
            .chunks(EXL3_PREFILL_CHUNK_ROWS)
            .zip(rws.chunks(EXL3_PREFILL_CHUNK_ROWS))
        {
            let m = t_chunk.len() as i32;
            bank.d_prefill_tidx.copy_from_host_slice(t_chunk, stream)?;
            bank.d_prefill_rw.copy_from_host_slice(w_chunk, stream)?;

            ops_exl3::prefill_gather_had128(
                &make_prefill_gather_desc(
                    DeviceMutPtr::from_buf(&bank.d_prefill_x_rot),
                    x_in_ptr,
                    DevicePtr::from_buf(&bank.d_prefill_tidx),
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
                    route_weights: DevicePtr::from_buf(&bank.d_prefill_rw),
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
                    DevicePtr::from_buf(&bank.d_prefill_tidx),
                    w2_svh,
                    m,
                    h,
                ),
                stream,
            )?;
        }
        Ok(())
    }
}
