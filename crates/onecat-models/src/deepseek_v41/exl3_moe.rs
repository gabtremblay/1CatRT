// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — DeepSeek-V4.1 Hybrid Tiered EXL3 MoE Execution Engine:
//   - Decode n <= 3: Zero-Sync GPU-Doorbell (CUDA-Graph capturable)
//   - Decode 4 <= n <= 24: Dual-Lane GPU-Grouped + Async AVX-512 + LRU=9 promotion
//   - Prefill n > 24: Dual-Lane GPU cuBLAS TensorCore + Async AVX-512 BF16 (m >= 4)
//   - YOCO LAST_ROWS=512 tail trimming on final layer when only tail logits are needed.

use std::collections::HashMap;
use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::moe as ops_moe;
use onecat_ops::moe_exl3::{
    self as ops_exl3, Exl3CpuJobArgs, Exl3DecodeGroupedArgs, Exl3DoorbellBeginArgs,
    Exl3DoorbellExecArgs,
};
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, HostMutPtr, HostPtr, OnecatDtype, OnecatGemmFp16Desc,
    OnecatMoeRouterDesc, OnecatMoeRouterSqrtSpDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::exl3_bank::{
    EXL3_DOORBELL_TIMEOUT_MS, EXL3_DUAL_LANE_MAX_TOKENS, EXL3_H2D_RING_SLOTS, EXL3_YOCO_TAIL_ROWS,
};
use super::moe::MoeDeferMode;
use super::types::{
    DSV41_ROUTED_SCALING_FACTOR, DSV41_SWIGLU_LIMIT, MoeWeights, is_qpn8_direct,
    linear_forward_fast,
};

/// Packs grouped GPU routes into up-to-4-token tiles for `decode_grouped_forward`.
pub(super) fn build_decode_tiles(route_slots: &[i32]) -> (Vec<i32>, Vec<i32>, Vec<i32>, i32) {
    let mut by_slot: HashMap<i32, Vec<i32>> = HashMap::new();
    for (r_idx, &slot) in route_slots.iter().enumerate() {
        by_slot.entry(slot).or_default().push(r_idx as i32);
    }
    let mut keys: Vec<i32> = by_slot.keys().copied().collect();
    keys.sort_unstable();

    let mut tile_slot = Vec::new();
    let mut tile_m = Vec::new();
    let mut tile_routes = Vec::new();
    let mut max_m = 1i32;

    for slot in keys {
        let Some(routes) = by_slot.get(&slot) else {
            continue;
        };
        for chunk in routes.chunks(4) {
            let m = chunk.len() as i32;
            max_m = max_m.max(m);
            tile_slot.push(slot);
            tile_m.push(m);
            for j in 0..4 {
                tile_routes.push(chunk.get(j).copied().unwrap_or(0));
            }
        }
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

impl DeepseekV41Rank {
    /// Prepares the EXL3 bank before a step or graph replay: disarms doorbell, drains Strata
    /// seen-ring promotions outside any active spin, then arms doorbell iff `num_tokens <= 3`.
    pub(super) fn prepare_exl3_for_step(
        &mut self,
        num_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(bank) = self.exl3_bank.as_mut() {
            let can_doorbell = (num_tokens as i32) <= bank.doorbell_max_tokens
                && self.top_k == 6
                && self.hidden_size == 5120;
            bank.set_doorbell_armed(false)?;
            bank.drain_strata_and_promote(stream)?;
            if can_doorbell {
                bank.set_doorbell_armed(true)?;
            }
        }
        Ok(())
    }

    /// Dispatches either tiered EXL3 MoE or native MXFP4 MoE for `local_layer`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_moe(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        local_layer: usize,
        num_tokens: i32,
        hidden_elems: usize,
        is_final_layer: bool,
        logit_token_indices: Option<&[i32]>,
        fuse_moe_ar: bool,
        allow_defer_w2_sg4: bool,
        stream: OnecatStream,
    ) -> Result<MoeDeferMode> {
        if self.exl3_bank.is_some() {
            let yoco_start = yoco_tail_start(num_tokens, is_final_layer, logit_token_indices);
            self.run_exl3_moe_block(
                sess,
                comm,
                local_layer,
                num_tokens,
                yoco_start,
                fuse_moe_ar,
                stream,
            )
        } else {
            self.run_moe_block(
                sess,
                comm,
                &self.layers[local_layer].moe,
                self.num_experts,
                self.top_k,
                num_tokens,
                hidden_elems,
                fuse_moe_ar,
                allow_defer_w2_sg4,
                stream,
            )
        }
    }

    /// Runs the Shared FP8 QPN8 Expert (overlapped on `shared_stream` for decode) + Router +
    /// Tiered EXL3 Routed MoE (Doorbell / Dual-Lane Grouped / Dual-Lane Prefill) + optional TP AR.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_exl3_moe_block(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        local_layer: usize,
        num_tokens: i32,
        yoco_row_start: usize,
        skip_output_ar: bool,
        stream: OnecatStream,
    ) -> Result<MoeDeferMode> {
        let total_tokens = num_tokens.max(0) as usize;
        let active_start = yoco_row_start.min(total_tokens);
        let active_tokens = (total_tokens - active_start) as i32;
        let h = self.hidden_size as usize;
        let hidden_elems = total_tokens * h;
        if active_tokens <= 0 {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&self.d_block_out_fp32),
                0,
                hidden_elems * 4,
                stream,
            )?;
            return Ok(MoeDeferMode::None);
        }
        if active_start > 0 {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&self.d_block_out_fp32),
                0,
                active_start * h * 4,
                stream,
            )?;
        }

        let x_in_ptr = DevicePtr::from_buf_offset(&self.d_block_in, active_start * h * 2);
        let out_fp32_ptr =
            DeviceMutPtr::from_buf_offset(&self.d_block_out_fp32, active_start * h * 4);
        let sh_out_ptr =
            DeviceMutPtr::from_buf_offset(&self.d_shared_out_fp16, active_start * h * 2);
        let sh_out_ro = DevicePtr::from_buf_offset(&self.d_shared_out_fp16, active_start * h * 2);
        let active_hidden_elems = (active_tokens as usize) * h;

        // 1. Shared FP8 Expert (asynchronously overlapped on shared_stream when direct QPN8).
        let overlap_shared = active_tokens >= 1
            && is_qpn8_direct(&self.layers[local_layer].moe.shared_gate_up, active_tokens)
            && is_qpn8_direct(&self.layers[local_layer].moe.shared_down, active_tokens);
        let sh_stream = if overlap_shared {
            ops_mem::event_record(&self.ev_shared_start, stream)?;
            ops_mem::stream_wait_event(self.shared_stream.raw(), &self.ev_shared_start)?;
            self.shared_stream.raw()
        } else {
            stream
        };
        let (sh_ws_ptr, sh_ws_bytes) = if overlap_shared {
            (
                DeviceMutPtr::from_buf(&self.d_shared_workspace),
                self.d_shared_workspace.len(),
            )
        } else {
            (
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
            )
        };
        linear_forward_fast(
            &self.layers[local_layer].moe.shared_gate_up,
            sess,
            x_in_ptr,
            DeviceMutPtr::from_buf(&self.d_shared_gate_up),
            active_tokens,
            sh_ws_ptr,
            sh_ws_bytes,
            sh_stream,
        )?;
        ops_norm::silu_and_mul_fp16(
            DevicePtr::from_buf(&self.d_shared_gate_up),
            DeviceMutPtr::from_buf(&self.d_shared_mid),
            active_tokens,
            self.shared_inter_local,
            DSV41_SWIGLU_LIMIT,
            sh_stream,
        )?;
        linear_forward_fast(
            &self.layers[local_layer].moe.shared_down,
            sess,
            DevicePtr::from_buf(&self.d_shared_mid),
            sh_out_ptr,
            active_tokens,
            sh_ws_ptr,
            sh_ws_bytes,
            sh_stream,
        )?;
        if overlap_shared {
            ops_mem::event_record(&self.ev_shared_done, sh_stream)?;
        }

        // 2. Native 1CatRT FP32 Router (sqrtsoftplus + e_score_bias).
        self.run_exl3_router(
            sess,
            &self.layers[local_layer].moe,
            x_in_ptr,
            active_tokens,
            stream,
        )?;

        // 3. Tiered EXL3 Routed MoE Dispatch (3 regimes).
        let doorbell_cap = self.exl3_bank.as_ref().map_or(0, |b| b.doorbell_max_tokens);
        let can_doorbell =
            active_tokens <= doorbell_cap && self.top_k == 6 && self.hidden_size == 5120;
        if can_doorbell {
            self.run_exl3_doorbell_decode(
                local_layer,
                x_in_ptr,
                out_fp32_ptr,
                active_tokens,
                stream,
            )?;
        } else if active_tokens <= EXL3_DUAL_LANE_MAX_TOKENS {
            self.run_exl3_dual_lane_decode(
                local_layer,
                x_in_ptr,
                out_fp32_ptr,
                active_tokens,
                stream,
            )?;
        } else {
            self.run_exl3_dual_lane_prefill(
                sess,
                local_layer,
                x_in_ptr,
                out_fp32_ptr,
                active_tokens,
                stream,
            )?;
        }

        // 4. Join Shared Expert and fold `d_shared_out_fp16` into `d_block_out_fp32`.
        if overlap_shared {
            ops_mem::stream_wait_event(stream, &self.ev_shared_done)?;
        }
        ops_mhc::tensor_add_fp32_fp16(
            DevicePtr::from_buf_offset(&self.d_block_out_fp32, active_start * h * 4),
            sh_out_ro,
            out_fp32_ptr,
            active_hidden_elems as i64,
            stream,
        )?;

        if self.tp_size > 1 && !skip_output_ar {
            ops_comm::all_reduce(
                require_comm(comm, "DeepSeek-V4.1 EXL3 MoE all_reduce")?,
                DevicePtr::from_buf(&self.d_block_out_fp32),
                DeviceMutPtr::from_buf(&self.d_block_out_fp32),
                hidden_elems,
                OnecatDtype::ONECAT_DTYPE_FP32,
                stream,
            )?;
        }
        Ok(MoeDeferMode::None)
    }

    fn run_exl3_router(
        &self,
        sess: &Session,
        moe: &MoeWeights,
        x_in_ptr: DevicePtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let is_fast_v41_router = (self.num_experts == 384 && self.top_k == 6)
            || (self.num_experts == 128 && self.top_k == 3);
        let router_ws_bytes = if num_tokens <= 48 && self.hidden_size == 5120 {
            (num_tokens as usize) * (self.num_experts as usize) * 20
        } else {
            (num_tokens as usize) * (self.num_experts as usize) * 8
        };
        if num_tokens <= 64
            && is_fast_v41_router
            && (self.hidden_size & 255) == 0
            && router_ws_bytes <= self.d_router_logits.len()
        {
            return ops_moe::moe_router_gemv_topk_sqrtsoftplus_fp32(
                &OnecatMoeRouterSqrtSpDesc {
                    x_fp16: x_in_ptr.as_ptr(),
                    w_fp16: moe.gate_weight.as_ptr(),
                    bias_fp32: moe.gate_bias.as_typed_ptr::<f32>(),
                    ws_scores_fp32: DeviceMutPtr::from_buf(&self.d_router_logits)
                        .as_typed_mut_ptr::<f32>(),
                    out_ids: DeviceMutPtr::from_buf(&self.d_expert_ids).as_typed_mut_ptr::<i32>(),
                    out_weights: DeviceMutPtr::from_buf(&self.d_expert_weights)
                        .as_typed_mut_ptr::<f32>(),
                    num_tokens,
                    num_experts: self.num_experts,
                    hidden_size: self.hidden_size,
                    top_k: self.top_k,
                    routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                    norm_topk_prob: true,
                    ..Default::default()
                },
                stream,
            );
        }

        ops_linear::gemm_fp16(
            sess,
            &OnecatGemmFp16Desc {
                a: x_in_ptr.as_ptr(),
                b: moe.gate_weight.as_ptr(),
                bias: ptr::null(),
                c: self.d_router_logits.as_mut_ptr(),
                m: num_tokens,
                n: self.num_experts,
                k: self.hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
            },
            stream,
        )?;
        if is_fast_v41_router {
            ops_moe::moe_router_topk_sqrtsoftplus_fp32(
                &OnecatMoeRouterSqrtSpDesc {
                    logits_fp32: DevicePtr::from_buf(&self.d_router_logits).as_typed_ptr::<f32>(),
                    bias_fp32: moe.gate_bias.as_typed_ptr::<f32>(),
                    out_ids: DeviceMutPtr::from_buf(&self.d_expert_ids).as_typed_mut_ptr::<i32>(),
                    out_weights: DeviceMutPtr::from_buf(&self.d_expert_weights)
                        .as_typed_mut_ptr::<f32>(),
                    num_tokens,
                    num_experts: self.num_experts,
                    top_k: self.top_k,
                    routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                    norm_topk_prob: true,
                    ..Default::default()
                },
                stream,
            )
        } else {
            ops_moe::moe_router_topk(
                &OnecatMoeRouterDesc {
                    logits: self.d_router_logits.as_ptr(),
                    e_score_bias: moe.gate_bias.as_ptr(),
                    out_expert_ids: self.d_expert_ids.as_mut_ptr().cast(),
                    out_expert_weights: self.d_expert_weights.as_mut_ptr().cast(),
                    num_tokens,
                    num_experts: self.num_experts,
                    top_k: self.top_k,
                    scoring_func: 2,
                    norm_topk_prob: true,
                    routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                    logits_fp32: true,
                },
                stream,
            )
        }
    }

    /// Regime 1 (`n <= 3`): Zero-Sync GPU-Doorbell (CUDA-Graph capturable!).
    fn run_exl3_doorbell_decode(
        &mut self,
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
        let layer = &bank.layers[local_layer];
        let lid = layer.global_layer_id as i32;
        let split_k = if num_tokens == 1 {
            8
        } else if num_tokens <= 6 {
            4
        } else {
            2
        };

        let begin_desc = Exl3DoorbellBeginArgs {
            x_fp16: x_in_ptr,
            topk_ids: DevicePtr::from_buf(&self.d_expert_ids),
            topk_weights: DevicePtr::from_buf(&self.d_expert_weights),
            slot_map: DevicePtr::from_buf(&layer.d_slot_map),
            dead_mask: None,
            n_pad: num_tokens,
            layer_id: lid,
        }
        .to_desc();
        bank.doorbell.begin(&begin_desc, stream)?;

        let exec_desc = Exl3DoorbellExecArgs {
            out_fp32: out_fp32_ptr,
            x_fp16: x_in_ptr,
            bank: layer.gpu.ptrs(),
            ws_x_rot_fp16: DeviceMutPtr::from_buf(&bank.d_ws_x_rot),
            ws_partial_fp32: DeviceMutPtr::from_buf(&bank.d_ws_partial),
            ws_inter_rot_fp16: DeviceMutPtr::from_buf(&bank.d_ws_inter_rot),
            n_pad: num_tokens,
            geom: layer.geom,
            split_k,
            layer_id: lid,
            timeout_ms: EXL3_DOORBELL_TIMEOUT_MS,
        }
        .to_desc();
        bank.doorbell.hot_wait_add(&exec_desc, stream)
    }

    /// Regime 2 (`4 <= n <= 24`): Dual-Lane GPU-Grouped + Async AVX-512 Cold Pool + LRU=9.
    fn run_exl3_dual_lane_decode(
        &mut self,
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

        let mut hot_slots = Vec::with_capacity(n_routes_total);
        let mut hot_toks = Vec::with_capacity(n_routes_total);
        let mut hot_ws = Vec::with_capacity(n_routes_total);
        let mut cold_by_cidx: HashMap<usize, Vec<(i32, f32)>> = HashMap::new();

        {
            let ids = &bank.h_topk_ids.as_slice()[..n_routes_total];
            let ws = &bank.h_topk_weights.as_slice()[..n_routes_total];
            let layer = &mut bank.layers[local_layer];
            bank.lru_tick = bank.lru_tick.wrapping_add(1);
            let tick = bank.lru_tick;
            for t in 0..n {
                for j in 0..k {
                    let idx = t * k + j;
                    let eid = ids[idx];
                    if eid < 0 || (eid as usize) >= layer.slot_map_host.len() {
                        continue;
                    }
                    let s = layer.slot_map_host[eid as usize];
                    if s >= 0 {
                        let su = s as usize;
                        if su >= layer.n_hot && su - layer.n_hot < layer.n_lru {
                            layer.lru_last_tick[su - layer.n_hot] = tick;
                        }
                        hot_slots.push(s);
                        hot_toks.push(t as i64);
                        hot_ws.push(ws[idx]);
                    } else {
                        cold_by_cidx
                            .entry((-(s + 1)) as usize)
                            .or_default()
                            .push((t as i32, ws[idx]));
                    }
                }
            }
        }

        // True 50/50 Dual-Lane Cold Split (4 <= n <= 24):
        // Heaviest-m cold experts stream via async PCIe DMA into `ovf_gpu` on `h2d_stream`
        // (using negative slot IDs `-(ovf_idx + 1)`), while lighter-m cold experts run on
        // Zen 4 AVX-512 BF16 — 3-way overlap of GPU hot, PCIe H2D, and CPU AVX-512!
        let mut cold_groups: Vec<(usize, Vec<(i32, f32)>)> = cold_by_cidx.into_iter().collect();
        cold_groups.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
        let can_gpu_cold_lane = bank.ovf_gpu.is_some();
        let heavy_cold = cold_groups.iter().filter(|(_, r)| r.len() >= 4).count();
        let gpu_cold_cap = if can_gpu_cold_lane && heavy_cold > 0 {
            heavy_cold
                .min(cold_groups.len().div_ceil(2))
                .min(EXL3_H2D_RING_SLOTS)
        } else {
            0
        };

        let mut gpu_cold_cidxs: Vec<usize> = Vec::with_capacity(gpu_cold_cap);
        let mut gpu_cold_slots: Vec<i32> = Vec::new();
        let mut gpu_cold_toks: Vec<i64> = Vec::new();
        let mut gpu_cold_ws: Vec<f32> = Vec::new();
        let mut cpu_cold_toks: Vec<i32> = Vec::new();
        let mut cpu_cold_cidxs: Vec<i32> = Vec::new();
        let mut cpu_cold_ws: Vec<f32> = Vec::new();

        for (gi, (cidx, routes)) in cold_groups.into_iter().enumerate() {
            if gi < gpu_cold_cap {
                let ovf_slot_id = -((gi as i32) + 1);
                gpu_cold_cidxs.push(cidx);
                for (t, w) in routes {
                    gpu_cold_slots.push(ovf_slot_id);
                    gpu_cold_toks.push(t as i64);
                    gpu_cold_ws.push(w);
                }
            } else {
                for (t, w) in routes {
                    cpu_cold_toks.push(t);
                    cpu_cold_cidxs.push(cidx as i32);
                    cpu_cold_ws.push(w);
                }
            }
        }

        // 1. Launch async AVX-512 CPU cold lane FIRST so Zen 4 threads start immediately.
        let has_cpu_cold = !cpu_cold_toks.is_empty();
        if has_cpu_cold {
            let layer = &bank.layers[local_layer];
            let job = Exl3CpuJobArgs {
                out_fp32: HostMutPtr::from_mut_slice(
                    &mut bank.h_cpu_out_fp32.as_mut_slice()[..n * h],
                ),
                x_fp16: HostPtr::from_slice(&bank.h_x_fp16.as_slice()[..n * h]),
                route_tok_idx: &cpu_cold_toks,
                route_cold_idx: &cpu_cold_cidxs,
                route_weights: &cpu_cold_ws,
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

        // 2. Zero output and launch GPU hot/LRU lane immediately on `stream`!
        ops_mem::memset_async(out_fp32_ptr, 0, n * h * 4, stream)?;
        let mut hot_nt = 0usize;
        if !hot_slots.is_empty() {
            let split_k = if num_tokens <= 8 { 2 } else { 1 };
            hot_nt = Self::launch_exl3_grouped_batch(
                bank,
                local_layer,
                &hot_slots,
                &hot_toks,
                &hot_ws,
                0,
                0,
                x_in_ptr,
                out_fp32_ptr,
                split_k,
                stream,
            )?;
        }

        // 3. Stage GPU-cold slabs on `h2d_stream` (overlaps GPU hot + CPU AVX-512),
        //    then launch negative-slot GPU-cold grouped batch at non-overlapping offset!
        if !gpu_cold_cidxs.is_empty() {
            for (ovf_idx, &cidx) in gpu_cold_cidxs.iter().enumerate() {
                Self::stage_prefill_cold_async(bank, local_layer, cidx, ovf_idx)?;
            }
            let last_ev = gpu_cold_cidxs.len() - 1;
            ops_mem::stream_wait_event(stream, &bank.ev_h2d_ring[last_ev])?;
            Self::launch_exl3_grouped_batch(
                bank,
                local_layer,
                &gpu_cold_slots,
                &gpu_cold_toks,
                &gpu_cold_ws,
                hot_slots.len(),
                hot_nt,
                x_in_ptr,
                out_fp32_ptr,
                0,
                stream,
            )?;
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
    pub(super) fn launch_exl3_grouped_batch(
        bank: &mut super::exl3_bank::Exl3TieredBank,
        local_layer: usize,
        route_slots: &[i32],
        route_toks: &[i64],
        route_ws: &[f32],
        r_off: usize,
        t_off: usize,
        x_in_ptr: DevicePtr,
        out_fp32_ptr: DeviceMutPtr,
        split_k_override: i32,
        stream: OnecatStream,
    ) -> Result<usize> {
        let (tile_slot, tile_m, tile_routes, max_m) = build_decode_tiles(route_slots);
        let nr = route_slots.len();
        let nt = tile_slot.len();
        let tr_off = t_off * 4;
        let tr_len = tile_routes.len();
        bank.h_route_slots.as_mut_slice()[r_off..r_off + nr].copy_from_slice(route_slots);
        bank.h_route_tokens.as_mut_slice()[r_off..r_off + nr].copy_from_slice(route_toks);
        bank.h_route_weights.as_mut_slice()[r_off..r_off + nr].copy_from_slice(route_ws);
        bank.h_tile_slot.as_mut_slice()[t_off..t_off + nt].copy_from_slice(&tile_slot);
        bank.h_tile_m.as_mut_slice()[t_off..t_off + nt].copy_from_slice(&tile_m);
        bank.h_tile_routes.as_mut_slice()[tr_off..tr_off + tr_len].copy_from_slice(&tile_routes);
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&bank.d_route_slots, r_off * 4),
            &bank.h_route_slots.as_slice()[r_off..r_off + nr],
            stream,
        )?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&bank.d_route_tokens, r_off * 8),
            &bank.h_route_tokens.as_slice()[r_off..r_off + nr],
            stream,
        )?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&bank.d_route_weights, r_off * 4),
            &bank.h_route_weights.as_slice()[r_off..r_off + nr],
            stream,
        )?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&bank.d_tile_slot, t_off * 4),
            &bank.h_tile_slot.as_slice()[t_off..t_off + nt],
            stream,
        )?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&bank.d_tile_m, t_off * 4),
            &bank.h_tile_m.as_slice()[t_off..t_off + nt],
            stream,
        )?;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&bank.d_tile_routes, tr_off * 4),
            &bank.h_tile_routes.as_slice()[tr_off..tr_off + tr_len],
            stream,
        )?;
        let layer = &bank.layers[local_layer];
        let split_k = if split_k_override > 0 {
            split_k_override
        } else if nt <= 12 {
            4
        } else if nt <= 24 {
            2
        } else {
            1
        };
        let gdesc = Exl3DecodeGroupedArgs {
            out_fp32: out_fp32_ptr,
            x_fp16: x_in_ptr,
            bank: layer.gpu.ptrs(),
            ovf_bank: bank.ovf_gpu.as_ref().map(|b| b.ptrs()),
            route_slots: DevicePtr::from_buf_offset(&bank.d_route_slots, r_off * 4),
            route_tokens: DevicePtr::from_buf_offset(&bank.d_route_tokens, r_off * 8),
            route_weights: DevicePtr::from_buf_offset(&bank.d_route_weights, r_off * 4),
            tile_slot: DevicePtr::from_buf_offset(&bank.d_tile_slot, t_off * 4),
            tile_m: DevicePtr::from_buf_offset(&bank.d_tile_m, t_off * 4),
            tile_routes: DevicePtr::from_buf_offset(&bank.d_tile_routes, tr_off * 4),
            ws_x_rot_fp16: DeviceMutPtr::from_buf(&bank.d_ws_x_rot),
            ws_partial_fp32: DeviceMutPtr::from_buf(&bank.d_ws_partial),
            ws_inter_rot_fp16: DeviceMutPtr::from_buf(&bank.d_ws_inter_rot),
            num_routes: nr as i32,
            num_tiles: nt as i32,
            max_m,
            geom: layer.geom,
            split_k,
        }
        .to_desc();
        ops_exl3::decode_grouped_forward(&gdesc, stream)?;
        Ok(nt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
