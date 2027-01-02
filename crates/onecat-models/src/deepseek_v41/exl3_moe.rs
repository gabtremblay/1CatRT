// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — DeepSeek-V4.1 Hybrid Tiered EXL3 MoE Execution Engine:
//   - Decode n <= 3 (configurable): Zero-Sync GPU-Doorbell + UVA GPU/CPU H128 Cold-Share (CUDA-Graph capturable)
//   - Decode 4 <= n <= 24: Dual-Lane GPU-Grouped + Async AVX-512/AVX2 + LRU=9 promotion
//   - Prefill n > 24: Dual-Lane GPU cuBLAS TensorCore (most-rows-first cold H2D) + Async CPU
//   - YOCO LAST_ROWS=512 tail trimming on final layer when only tail logits are needed.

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
use super::exl3_bank::{EXL3_DOORBELL_TIMEOUT_MS, EXL3_DUAL_LANE_MAX_TOKENS, EXL3_H2D_RING_SLOTS};
use super::exl3_prefill_cpu::{resolve_dual_lane_gpu_cold_cap, yoco_tail_start};
use super::exl3_strata::{ColdGroupSpan, build_decode_tiles_into};
use super::moe::MoeDeferMode;
use super::types::{
    DSV41_ROUTED_SCALING_FACTOR, DSV41_SWIGLU_LIMIT, MoeWeights, is_qpn8_direct,
    linear_forward_fast,
};

impl DeepseekV41Rank {
    /// Prepares the EXL3 bank before a step or graph replay: disarms doorbell, drains Strata
    /// seen-ring promotions outside any active spin, then arms doorbell iff `num_tokens <= cap`.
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
        let sh_out_ptr = DeviceMutPtr::from_buf_offset(self.shared_out_buf(), active_start * h * 2);
        let sh_out_ro = DevicePtr::from_buf_offset(self.shared_out_buf(), active_start * h * 2);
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
            self.shared_gate_up_mut(),
            active_tokens,
            sh_ws_ptr,
            sh_ws_bytes,
            sh_stream,
        )?;
        ops_norm::silu_and_mul_fp16(
            self.shared_gate_up_ptr(),
            self.shared_mid_mut(),
            active_tokens,
            self.shared_inter_local,
            DSV41_SWIGLU_LIMIT,
            sh_stream,
        )?;
        linear_forward_fast(
            &self.layers[local_layer].moe.shared_down,
            sess,
            self.shared_mid_ptr(),
            sh_out_ptr,
            active_tokens,
            sh_ws_ptr,
            sh_ws_bytes,
            sh_stream,
        )?;
        if overlap_shared {
            ops_mem::event_record(&self.ev_shared_done, sh_stream)?;
        }

        // 2. Overlap Regime-2 (`4 <= n <= 24`) and short-prompt (`<= 256`) `h_x_fp16` D2H on
        // `h2d_stream` ahead of the router so activations arrive on host while router runs.
        let doorbell_cap = self.exl3_bank.as_ref().map_or(0, |b| b.doorbell_max_tokens);
        let can_doorbell =
            active_tokens <= doorbell_cap && self.top_k == 6 && self.hidden_size == 5120;
        let overlap_x_d2h = !can_doorbell
            && (active_tokens <= EXL3_DUAL_LANE_MAX_TOKENS
                || (active_tokens <= 256
                    && self.exl3_bank.as_ref().is_some_and(|b| {
                        b.prefill_cpu_enabled() && (active_tokens as usize) <= b.prefill_cpu_max_n
                    })));
        if overlap_x_d2h && let Some(bank) = self.exl3_bank.as_mut() {
            ops_mem::event_record(&bank.ev_prefill_start, stream)?;
            ops_mem::stream_wait_event(bank.h2d_stream.raw(), &bank.ev_prefill_start)?;
            ops_mem::memcpy_d2h_slice_async(
                &mut bank.h_x_fp16.as_mut_slice()[..(active_tokens as usize) * h],
                x_in_ptr,
                bank.h2d_stream.raw(),
            )?;
            ops_mem::event_record(&bank.ev_x_d2h, bank.h2d_stream.raw())?;
        }

        // 3. Native 1CatRT FP32 Router (sqrtsoftplus + e_score_bias / e_score_bias_vl).
        self.run_exl3_router(
            sess,
            &self.layers[local_layer].moe,
            x_in_ptr,
            active_start as i32,
            active_tokens,
            stream,
        )?;

        // 4. Tiered EXL3 Routed MoE Dispatch (3 regimes).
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
        active_start: i32,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let use_bias_vl = !self.step_image_runs.is_empty() && moe.gate_bias_vl.is_some();
        let is_fast_v41_router = (self.num_experts == 384 && self.top_k == 6)
            || (self.num_experts == 128 && self.top_k == 3);
        let router_ws_bytes = if num_tokens <= 48 && self.hidden_size == 5120 {
            (num_tokens as usize) * (self.num_experts as usize) * 20
        } else {
            (num_tokens as usize) * (self.num_experts as usize) * 8
        };
        if !use_bias_vl
            && num_tokens <= 64
            && is_fast_v41_router
            && (self.hidden_size & 255) == 0
            && router_ws_bytes <= self.router_logits_cap_bytes()
        {
            return ops_moe::moe_router_gemv_topk_sqrtsoftplus_fp32(
                &OnecatMoeRouterSqrtSpDesc {
                    x_fp16: x_in_ptr.as_ptr(),
                    w_fp16: moe.gate_weight.as_ptr(),
                    bias_fp32: moe.gate_bias.as_typed_ptr::<f32>(),
                    ws_scores_fp32: self.router_logits_mut().as_typed_mut_ptr::<f32>(),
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
                c: self.router_logits_mut().as_mut_ptr(),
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
        if use_bias_vl && let Some(bias_vl) = moe.gate_bias_vl {
            let active_end = active_start + num_tokens;
            let ne = self.num_experts as usize;
            let tk = self.top_k as usize;
            for &(run_start, run_len, is_img) in &self.step_image_runs {
                let s = run_start.max(active_start);
                let e = (run_start + run_len).min(active_end);
                if e <= s {
                    continue;
                }
                let rs = (s - active_start) as usize;
                let eff_len = e - s;
                let bias = if is_img { bias_vl } else { moe.gate_bias };
                if is_fast_v41_router {
                    ops_moe::moe_router_topk_sqrtsoftplus_fp32(
                        &OnecatMoeRouterSqrtSpDesc {
                            logits_fp32: self
                                .router_logits_ptr_at(rs * ne * 4)
                                .as_typed_ptr::<f32>(),
                            bias_fp32: bias.as_typed_ptr::<f32>(),
                            out_ids: DeviceMutPtr::from_buf_offset(&self.d_expert_ids, rs * tk * 4)
                                .as_typed_mut_ptr::<i32>(),
                            out_weights: DeviceMutPtr::from_buf_offset(
                                &self.d_expert_weights,
                                rs * tk * 4,
                            )
                            .as_typed_mut_ptr::<f32>(),
                            num_tokens: eff_len,
                            num_experts: self.num_experts,
                            top_k: self.top_k,
                            routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                            norm_topk_prob: true,
                            ..Default::default()
                        },
                        stream,
                    )?;
                } else {
                    ops_moe::moe_router_topk(
                        &OnecatMoeRouterDesc {
                            logits: self.router_logits_ptr_at(rs * ne * 4).as_ptr(),
                            e_score_bias: bias.as_ptr(),
                            out_expert_ids: DeviceMutPtr::from_buf_offset(
                                &self.d_expert_ids,
                                rs * tk * 4,
                            )
                            .as_typed_mut_ptr::<i32>(),
                            out_expert_weights: DeviceMutPtr::from_buf_offset(
                                &self.d_expert_weights,
                                rs * tk * 4,
                            )
                            .as_typed_mut_ptr::<f32>(),
                            num_tokens: eff_len,
                            num_experts: self.num_experts,
                            top_k: self.top_k,
                            scoring_func: 2,
                            norm_topk_prob: true,
                            routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                            logits_fp32: true,
                        },
                        stream,
                    )?;
                }
            }
            return Ok(());
        }
        if is_fast_v41_router {
            ops_moe::moe_router_topk_sqrtsoftplus_fp32(
                &OnecatMoeRouterSqrtSpDesc {
                    logits_fp32: self.router_logits_ptr().as_typed_ptr::<f32>(),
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
                    logits: self.router_logits_ptr().as_ptr(),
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

    /// Regime 1 (`n <= doorbell_max_tokens`, default 3): Zero-Sync GPU-Doorbell (CUDA-Graph capturable!).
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
            slot_map: bank.slot_map_ptr(local_layer),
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

    /// Regime 2 (`doorbell_max_tokens < n <= 24`): Dual-Lane GPU-Grouped + Async CPU Cold Pool + LRU=9.
    fn run_exl3_dual_lane_decode(
        &mut self,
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
        ops_mem::stream_sync(stream)?;

        let mut dl = std::mem::take(&mut bank.dl_scratch);
        dl.clear_for_step();
        let res = (|| -> Result<()> {
            let tick = {
                bank.lru_tick = bank.lru_tick.wrapping_add(1);
                bank.lru_tick
            };
            {
                let ids = &bank.h_topk_ids.as_slice()[..n_routes_total];
                let ws = &bank.h_topk_weights.as_slice()[..n_routes_total];
                let layer = &mut bank.layers[local_layer];
                for t in 0..n {
                    for j in 0..k {
                        let idx = t * k + j;
                        let eid = ids[idx];
                        if eid < 0 || (eid as usize) >= layer.slot_map_host.len() {
                            continue;
                        }
                        let eid_u = eid as usize;
                        let s = layer.slot_map_host[eid_u];
                        if s >= 0 {
                            let su = s as usize;
                            if su >= layer.n_hot && su - layer.n_hot < layer.n_lru {
                                layer.lru_last_tick[su - layer.n_hot] = tick;
                            }
                            dl.hot_slots.push(s);
                            dl.hot_toks.push(t as i64);
                            dl.hot_ws.push(ws[idx]);
                        } else {
                            let cidx = (-(s + 1)) as usize;
                            dl.cold_routes.push((eid_u, cidx, t as i32, ws[idx]));
                        }
                    }
                }
            }
            bank.record_dual_lane_hits(local_layer, dl.hot_slots.len(), n_routes_total);

            // Group cold routes into flat contiguous spans (zero heap allocations!).
            dl.cold_routes
                .sort_unstable_by_key(|&(eid, _, tok, _)| (eid, tok));
            let mut ri = 0usize;
            while ri < dl.cold_routes.len() {
                let (eid, cidx, _, _) = dl.cold_routes[ri];
                let mut end = ri + 1;
                while end < dl.cold_routes.len() && dl.cold_routes[end].0 == eid {
                    end += 1;
                }
                dl.cold_groups.push(ColdGroupSpan {
                    eid,
                    cidx,
                    start: ri,
                    len: end - ri,
                });
                ri = end;
            }
            dl.cold_groups
                .sort_unstable_by(|a, b| b.len.cmp(&a.len).then_with(|| a.eid.cmp(&b.eid)));

            let layer_is_pinned = bank.layers[local_layer].cold_slabs.is_pinned();
            let can_gpu_cold_lane = bank.ovf_gpu.is_some() || bank.layers[local_layer].n_lru > 0;
            let gpu_cold_cap = resolve_dual_lane_gpu_cold_cap(
                &dl.cold_groups,
                can_gpu_cold_lane,
                layer_is_pinned,
                bank.tp_width_class,
                bank.dl_wide_gpu_pct,
                bank.dl_narrow_gpu_pct,
                EXL3_H2D_RING_SLOTS,
            );

            for grp in dl.cold_groups.iter().skip(gpu_cold_cap) {
                for &(_, cidx, t, w) in &dl.cold_routes[grp.start..grp.start + grp.len] {
                    dl.cpu_cold_toks.push(t);
                    dl.cpu_cold_cidxs.push(cidx as i32);
                    dl.cpu_cold_ws.push(w);
                }
            }

            // 1. Launch async AVX-512 CPU cold lane FIRST (h_x_fp16 D2H overlapped with router).
            let has_cpu_cold = !dl.cpu_cold_toks.is_empty();
            if has_cpu_cold {
                bank.ev_x_d2h.sync()?;
                let layer = &bank.layers[local_layer];
                let job = Exl3CpuJobArgs {
                    out_fp32: HostMutPtr::from_mut_slice(
                        &mut bank.h_cpu_out_fp32.as_mut_slice()[..n * h],
                    ),
                    x_fp16: HostPtr::from_slice(&bank.h_x_fp16.as_slice()[..n * h]),
                    route_tok_idx: &dl.cpu_cold_toks,
                    route_cold_idx: &dl.cpu_cold_cidxs,
                    route_weights: &dl.cpu_cold_ws,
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
            if !dl.hot_slots.is_empty() {
                let split_k = if num_tokens <= 8 { 2 } else { 1 };
                hot_nt = Self::launch_exl3_grouped_batch(
                    bank,
                    local_layer,
                    &dl.hot_slots,
                    &dl.hot_toks,
                    &dl.hot_ws,
                    0,
                    0,
                    x_in_ptr,
                    out_fp32_ptr,
                    split_k,
                    stream,
                )?;
            }

            // 3. Stage GPU-cold slabs on `h2d_stream` directly into live LRU or `ovf_gpu`.
            if gpu_cold_cap > 0 {
                let mut any_lru_updated = false;
                for (ring_slot, grp) in dl.cold_groups[..gpu_cold_cap].iter().enumerate() {
                    let (slot_id, updated) = bank.stage_dual_lane_cold_async(
                        local_layer,
                        grp.eid,
                        grp.cidx,
                        ring_slot,
                        tick,
                    )?;
                    any_lru_updated |= updated;
                    for &(_, _, t, w) in &dl.cold_routes[grp.start..grp.start + grp.len] {
                        dl.gpu_cold_slots.push(slot_id);
                        dl.gpu_cold_toks.push(t as i64);
                        dl.gpu_cold_ws.push(w);
                    }
                }
                ops_mem::stream_wait_event(stream, &bank.ev_h2d_ring[gpu_cold_cap - 1])?;
                Self::launch_exl3_grouped_batch(
                    bank,
                    local_layer,
                    &dl.gpu_cold_slots,
                    &dl.gpu_cold_toks,
                    &dl.gpu_cold_ws,
                    dl.hot_slots.len(),
                    hot_nt,
                    x_in_ptr,
                    out_fp32_ptr,
                    0,
                    stream,
                )?;
                if any_lru_updated {
                    bank.upload_slot_map(local_layer, stream)?;
                }
            }

            if has_cpu_cold {
                let _cpu_ms = bank.cpu_pool.wait()?;
                ops_mem::memcpy_h2d_slice_async(
                    d_cpu_out_mut,
                    &bank.h_cpu_out_fp32.as_slice()[..n * h],
                    stream,
                )?;
                ops_exl3::add_fp32_inplace(out_fp32_ptr, d_cpu_out_ro, (n * h) as i64, stream)?;
            }
            Ok(())
        })();
        bank.dl_scratch = dl;
        res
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
        let nr = route_slots.len();
        let tr_off = t_off * 4;
        let (nt, max_m) = build_decode_tiles_into(
            route_slots,
            &mut bank.tile_pairs,
            &mut bank.h_tile_slot.as_mut_slice()[t_off..],
            &mut bank.h_tile_m.as_mut_slice()[t_off..],
            &mut bank.h_tile_routes.as_mut_slice()[tr_off..],
        );
        let tr_len = nt * 4;
        bank.h_route_slots.as_mut_slice()[r_off..r_off + nr].copy_from_slice(route_slots);
        bank.h_route_tokens.as_mut_slice()[r_off..r_off + nr].copy_from_slice(route_toks);
        bank.h_route_weights.as_mut_slice()[r_off..r_off + nr].copy_from_slice(route_ws);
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
