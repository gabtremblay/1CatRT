// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Compact Gathered-Token Prefill CPU Cold-Expert Offload (Zero Extra VRAM).
//
// For large chunks (`n > 256`, e.g., `N = 12,288`), instead of transferring the entire
// `[N, 5120]` activation tensor (`126 MB` D2H + `252 MB` H2D = `378 MB/layer`) over PCIe,
// we deduplicate only the unique token rows `M_u` touched by small-`m` cold experts, GPU-gather
// `[M_u, 5120]` FP16 into the idle `d_moe_out_fp32` buffer, D2H `[M_u, 5120]`, run Zen 4
// AVX-512 BF16, H2D `[M_u, 5120]` FP32, and GPU scatter-add into `out_fp32`.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe_exl3 as ops_exl3;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream};

use super::exl3_bank::{EXL3_YOCO_TAIL_ROWS, Exl3TieredBank};
use super::exl3_strata::ColdGroupSpan;

/// Computes the starting row offset for YOCO tail trimming on the final layer.
pub(super) fn yoco_tail_start(
    num_tokens: i32,
    is_final_layer: bool,
    logit_token_indices: Option<&[i32]>,
) -> usize {
    let n = num_tokens.max(0) as usize;
    let Some(indices) = logit_token_indices else {
        return 0;
    };
    if !is_final_layer || n <= EXL3_YOCO_TAIL_ROWS || indices.is_empty() {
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

/// Computes how many unique cold experts (`cold_groups`, sorted descending by `len`) stream over
/// PCIe into GPU LRU/ovf during Regime 2 Dual-Lane decode (`4 <= n <= 24`). Always stages at least
/// 1 cold slab into GPU LRU when `can_gpu_cold_lane` is true so repeated topic experts warm the
/// 9-slot GPU LRU cache (and a single slab H2D hides behind GPU hot compute with zero CPU wakeup),
/// while splitting larger cold bursts asymmetrically across GPU and Zen 4 AVX-512.
pub(super) fn resolve_dual_lane_gpu_cold_cap(
    cold_groups: &[ColdGroupSpan],
    can_gpu_cold_lane: bool,
    layer_is_pinned: bool,
    tp_width_class: i8,
    wide_gpu_pct: usize,
    narrow_gpu_pct: usize,
    max_ring_slots: usize,
) -> usize {
    if !can_gpu_cold_lane || cold_groups.is_empty() || max_ring_slots == 0 {
        return 0;
    }
    if cold_groups.len() == 1 {
        return 1;
    }
    let pct = if tp_width_class > 0 {
        if layer_is_pinned {
            wide_gpu_pct
        } else {
            wide_gpu_pct.saturating_sub(10)
        }
    } else if tp_width_class < 0 {
        if layer_is_pinned {
            narrow_gpu_pct
        } else {
            narrow_gpu_pct.saturating_sub(10)
        }
    } else if layer_is_pinned {
        60
    } else {
        50
    };
    let mut cap = ((cold_groups.len() * pct + 50) / 100).clamp(1, max_ring_slots);
    if cold_groups.len() >= 2 && cold_groups.last().is_some_and(|g| g.len <= 1) {
        cap = cap.min(cold_groups.len() - 1);
    }
    cap
}

pub(super) struct PrefillCpuPlan {
    pub(super) cold_toks: Vec<i32>,
    pub(super) cold_cidxs: Vec<i32>,
    pub(super) cold_ws: Vec<f32>,
    pub(super) u_toks: Vec<i32>,
    pub(super) use_compact: bool,
    pub(super) cpu_num_tokens: i32,
    pub(super) gpu_cold_small: Vec<(usize, usize, usize)>,
    pub(super) gpu_cold_stage_list: Vec<(usize, usize, usize)>,
}

impl PrefillCpuPlan {
    #[inline]
    pub(super) fn has_cpu_cold(&self) -> bool {
        !self.cold_toks.is_empty()
    }
}

/// Computes `(cpu_pct, cpu_min, cpu_max, compact_u_cap)` for prefill cold-expert offload,
/// aggressively offloading tiny-`m` cold experts on short prompts (`n <= 256`) and biasing
/// straggler wide ranks (`tp_width_class > 0`, e.g. TP4 Ranks 0-1 at `inter=640`) higher.
#[inline]
pub(super) fn resolve_prefill_cpu_budget(
    n: usize,
    layer_is_pinned: bool,
    prefill_cpu_frac: f32,
    tp_width_class: i8,
    prefill_compact_max_u: usize,
) -> (usize, usize, usize, usize) {
    if n <= 256 {
        let base_pct: usize = if n <= 48 {
            66
        } else if n <= 128 {
            58
        } else {
            50
        };
        let pct = if tp_width_class > 0 {
            (base_pct + 2).min(70)
        } else if tp_width_class < 0 {
            base_pct.saturating_sub(4).max(42)
        } else {
            base_pct
        };
        return (pct, 8, 128, n);
    }
    let base_pct = if layer_is_pinned {
        ((prefill_cpu_frac * 100.0) as usize).clamp(24, 72)
    } else {
        50
    };
    let pct = if tp_width_class > 0 {
        (base_pct + 6).min(76)
    } else if tp_width_class < 0 {
        base_pct.saturating_sub(10).max(20)
    } else {
        base_pct
    };
    (pct, 8, 160, prefill_compact_max_u.clamp(256, n.max(256)))
}

/// Partitions `cold_all` (sorted ascending by `len`) into CPU AVX-512 vs GPU cold lanes.
/// When `!early_x_d2h` (`n > 256`), enforces `compact_u_cap` unique tokens and remaps
/// `cold_toks` into `0..u_toks.len()` whenever `u_toks.len() * 4 < n * 3`.
#[allow(clippy::too_many_arguments)]
pub(super) fn partition_prefill_cold_experts(
    cold_all: &[(usize, usize, usize)],
    flat_toks: &[i64],
    flat_ws: &[f32],
    n: usize,
    allow_cpu: bool,
    early_x_d2h: bool,
    cpu_cap: usize,
    cpu_max_m: usize,
    compact_u_cap: usize,
    small_gemv_max_m: usize,
) -> PrefillCpuPlan {
    let mut gpu_cold_small = Vec::new();
    let mut gpu_cold_stage_list = Vec::new();
    let mut cold_toks = Vec::new();
    let mut cold_cidxs = Vec::new();
    let mut cold_ws = Vec::new();
    let mut u_toks = Vec::new();
    let mut cpu_experts_assigned = 0usize;

    if allow_cpu && !early_x_d2h {
        let mut tok_map = vec![-1i32; n];
        for &(cidx, off, len) in cold_all {
            let mut take_cpu = cpu_experts_assigned < cpu_cap && len > 0 && len <= cpu_max_m;
            if take_cpu && compact_u_cap < n {
                let mut new_cnt = 0usize;
                for &t in &flat_toks[off..off + len] {
                    let tu = t as usize;
                    if tu < n && tok_map[tu] < 0 {
                        new_cnt += 1;
                    }
                }
                if u_toks.len() + new_cnt > compact_u_cap {
                    take_cpu = false;
                }
            }
            if take_cpu {
                cpu_experts_assigned += 1;
                for (&t, &w) in flat_toks[off..off + len]
                    .iter()
                    .zip(flat_ws[off..off + len].iter())
                {
                    let tu = t as usize;
                    if tu >= n {
                        continue;
                    }
                    if tok_map[tu] < 0 {
                        tok_map[tu] = u_toks.len() as i32;
                        u_toks.push(t as i32);
                    }
                    cold_toks.push(t as i32);
                    cold_cidxs.push(cidx as i32);
                    cold_ws.push(w);
                }
            } else if len <= small_gemv_max_m {
                gpu_cold_small.push((cidx, off, len));
            } else {
                gpu_cold_stage_list.push((cidx, off, len));
            }
        }
        let use_compact = !cold_toks.is_empty() && u_toks.len() * 4 < n * 3;
        let cpu_num_tokens = if use_compact {
            for t in &mut cold_toks {
                *t = tok_map[*t as usize];
            }
            u_toks.len() as i32
        } else {
            u_toks.clear();
            n as i32
        };
        // Order GPU-staged cold experts descending by row count (most rows first) so heavy
        // TensorCore GEMMs run first and fully hide async PCIe H2D slab prefetching.
        gpu_cold_small.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        gpu_cold_stage_list.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        return PrefillCpuPlan {
            cold_toks,
            cold_cidxs,
            cold_ws,
            u_toks,
            use_compact,
            cpu_num_tokens,
            gpu_cold_small,
            gpu_cold_stage_list,
        };
    }

    for &(cidx, off, len) in cold_all {
        if allow_cpu && cpu_experts_assigned < cpu_cap && len > 0 && len <= cpu_max_m {
            cpu_experts_assigned += 1;
            for (&t, &w) in flat_toks[off..off + len]
                .iter()
                .zip(flat_ws[off..off + len].iter())
            {
                cold_toks.push(t as i32);
                cold_cidxs.push(cidx as i32);
                cold_ws.push(w);
            }
        } else if len <= small_gemv_max_m {
            gpu_cold_small.push((cidx, off, len));
        } else {
            gpu_cold_stage_list.push((cidx, off, len));
        }
    }
    gpu_cold_small.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    gpu_cold_stage_list.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    PrefillCpuPlan {
        cold_toks,
        cold_cidxs,
        cold_ws,
        u_toks,
        use_compact: false,
        cpu_num_tokens: n as i32,
        gpu_cold_small,
        gpu_cold_stage_list,
    }
}

/// Launches compact GPU gather + async `h_x_fp16` D2H on `h2d_stream` (reusing `d_cpu_out_mut`
/// before CPU finishes), or contiguous `[n, h]` D2H when `!early_x_d2h && !plan.use_compact`.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_prefill_cpu_input_d2h(
    bank: &mut Exl3TieredBank,
    plan: &PrefillCpuPlan,
    early_x_d2h: bool,
    n: usize,
    h: usize,
    x_in_ptr: DevicePtr,
    d_cpu_out_mut: DeviceMutPtr,
    d_cpu_out_ro: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    if !plan.has_cpu_cold() || early_x_d2h {
        return Ok(());
    }
    let h2d = bank.h2d_stream.raw();
    if plan.use_compact {
        let m_u = plan.u_toks.len();
        bank.h_prefill_u_toks.as_mut_slice()[..m_u].copy_from_slice(&plan.u_toks);
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&bank.d_prefill_u_toks),
            &bank.h_prefill_u_toks.as_slice()[..m_u],
            stream,
        )?;
        ops_tensor::qpn_gather_rows_fp16(
            x_in_ptr,
            DevicePtr::from_buf(&bank.d_prefill_u_toks),
            d_cpu_out_mut,
            m_u as i32,
            h as i32,
            stream,
        )?;
        ops_mem::event_record(&bank.ev_prefill_start, stream)?;
        ops_mem::stream_wait_event(h2d, &bank.ev_prefill_start)?;
        ops_mem::memcpy_d2h_slice_async(
            &mut bank.h_x_fp16.as_mut_slice()[..m_u * h],
            d_cpu_out_ro,
            h2d,
        )?;
        ops_mem::event_record(&bank.ev_x_d2h, h2d)?;
    } else {
        ops_mem::event_record(&bank.ev_prefill_start, stream)?;
        ops_mem::stream_wait_event(h2d, &bank.ev_prefill_start)?;
        ops_mem::memcpy_d2h_slice_async(&mut bank.h_x_fp16.as_mut_slice()[..n * h], x_in_ptr, h2d)?;
        ops_mem::event_record(&bank.ev_x_d2h, h2d)?;
    }
    Ok(())
}

/// Joins the in-flight AVX-512 CPU cold job, updates adaptive `prefill_cpu_frac`, uploads the
/// compact or contiguous FP32 result into `d_cpu_out_mut`, and accumulates into `out_fp32_ptr`.
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_prefill_cpu_cold(
    bank: &mut Exl3TieredBank,
    plan: &PrefillCpuPlan,
    layer_is_pinned: bool,
    n: usize,
    h: usize,
    d_cpu_out_mut: DeviceMutPtr,
    d_cpu_out_ro: DevicePtr,
    out_fp32_ptr: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    let t_wait = std::time::Instant::now();
    let cpu_ms = bank.cpu_pool.wait()?;
    let wait_ms = t_wait.elapsed().as_secs_f64() * 1000.0;
    if layer_is_pinned && n > 256 && cpu_ms > 1.0 {
        if wait_ms > 2.0 {
            bank.prefill_cpu_frac = (bank.prefill_cpu_frac - 0.02).clamp(0.24, 0.72);
        } else if wait_ms < 0.2 {
            bank.prefill_cpu_frac = (bank.prefill_cpu_frac + 0.01).clamp(0.24, 0.72);
        }
    }
    let rows = plan.cpu_num_tokens as usize;
    ops_mem::memcpy_h2d_slice_async(
        d_cpu_out_mut,
        &bank.h_cpu_out_fp32.as_slice()[..rows * h],
        stream,
    )?;
    if plan.use_compact {
        ops_exl3::scatter_add_rows_fp32(
            out_fp32_ptr,
            d_cpu_out_ro,
            DevicePtr::from_buf(&bank.d_prefill_u_toks),
            plan.cpu_num_tokens,
            h as i32,
            stream,
        )
    } else {
        ops_exl3::add_fp32_inplace(out_fp32_ptr, d_cpu_out_ro, (n * h) as i64, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_partition_dedups_and_remaps_unique_tokens_under_cap() {
        // Chunk n=1000, 3 cold experts: e0 touches [5, 10], e1 touches [10, 42, 99], e2 touches [7, 8, 9].
        let flat_toks = [5i64, 10, 10, 42, 99, 7, 8, 9];
        let flat_ws = [0.2f32, 0.3, 0.4, 0.5, 0.6, 0.1, 0.2, 0.3];
        let cold_all = [(0usize, 0usize, 2usize), (1, 2, 3), (2, 5, 3)];
        // Cap at 4 unique tokens -> e0 (2 unique: 5,10) + e1 (+2 new: 42,99 -> 4 unique) fit,
        // e2 (+3 new -> 7 > 4) spills cleanly to gpu_cold_small!
        let plan = partition_prefill_cold_experts(
            &cold_all, &flat_toks, &flat_ws, 1000, true, false, 10, 64, 4, 10,
        );
        assert!(plan.use_compact);
        assert_eq!(plan.u_toks, vec![5, 10, 42, 99]);
        assert_eq!(plan.cpu_num_tokens, 4);
        assert_eq!(plan.cold_toks, vec![0, 1, 1, 2, 3]);
        for (&remapped, &orig) in plan.cold_toks.iter().zip([5, 10, 10, 42, 99].iter()) {
            assert_eq!(plan.u_toks[remapped as usize], orig);
        }
        assert_eq!(plan.gpu_cold_small, vec![(2, 5, 3)]);
        assert!(plan.gpu_cold_stage_list.is_empty());
    }

    #[test]
    fn gpu_cold_stage_list_is_ordered_most_rows_first() {
        let flat_toks = [0i64; 100];
        let flat_ws = [1.0f32; 100];
        // Input cold_all is ascending by len: 12, 25, 50 (all > small_gemv_max_m=10).
        let cold_all = [(0usize, 0usize, 12usize), (1, 12, 25), (2, 37, 50)];
        let plan = partition_prefill_cold_experts(
            &cold_all, &flat_toks, &flat_ws, 1024, false, false, 0, 64, 512, 10,
        );
        let lens: Vec<usize> = plan
            .gpu_cold_stage_list
            .iter()
            .map(|&(_, _, l)| l)
            .collect();
        assert_eq!(lens, vec![50, 25, 12]);
    }

    #[test]
    fn dense_unique_coverage_falls_back_to_contiguous_without_scatter() {
        // Chunk n=4, cold expert touches 3 of 4 tokens (3*4 == 4*3 -> not < 75%) -> contiguous!
        let flat_toks = [0i64, 2, 3];
        let flat_ws = [1.0f32; 3];
        let cold_all = [(0usize, 0usize, 3usize)];
        let plan = partition_prefill_cold_experts(
            &cold_all, &flat_toks, &flat_ws, 4, true, false, 4, 64, 4, 10,
        );
        assert!(!plan.use_compact);
        assert!(plan.u_toks.is_empty());
        assert_eq!(plan.cpu_num_tokens, 4);
        assert_eq!(plan.cold_toks, vec![0, 2, 3]);
    }

    #[test]
    fn asymmetric_budget_biases_wide_ranks_higher_and_scales_short_prompts() {
        let (w_tiny, _, _, _) = resolve_prefill_cpu_budget(32, true, 0.36, 1, 4096);
        let (w_short, _, _, _) = resolve_prefill_cpu_budget(96, true, 0.36, 1, 4096);
        let (n_short, _, _, _) = resolve_prefill_cpu_budget(96, true, 0.36, -1, 4096);
        assert!(w_tiny > w_short && w_short > n_short);
        let (w_long, _, _, cap) = resolve_prefill_cpu_budget(12288, true, 0.36, 1, 4096);
        let (n_long, _, _, _) = resolve_prefill_cpu_budget(12288, true, 0.36, -1, 4096);
        assert!(w_long > n_long);
        assert_eq!(cap, 4096);
    }

    #[test]
    fn dual_lane_cold_cap_keeps_lru_warm_and_balances_asymmetric_tp4() {
        let mk = |len| ColdGroupSpan {
            eid: 0,
            cidx: 0,
            start: 0,
            len,
        };
        // Single miss always stages into GPU LRU (hidden behind hot GPU compute, warms LRU).
        assert_eq!(
            resolve_dual_lane_gpu_cold_cap(&[mk(1)], true, true, 1, 60, 65, 9),
            1
        );
        // 2 singleton misses split 1 GPU LRU + 1 Zen 4 CPU.
        assert_eq!(
            resolve_dual_lane_gpu_cold_cap(&[mk(1), mk(1)], true, true, 1, 60, 65, 9),
            1
        );
        // 8 misses: wide rank streams 50% (4 GPU / 4 CPU), narrow rank streams 65% (5 GPU / 3 CPU).
        let eight = [mk(3), mk(2), mk(2), mk(1), mk(1), mk(1), mk(1), mk(1)];
        let w_cap = resolve_dual_lane_gpu_cold_cap(&eight, true, true, 1, 50, 65, 9);
        let n_cap = resolve_dual_lane_gpu_cold_cap(&eight, true, true, -1, 50, 65, 9);
        assert_eq!(w_cap, 4);
        assert_eq!(n_cap, 5);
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
