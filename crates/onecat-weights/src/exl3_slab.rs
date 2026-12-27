// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — EXL3 Per-Expert Packed Slab Layout, H128 TP Sharding,
// Safetensors Slab Packer, and 3-Tier Global Hits/Byte Knapsack Planner.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use anyhow::{Result, bail};
use serde_json::Value;

use crate::exl3::raw_to_fp16_bytes;
use crate::st_reader::RawSafetensorsStore;

#[inline]
const fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) & !(a - 1)
}

/// Deterministic 256B-aligned per-expert packed slab layout matching CUDA/CPU kernels byte-for-byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exl3SlabLayout {
    pub k2: usize,
    pub num_suh_projs: usize,
    pub hidden_size: usize,
    pub inter_local: usize,
    pub off0: usize,
    pub b0: usize,
    pub off1: usize,
    pub b1: usize,
    pub off2: usize,
    pub b2: usize,
    pub off3: usize,
    pub b3: usize,
    pub off4: usize,
    pub b4: usize,
    pub off5: usize,
    pub b5: usize,
    pub payload_bytes: usize,
    pub slab_bytes: usize,
}

impl Exl3SlabLayout {
    pub fn compute(
        k2: usize,
        num_suh_projs: usize,
        hidden_size: usize,
        inter_local: usize,
    ) -> Result<Self> {
        if !hidden_size.is_multiple_of(128) || !inter_local.is_multiple_of(128) {
            bail!(
                "EXL3 slab dims (hidden={hidden_size}, inter_local={inter_local}) must be multiples of 128"
            );
        }
        if !matches!(num_suh_projs, 1 | 2) {
            bail!("EXL3 num_suh_projs must be 1 or 2, got {num_suh_projs}");
        }
        let kb_w13 = hidden_size / 16;
        let nb_w13 = inter_local / 16;
        let kb_w2 = inter_local / 16;
        let nb_w2 = hidden_size / 16;
        let w_u16 = 8 * k2;

        let b0 = 2 * kb_w13 * nb_w13 * w_u16 * 2;
        let b1 = kb_w2 * nb_w2 * w_u16 * 2;
        let b2 = num_suh_projs * hidden_size * 2;
        let b3 = 2 * inter_local * 2;
        let b4 = inter_local * 2;
        let b5 = hidden_size * 2;

        let off0 = 0;
        let off1 = align_up(off0 + b0, 256);
        let off2 = align_up(off1 + b1, 256);
        let off3 = align_up(off2 + b2, 256);
        let off4 = align_up(off3 + b3, 256);
        let off5 = align_up(off4 + b4, 256);
        let payload_bytes = off5 + b5;
        let slab_bytes = align_up(payload_bytes, 4096);
        Ok(Self {
            k2,
            num_suh_projs,
            hidden_size,
            inter_local,
            off0,
            b0,
            off1,
            b1,
            off2,
            b2,
            off3,
            b3,
            off4,
            b4,
            off5,
            b5,
            payload_bytes,
            slab_bytes,
        })
    }
}

/// Partitions `total_dim` (multiple of 128) into `world_size` H128-aligned contiguous slices.
/// For DeepSeek-V4.1 `(2304, 4)`: `[(0, 640), (640, 1280), (1280, 1792), (1792, 2304)]`.
pub fn h128_tp_bounds(total_dim: usize, world_size: usize) -> Result<Vec<(usize, usize)>> {
    if world_size == 0 || !total_dim.is_multiple_of(128) {
        bail!("h128_tp_bounds requires world_size > 0 and total_dim ({total_dim}) % 128 == 0");
    }
    let n_blk = total_dim / 128;
    let base = n_blk / world_size;
    let rem = n_blk % world_size;
    let mut bounds = Vec::with_capacity(world_size);
    let mut cur = 0usize;
    for r in 0..world_size {
        let cnt = base + usize::from(r < rem);
        if cnt == 0 {
            bail!("h128_tp_bounds: world_size={world_size} exceeds H128 blocks ({n_blk})");
        }
        bounds.push((cur * 128, (cur + cnt) * 128));
        cur += cnt;
    }
    Ok(bounds)
}

/// Packs one routed EXL3 expert (`w1`, `w3`, `w2`) sliced to H128 TP bounds `[i0..i1]` into `dst`.
pub fn pack_exl3_expert_slab_into(
    store: &RawSafetensorsStore,
    layer_id: usize,
    expert_id: usize,
    i0: usize,
    i1: usize,
    layout: &Exl3SlabLayout,
    dst: &mut [u8],
) -> Result<()> {
    let mut scratch = Vec::new();
    pack_exl3_expert_slab_with_scratch(
        store,
        layer_id,
        expert_id,
        i0,
        i1,
        layout,
        dst,
        &mut scratch,
    )
}

/// Packs one routed EXL3 expert using a caller-owned reusable `scratch` buffer and direct
/// row-sliced `pread` for `w2.trellis` (cutting disk I/O and eliminating per-tensor allocations).
#[allow(clippy::too_many_arguments)]
pub fn pack_exl3_expert_slab_with_scratch(
    store: &RawSafetensorsStore,
    layer_id: usize,
    expert_id: usize,
    i0: usize,
    i1: usize,
    layout: &Exl3SlabLayout,
    dst: &mut [u8],
    scratch: &mut Vec<u8>,
) -> Result<()> {
    if i1 <= i0 || i1 - i0 != layout.inter_local {
        bail!(
            "EXL3 TP slice [{i0}..{i1}] width does not match layout.inter_local ({})",
            layout.inter_local
        );
    }
    if dst.len() < layout.slab_bytes {
        bail!(
            "EXL3 slab buffer too small: {} < {}",
            dst.len(),
            layout.slab_bytes
        );
    }
    let ep = format!("layers.{layer_id}.ffn.experts.{expert_id}");
    let kb_w13 = layout.hidden_size / 16;
    let nb_local = layout.inter_local / 16;
    let nb0 = i0 / 16;
    let tile_bytes = 8 * layout.k2 * 2;
    let half_w13_bytes = kb_w13 * nb_local * tile_bytes;

    // 1. w1 & w3 trellis sliced along dim1 [nb0..nb0+nb_local] into off0 as [2, kb_w13, nb_local, w_u16]
    for (proj_idx, proj) in ["w1", "w3"].iter().enumerate() {
        let k = format!("{ep}.{proj}.trellis");
        let nb_full = store
            .meta(&k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?
            .shape[1];
        store.read_tensor_into(&k, scratch)?;
        let row_full_bytes = nb_full * tile_bytes;
        let row_sub_bytes = nb_local * tile_bytes;
        let base_out = layout.off0 + proj_idx * half_w13_bytes;
        for bk in 0..kb_w13 {
            let src_off = bk * row_full_bytes + nb0 * tile_bytes;
            let dst_off = base_out + bk * row_sub_bytes;
            dst[dst_off..dst_off + row_sub_bytes]
                .copy_from_slice(&scratch[src_off..src_off + row_sub_bytes]);
        }
    }

    // 2. w2 trellis sliced directly along dim0 [nb0..nb0+nb_local] via zero-copy pread!
    {
        let k = format!("{ep}.w2.trellis");
        store.read_row_slice_into(
            &k,
            nb0,
            nb_local,
            &mut dst[layout.off1..layout.off1 + layout.b1],
        )?;
    }

    // 3. w13_suh into off2
    let suh1_k = format!("{ep}.w1.suh");
    let suh1_dt = store
        .meta(&suh1_k)
        .ok_or_else(|| anyhow::anyhow!("missing '{suh1_k}'"))?
        .dtype;
    store.read_tensor_into(&suh1_k, scratch)?;
    let suh1_fp16 = raw_to_fp16_bytes(suh1_dt, scratch)?;
    let h_bytes = layout.hidden_size * 2;
    dst[layout.off2..layout.off2 + h_bytes].copy_from_slice(&suh1_fp16[..h_bytes]);
    if layout.num_suh_projs == 2 {
        let suh3_k = format!("{ep}.w3.suh");
        let suh3_dt = store
            .meta(&suh3_k)
            .ok_or_else(|| anyhow::anyhow!("missing '{suh3_k}'"))?
            .dtype;
        store.read_tensor_into(&suh3_k, scratch)?;
        let suh3_fp16 = raw_to_fp16_bytes(suh3_dt, scratch)?;
        dst[layout.off2 + h_bytes..layout.off2 + 2 * h_bytes]
            .copy_from_slice(&suh3_fp16[..h_bytes]);
    }

    // 4. w13_svh [w1.svh[i0..i1], w3.svh[i0..i1]] into off3
    let inter_bytes = layout.inter_local * 2;
    for (proj_idx, proj) in ["w1", "w3"].iter().enumerate() {
        let k = format!("{ep}.{proj}.svh");
        let dt = store
            .meta(&k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?
            .dtype;
        store.read_tensor_into(&k, scratch)?;
        let fp16 = raw_to_fp16_bytes(dt, scratch)?;
        let dst_off = layout.off3 + proj_idx * inter_bytes;
        dst[dst_off..dst_off + inter_bytes].copy_from_slice(&fp16[i0 * 2..i0 * 2 + inter_bytes]);
    }

    // 5. w2_suh [i0..i1] into off4
    {
        let k = format!("{ep}.w2.suh");
        let dt = store
            .meta(&k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?
            .dtype;
        store.read_tensor_into(&k, scratch)?;
        let fp16 = raw_to_fp16_bytes(dt, scratch)?;
        dst[layout.off4..layout.off4 + inter_bytes]
            .copy_from_slice(&fp16[i0 * 2..i0 * 2 + inter_bytes]);
    }

    // 6. w2_svh [0..H] into off5
    {
        let k = format!("{ep}.w2.svh");
        let dt = store
            .meta(&k)
            .ok_or_else(|| anyhow::anyhow!("missing '{k}'"))?
            .dtype;
        store.read_tensor_into(&k, scratch)?;
        let fp16 = raw_to_fp16_bytes(dt, scratch)?;
        dst[layout.off5..layout.off5 + h_bytes].copy_from_slice(&fp16[..h_bytes]);
    }
    Ok(())
}

/// Global 3-tier hits/byte knapsack placement across layers.
#[derive(Debug, Clone)]
pub struct Exl3TierPlan {
    /// Per local layer: expert IDs placed in Hot VRAM (Tier 0).
    pub hot_ids: Vec<Vec<usize>>,
    /// Per local layer: expert IDs placed in Host RAM, ordered descending by hits (pinned prefix first).
    pub cold_ids: Vec<Vec<usize>>,
    /// Per local layer: how many leading entries in `cold_ids[l]` belong to Tier 1 (pinned RAM).
    pub n_pinned: Vec<usize>,
    pub used_vram_bytes: usize,
    pub used_pin_bytes: usize,
    pub total_cold_bytes: usize,
    pub hot_hit_ratio: f64,
    pub hot_plus_pin_hit_ratio: f64,
}

/// Computes a global hits/byte 3-tier placement across `layer_ids` (`start_layer..end_layer`).
#[allow(clippy::too_many_arguments)]
pub fn compute_exl3_global_tier_plan(
    freq_path: Option<&Path>,
    layer_ids: &[usize],
    layer_k2: &[usize],
    num_experts: usize,
    vram_budget_bytes: usize,
    pin_budget_bytes: usize,
    hidden_size: usize,
    inter_local: usize,
    num_suh_projs: usize,
) -> Result<Exl3TierPlan> {
    let n_local = layer_ids.len();
    if layer_k2.len() != n_local {
        bail!("layer_k2 len {} != layer_ids len {n_local}", layer_k2.len());
    }
    let freq_root: Option<Value> = freq_path
        .filter(|p| p.is_file())
        .and_then(|p| fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str(&s).ok());
    let per_layer_counts = freq_root.as_ref().and_then(|v| v.get("per_layer_counts"));

    let mut items: Vec<(f64, u64, usize, usize, usize, usize)> =
        Vec::with_capacity(n_local * num_experts);
    let mut total_hits: u64 = 0;

    for (li, &lid) in layer_ids.iter().enumerate() {
        let layout =
            Exl3SlabLayout::compute(layer_k2[li], num_suh_projs, hidden_size, inter_local)?;
        let counts_arr = per_layer_counts.and_then(|plc| {
            plc.get(lid.to_string())
                .or_else(|| plc.get(lid))
                .and_then(Value::as_array)
        });
        for e in 0..num_experts {
            let c = counts_arr
                .and_then(|a| a.get(e))
                .and_then(Value::as_u64)
                .unwrap_or(1);
            total_hits = total_hits.saturating_add(c);
            let score = (c as f64) / (layout.payload_bytes.max(1) as f64);
            items.push((score, c, layout.payload_bytes, layout.slab_bytes, li, e));
        }
    }

    // Descending by hits/byte, tie-break deterministically by hits desc, layer asc, expert asc.
    items.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.4.cmp(&b.4))
            .then_with(|| a.5.cmp(&b.5))
    });

    let mut hot_ids = vec![Vec::new(); n_local];
    let mut cold_with_freq: Vec<Vec<(u64, usize, usize)>> = vec![Vec::new(); n_local];
    let mut used_vram = 0usize;
    let mut total_cold_bytes = 0usize;
    let mut hot_hits = 0u64;

    for &(_, c, v_cost, s_cost, li, e) in &items {
        if used_vram.saturating_add(v_cost) <= vram_budget_bytes {
            used_vram += v_cost;
            hot_hits = hot_hits.saturating_add(c);
            hot_ids[li].push(e);
        } else {
            total_cold_bytes = total_cold_bytes.saturating_add(s_cost);
            cold_with_freq[li].push((c, s_cost, e));
        }
    }

    // Tier 1: allocate pinned RAM budget globally by highest hits/byte among remaining cold experts.
    let mut cold_candidates: Vec<(f64, u64, usize, usize, usize)> = Vec::new();
    for (li, list) in cold_with_freq.iter().enumerate() {
        for &(c, s_cost, e) in list {
            cold_candidates.push(((c as f64) / (s_cost.max(1) as f64), c, s_cost, li, e));
        }
    }
    cold_candidates.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.4.cmp(&b.4))
    });

    let mut pin_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_local];
    let mut used_pin = 0usize;
    let mut pin_hits = 0u64;
    for &(_, c, s_cost, li, e) in &cold_candidates {
        if used_pin.saturating_add(s_cost) <= pin_budget_bytes {
            used_pin += s_cost;
            pin_hits = pin_hits.saturating_add(c);
            pin_sets[li].insert(e);
        }
    }

    // Order each layer's cold list: Tier 1 pinned first (freq desc), then Tier 2 pageable (freq desc).
    let mut cold_ids = vec![Vec::new(); n_local];
    let mut n_pinned = vec![0usize; n_local];
    for li in 0..n_local {
        hot_ids[li].sort_unstable();
        let mut pinned = Vec::new();
        let mut pageable = Vec::new();
        for &(c, _, e) in &cold_with_freq[li] {
            if pin_sets[li].contains(&e) {
                pinned.push((c, e));
            } else {
                pageable.push((c, e));
            }
        }
        pinned.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        pageable.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        n_pinned[li] = pinned.len();
        cold_ids[li].extend(pinned.into_iter().map(|(_, e)| e));
        cold_ids[li].extend(pageable.into_iter().map(|(_, e)| e));
    }

    let denom = total_hits.max(1) as f64;
    Ok(Exl3TierPlan {
        hot_ids,
        cold_ids,
        n_pinned,
        used_vram_bytes: used_vram,
        used_pin_bytes: used_pin,
        total_cold_bytes,
        hot_hit_ratio: (hot_hits as f64) / denom,
        hot_plus_pin_hit_ratio: ((hot_hits + pin_hits) as f64) / denom,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::{
        EXL3_MUL1_BIAS, decode_mul1_f32, fwht128_in_place, quantize_f32_to_fp8_block32,
    };

    #[test]
    fn h128_tp4_bounds_match_deepseek_v41() {
        let b = h128_tp_bounds(2304, 4).unwrap();
        assert_eq!(b, vec![(0, 640), (640, 1280), (1280, 1792), (1792, 2304)]);
        assert_eq!(b.iter().map(|(s, e)| e - s).sum::<usize>(), 2304);
        assert!(b.iter().all(|(s, e)| s % 128 == 0 && e % 128 == 0));
    }

    #[test]
    fn fwht128_is_self_inverse() {
        let mut v: Vec<f32> = (0..128).map(|i| (i as f32 * 0.13).sin()).collect();
        let orig = v.clone();
        fwht128_in_place(&mut v);
        fwht128_in_place(&mut v);
        for (a, b) in orig.iter().zip(v.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn mul1_codebook_range_and_zero_determinism() {
        let v0 = decode_mul1_f32(0);
        assert!((v0 - EXL3_MUL1_BIAS).abs() < 1e-6);
        let vmax = decode_mul1_f32(0x1234);
        assert!(vmax.is_finite() && vmax.abs() < 4.5);
    }

    #[test]
    fn slab_layout_alignment_and_offsets_match_spec() {
        let l = Exl3SlabLayout::compute(6, 1, 5120, 640).unwrap();
        assert_eq!(l.off0, 0);
        assert_eq!(l.off1 % 256, 0);
        assert_eq!(l.off2 % 256, 0);
        assert_eq!(l.off3 % 256, 0);
        assert_eq!(l.off4 % 256, 0);
        assert_eq!(l.off5 % 256, 0);
        assert_eq!(l.slab_bytes % 4096, 0);
        assert!(l.slab_bytes >= l.payload_bytes);
        // K2=6 (3.0 bpw), H=5120, I=640: ~3.69 MiB per expert
        assert!(l.payload_bytes > 3_500_000 && l.payload_bytes < 4_200_000);
    }

    #[test]
    fn fp8_block32_quantization_roundtrip_accuracy() {
        let (n, k) = (64, 64);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32 * 0.017).cos()) * 0.5)
            .collect();
        let (codes, scales_b, sn, sk) = quantize_f32_to_fp8_block32(&w, n, k).unwrap();
        assert_eq!((sn, sk), (2, 2));
        assert_eq!(codes.len(), n * k);
        assert_eq!(scales_b.len(), sn * sk * 4);
        let scales: Vec<f32> = scales_b
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        for r in 0..n {
            for c in 0..k {
                let q = crate::pack_ops::fp8_e4m3_to_f32(codes[r * k + c]);
                let recon = q * scales[(r / 32) * sk + (c / 32)];
                assert!((recon - w[r * k + c]).abs() < 0.05);
            }
        }
    }

    #[test]
    fn global_tier_plan_packs_vram_then_pinned_then_pageable() {
        let layout = Exl3SlabLayout::compute(6, 1, 5120, 640).unwrap();
        let plan = compute_exl3_global_tier_plan(
            None,
            &[0, 1],
            &[6, 6],
            8,
            layout.payload_bytes * 5,
            layout.slab_bytes * 4,
            5120,
            640,
            1,
        )
        .unwrap();
        let total_hot: usize = plan.hot_ids.iter().map(Vec::len).sum();
        let total_cold: usize = plan.cold_ids.iter().map(Vec::len).sum();
        let total_pin: usize = plan.n_pinned.iter().sum();
        assert_eq!(total_hot, 5);
        assert_eq!(total_cold, 11);
        assert_eq!(total_pin, 4);
    }
}
