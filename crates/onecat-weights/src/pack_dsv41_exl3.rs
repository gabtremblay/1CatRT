// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Pure-Rust hybrid `.1cw` packer for EXL3 DeepSeek-V4.1 checkpoints.
//
// Packs ONLY the ~12 GiB non-expert weights (embed, norm, lm_head, MLA, mHC,
// compressor, indexer, router gate, shared_experts, optional vision) into TP-sharded
// `.1cw` files (dequantizing EXL3 `mul1`+H128 dense projections into FP8 block-32 for
// native SM70 QPN8 kernels and FP16 for lm_head), while leaving the 384 routed EXL3
// experts in the source safetensors directory for tiered VRAM+RAM loading.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::exl3::{
    f32_slice_to_fp16_bytes, load_dequant_exl3_linear_f32, quantize_f32_to_fp8_block32,
};
use crate::pack_dsv41::{
    DsparkPackOptions, Dsv41PackOptions, compute_stage_layer_range, pack_deepseek_v41_dspark,
    resolve_pp_partition,
};
use crate::pack_dsv41_dspark_exl3::{has_embedded_exl3_dspark, pack_deepseek_v41_dspark_exl3};
use crate::pack_dsv41_layers::{
    PreparedRepEntry, PreparedShardedEntry, emit_rep_bytes, emit_rep_fp16, finalize_and_verify,
    prepare_rep_fp16_entry, prepare_rep_fp32_entry, write_sharded_entries_parallel,
};
use crate::pack_ops::concat_rows;
use crate::pack_qwen4_aux::{
    packer_threads, row_slice_bytes, run_ordered_pipeline, split_cols_tp, write_ranks_parallel,
};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_f32_raw, bytes_to_fp16_raw, copy_support_files_with_compat,
};

/// Returns `true` when `config.json` declares `quantization_config.quant_method == "exl3"`.
pub fn is_exl3_checkpoint(cfg_root: &Value) -> bool {
    let text = cfg_root.get("text_config").unwrap_or(cfg_root);
    let qc = cfg_root
        .get("quantization_config")
        .or_else(|| text.get("quantization_config"));
    qc.and_then(|q| q.get("quant_method"))
        .and_then(Value::as_str)
        .is_some_and(|m| m.eq_ignore_ascii_case("exl3"))
}

pub(crate) fn prepare_exl3_rep_fp8_linear(
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    canon_prefix: &str,
) -> Result<[PreparedRepEntry; 2]> {
    let (w_f32, n, k) = load_dequant_exl3_linear_f32(store, hf_prefix)?;
    let (codes, scales, sn, sk) = quantize_f32_to_fp8_block32(&w_f32, n, k)?;
    Ok([
        PreparedRepEntry {
            name: format!("{canon_prefix}.weight"),
            bytes: codes,
            dtype: "fp8_e4m3",
            layout: "fp8_block32",
            shape: vec![n as i64, k as i64],
        },
        PreparedRepEntry {
            name: format!("{canon_prefix}.weight_scale_inv"),
            bytes: scales,
            dtype: "fp32",
            layout: "fp8_block32",
            shape: vec![sn as i64, sk as i64],
        },
    ])
}

struct Fp8Block32<'a> {
    codes: &'a [u8],
    scales: &'a [u8],
    n: usize,
    k: usize,
    sn: usize,
    sk: usize,
}

fn shard_fp8_block32_pair(
    canon_prefix: &str,
    m: &Fp8Block32<'_>,
    split_cols: bool,
    tp: usize,
) -> Result<[PreparedShardedEntry; 2]> {
    let (codes, scales_bytes, n, k, sn, sk) = (m.codes, m.scales, m.n, m.k, m.sn, m.sk);
    let (w_per_rank, w_shape, s_per_rank, s_shape) = if !split_cols {
        if !n.is_multiple_of(tp) || !sn.is_multiple_of(tp) {
            bail!("cannot col-shard '{canon_prefix}' n={n}, sn={sn} for tp={tp}");
        }
        let nc = n / tp;
        let sc = sn / tp;
        let mut w_out = Vec::with_capacity(tp);
        let mut s_out = Vec::with_capacity(tp);
        for r in 0..tp {
            w_out.push(row_slice_bytes(codes, &[n, k], 1, r * nc, nc)?.to_vec());
            s_out.push(row_slice_bytes(scales_bytes, &[sn, sk], 4, r * sc, sc)?.to_vec());
        }
        (
            w_out,
            vec![nc as i64, k as i64],
            s_out,
            vec![sc as i64, sk as i64],
        )
    } else {
        if !k.is_multiple_of(tp) || !sk.is_multiple_of(tp) {
            bail!("cannot row-shard '{canon_prefix}' k={k}, sk={sk} for tp={tp}");
        }
        let kc = k / tp;
        let sc = sk / tp;
        (
            split_cols_tp(codes, n, k, 1, tp)?,
            vec![n as i64, kc as i64],
            split_cols_tp(scales_bytes, sn, sk, 4, tp)?,
            vec![sn as i64, sc as i64],
        )
    };
    Ok([
        PreparedShardedEntry {
            name: format!("{canon_prefix}.weight"),
            dtype: "fp8_e4m3",
            layout: "fp8_block32",
            shape: w_shape,
            per_rank: w_per_rank,
        },
        PreparedShardedEntry {
            name: format!("{canon_prefix}.weight_scale_inv"),
            dtype: "fp32",
            layout: "fp8_block32",
            shape: s_shape,
            per_rank: s_per_rank,
        },
    ])
}

pub(crate) fn prepare_exl3_sharded_fp8_linear(
    store: &RawSafetensorsStore,
    hf_prefix: &str,
    canon_prefix: &str,
    split_cols: bool,
    tp: usize,
) -> Result<[PreparedShardedEntry; 2]> {
    let (w_f32, n, k) = load_dequant_exl3_linear_f32(store, hf_prefix)?;
    let (codes, scales, sn, sk) = quantize_f32_to_fp8_block32(&w_f32, n, k)?;
    shard_fp8_block32_pair(
        canon_prefix,
        &Fp8Block32 {
            codes: &codes,
            scales: &scales,
            n,
            k,
            sn,
            sk,
        },
        split_cols,
        tp,
    )
}

pub(crate) fn prepare_exl3_wo_a_sharded(
    store: &RawSafetensorsStore,
    src_lp: &str,
    dst_lp: &str,
    tp: usize,
) -> Result<[PreparedShardedEntry; 2]> {
    let direct_tr = format!("{src_lp}.attn.wo_a.trellis");
    if store.has(&direct_tr) {
        return prepare_exl3_sharded_fp8_linear(
            store,
            &format!("{src_lp}.attn.wo_a"),
            &format!("{dst_lp}.attn.wo_a"),
            false,
            tp,
        );
    }
    // EXL3 DeepSeek-V4.1 stores grouped wo_a as 8 independent slices: `wo_a.slice.0..7`.
    let mut n_slices = 0usize;
    while store.has(&format!("{src_lp}.attn.wo_a.slice.{n_slices}.trellis")) {
        n_slices += 1;
    }
    if n_slices == 0 || !n_slices.is_multiple_of(tp) {
        bail!("EXL3 '{src_lp}.attn.wo_a.slice.*' count={n_slices} not divisible by tp={tp}");
    }
    let slices_per_rank = n_slices / tp;
    let mut w_per_rank = Vec::with_capacity(tp);
    let mut s_per_rank = Vec::with_capacity(tp);
    let mut rank_n = 0usize;
    let mut rank_k = 0usize;
    let mut rank_sn = 0usize;
    let mut rank_sk = 0usize;

    for r in 0..tp {
        let mut rw = Vec::new();
        let mut rs = Vec::new();
        let mut acc_n = 0usize;
        let mut acc_sn = 0usize;
        for s_off in 0..slices_per_rank {
            let sid = r * slices_per_rank + s_off;
            let pref = format!("{src_lp}.attn.wo_a.slice.{sid}");
            let (wf, n, k) = load_dequant_exl3_linear_f32(store, &pref)?;
            let (c, sc, sn, sk) = quantize_f32_to_fp8_block32(&wf, n, k)?;
            if rank_k == 0 {
                rank_k = k;
                rank_sk = sk;
            }
            rw.extend_from_slice(&c);
            rs.extend_from_slice(&sc);
            acc_n += n;
            acc_sn += sn;
        }
        rank_n = acc_n;
        rank_sn = acc_sn;
        w_per_rank.push(rw);
        s_per_rank.push(rs);
    }

    Ok([
        PreparedShardedEntry {
            name: format!("{dst_lp}.attn.wo_a.weight"),
            dtype: "fp8_e4m3",
            layout: "fp8_block32",
            shape: vec![rank_n as i64, rank_k as i64],
            per_rank: w_per_rank,
        },
        PreparedShardedEntry {
            name: format!("{dst_lp}.attn.wo_a.weight_scale_inv"),
            dtype: "fp32",
            layout: "fp8_block32",
            shape: vec![rank_sn as i64, rank_sk as i64],
            per_rank: s_per_rank,
        },
    ])
}

pub(crate) fn prepare_exl3_shared_expert(
    store: &RawSafetensorsStore,
    src_lp: &str,
    dst_lp: &str,
    tp: usize,
) -> Result<Vec<PreparedShardedEntry>> {
    let sp = format!("{src_lp}.ffn.shared_experts");
    let dp = format!("{dst_lp}.ffn.shared_experts");
    let (w1_f, n1, k1) = load_dequant_exl3_linear_f32(store, &format!("{sp}.w1"))?;
    let (w3_f, n3, k3) = load_dequant_exl3_linear_f32(store, &format!("{sp}.w3"))?;
    if n1 != n3 || k1 != k3 || !n1.is_multiple_of(tp) {
        bail!("EXL3 shared_experts '{sp}' incompatible shapes ({n1},{k1}) vs ({n3},{k3}) tp={tp}");
    }
    let (c1, s1, sn1, sk1) = quantize_f32_to_fp8_block32(&w1_f, n1, k1)?;
    let (c3, s3, sn3, _sk3) = quantize_f32_to_fp8_block32(&w3_f, n3, k3)?;
    if sn1 != sn3 || !sn1.is_multiple_of(tp) {
        bail!("EXL3 shared_experts '{sp}' scale rows {sn1} not divisible by tp={tp}");
    }
    let inter_local = n1 / tp;
    let s_local = sn1 / tp;
    let mut gu_w_ranks = Vec::with_capacity(tp);
    let mut gu_s_ranks = Vec::with_capacity(tp);
    for r in 0..tp {
        let w1r = row_slice_bytes(&c1, &[n1, k1], 1, r * inter_local, inter_local)?;
        let w3r = row_slice_bytes(&c3, &[n3, k3], 1, r * inter_local, inter_local)?;
        gu_w_ranks.push(concat_rows(&[w1r, w3r]));
        let s1r = row_slice_bytes(&s1, &[sn1, sk1], 4, r * s_local, s_local)?;
        let s3r = row_slice_bytes(&s3, &[sn3, sk1], 4, r * s_local, s_local)?;
        gu_s_ranks.push(concat_rows(&[s1r, s3r]));
    }
    let down = prepare_exl3_sharded_fp8_linear(
        store,
        &format!("{sp}.w2"),
        &format!("{dp}.down_proj"),
        true,
        tp,
    )?;
    let mut out = Vec::with_capacity(4);
    out.push(PreparedShardedEntry {
        name: format!("{dp}.gate_up_proj.weight"),
        dtype: "fp8_e4m3",
        layout: "fp8_block32",
        shape: vec![(2 * inter_local) as i64, k1 as i64],
        per_rank: gu_w_ranks,
    });
    out.push(PreparedShardedEntry {
        name: format!("{dp}.gate_up_proj.weight_scale_inv"),
        dtype: "fp32",
        layout: "fp8_block32",
        shape: vec![(2 * s_local) as i64, sk1 as i64],
        per_rank: gu_s_ranks,
    });
    out.extend(down);
    Ok(out)
}

fn prepare_exl3_rep_layer(store: &RawSafetensorsStore, l: usize) -> Result<Vec<PreparedRepEntry>> {
    let lp = format!("layers.{l}");
    let mut out = Vec::with_capacity(22);
    for suffix in [
        "attn_norm.weight",
        "ffn_norm.weight",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
    ] {
        let k = format!("{lp}.{suffix}");
        out.push(prepare_rep_fp16_entry(store, &k, k.clone())?);
    }
    for hc in ["hc_attn", "hc_ffn"] {
        out.push(prepare_rep_fp16_entry(
            store,
            &format!("{lp}.{hc}_fn"),
            format!("{lp}.{hc}_fn.weight"),
        )?);
        let bk = format!("{lp}.{hc}_base");
        out.push(prepare_rep_fp32_entry(store, &bk, bk.clone())?);
        let sk = format!("{lp}.{hc}_scale");
        out.push(prepare_rep_fp32_entry(store, &sk, sk.clone())?);
    }
    out.extend(prepare_exl3_rep_fp8_linear(
        store,
        &format!("{lp}.attn.wq_a"),
        &format!("{lp}.attn.wq_a"),
    )?);
    out.extend(prepare_exl3_rep_fp8_linear(
        store,
        &format!("{lp}.attn.wkv"),
        &format!("{lp}.attn.wkv"),
    )?);
    if store.has(&format!("{lp}.attn.compressor.wkv.weight")) {
        for sub in ["wkv.weight", "norm.weight", "wgate.weight"] {
            let k = format!("{lp}.attn.compressor.{sub}");
            if store.has(&k) {
                out.push(prepare_rep_fp16_entry(store, &k, k.clone())?);
            }
        }
    }
    if store.has(&format!("{lp}.attn.indexer.wk.weight")) {
        for sub in ["wk.weight", "k_norm.weight"] {
            let k = format!("{lp}.attn.indexer.{sub}");
            out.push(prepare_rep_fp16_entry(store, &k, k.clone())?);
        }
    }
    let gk = format!("{lp}.ffn.gate.weight");
    out.push(prepare_rep_fp16_entry(store, &gk, gk.clone())?);
    let gbk = format!("{lp}.ffn.gate.bias");
    out.push(prepare_rep_fp32_entry(store, &gbk, gbk.clone())?);
    let gbk_vl = format!("{lp}.ffn.gate.bias_vl");
    if store.has(&gbk_vl) {
        out.push(prepare_rep_fp32_entry(store, &gbk_vl, gbk_vl.clone())?);
    }
    Ok(out)
}

fn prepare_exl3_sharded_layer(
    store: &RawSafetensorsStore,
    lp: &str,
    tp: usize,
) -> Result<Vec<PreparedShardedEntry>> {
    let has_idx = store.has(&format!("{lp}.attn.indexer.wq_b.trellis"));
    std::thread::scope(|s| -> Result<Vec<PreparedShardedEntry>> {
        let h_wqb = s.spawn(|| {
            prepare_exl3_sharded_fp8_linear(
                store,
                &format!("{lp}.attn.wq_b"),
                &format!("{lp}.attn.wq_b"),
                false,
                tp,
            )
        });
        let h_woa = s.spawn(|| prepare_exl3_wo_a_sharded(store, lp, lp, tp));
        let h_wob = s.spawn(|| {
            prepare_exl3_sharded_fp8_linear(
                store,
                &format!("{lp}.attn.wo_b"),
                &format!("{lp}.attn.wo_b"),
                true,
                tp,
            )
        });
        let h_shared = s.spawn(|| prepare_exl3_shared_expert(store, lp, lp, tp));

        let sink_k = format!("{lp}.attn.attn_sink");
        let sink_m = store
            .meta(&sink_k)
            .ok_or_else(|| anyhow::anyhow!("missing '{sink_k}'"))?;
        if !sink_m.shape[0].is_multiple_of(tp) {
            bail!(
                "EXL3 '{sink_k}' dim0={} not divisible by tp={tp}",
                sink_m.shape[0]
            );
        }
        let sink_chunk = sink_m.shape[0] / tp;
        let sink_raw = store.read_tensor(&sink_k)?;
        let sink_eb = sink_m.dtype.elem_bytes();
        let mut sink_ranks = Vec::with_capacity(tp);
        for r in 0..tp {
            let sl = row_slice_bytes(
                &sink_raw,
                &sink_m.shape,
                sink_eb,
                r * sink_chunk,
                sink_chunk,
            )?;
            sink_ranks.push(bytes_to_f32_raw(sink_m.dtype, sl)?);
        }
        let sink_entry = PreparedShardedEntry {
            name: sink_k,
            dtype: "fp32",
            layout: "row_major",
            shape: vec![sink_chunk as i64],
            per_rank: sink_ranks,
        };

        let idx_entries = if has_idx {
            let idx_tp = tp.min(4);
            let mut v = Vec::with_capacity(3);
            let base_wqb = prepare_exl3_sharded_fp8_linear(
                store,
                &format!("{lp}.attn.indexer.wq_b"),
                &format!("{lp}.attn.indexer.wq_b"),
                false,
                idx_tp,
            )?;
            for mut entry in base_wqb {
                if idx_tp < tp {
                    entry.per_rank = (0..tp)
                        .map(|r| entry.per_rank[r % idx_tp].clone())
                        .collect();
                }
                v.push(entry);
            }
            let wpk = format!("{lp}.attn.indexer.weights_proj.weight");
            let wpm = store
                .meta(&wpk)
                .ok_or_else(|| anyhow::anyhow!("missing '{wpk}'"))?;
            if !wpm.shape[0].is_multiple_of(idx_tp) {
                bail!(
                    "EXL3 '{wpk}' rows={} not divisible by idx_tp={idx_tp}",
                    wpm.shape[0]
                );
            }
            let wpc = wpm.shape[0] / idx_tp;
            let wp_raw = store.read_tensor(&wpk)?;
            let wp_eb = wpm.dtype.elem_bytes();
            let mut wp_ranks = Vec::with_capacity(tp);
            for r in 0..tp {
                let rs = r % idx_tp;
                let sl = row_slice_bytes(&wp_raw, &wpm.shape, wp_eb, rs * wpc, wpc)?;
                wp_ranks.push(bytes_to_fp16_raw(wpm.dtype, sl)?);
            }
            v.push(PreparedShardedEntry {
                name: wpk,
                dtype: "fp16",
                layout: "row_major",
                shape: vec![wpc as i64, wpm.shape[1] as i64],
                per_rank: wp_ranks,
            });
            v
        } else {
            Vec::new()
        };

        let mut out = Vec::with_capacity(14);
        out.extend(
            h_wqb
                .join()
                .map_err(|_| anyhow::anyhow!("exl3 wq_b worker panicked"))??,
        );
        out.extend(
            h_woa
                .join()
                .map_err(|_| anyhow::anyhow!("exl3 wo_a worker panicked"))??,
        );
        out.extend(
            h_wob
                .join()
                .map_err(|_| anyhow::anyhow!("exl3 wo_b worker panicked"))??,
        );
        out.push(sink_entry);
        out.extend(idx_entries);
        out.extend(
            h_shared
                .join()
                .map_err(|_| anyhow::anyhow!("exl3 shared worker panicked"))??,
        );
        Ok(out)
    })
}

fn load_lm_head_fp16_bytes(store: &RawSafetensorsStore) -> Result<(Vec<u8>, usize, usize)> {
    if store.has("head.trellis") {
        let (wf, n, k) = load_dequant_exl3_linear_f32(store, "head")?;
        return Ok((f32_slice_to_fp16_bytes(&wf), n, k));
    }
    if store.has("lm_head.trellis") {
        let (wf, n, k) = load_dequant_exl3_linear_f32(store, "lm_head")?;
        return Ok((f32_slice_to_fp16_bytes(&wf), n, k));
    }
    let hk = store
        .resolve_key(&["head.weight", "lm_head.weight"])
        .ok_or_else(|| anyhow::anyhow!("missing head/lm_head weight or trellis"))?;
    let hm = store
        .meta(&hk)
        .ok_or_else(|| anyhow::anyhow!("missing head metadata '{hk}'"))?;
    let raw = store.read_tensor(&hk)?;
    let fp16 = bytes_to_fp16_raw(hm.dtype, &raw)?;
    Ok((fp16, hm.shape[0], hm.shape[1]))
}

/// Packs non-expert weights of an EXL3 DeepSeek-V4.1 checkpoint into hybrid `.1cw` v1 files.
pub fn pack_deepseek_v41_exl3_stage(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)?;
    let cfg_raw = fs::read_to_string(model_dir.join("config.json"))
        .with_context(|| format!("failed reading config.json in '{}'", model_dir.display()))?;
    let cfg_root: Value = serde_json::from_str(&cfg_raw)?;
    let text = cfg_root.get("text_config").unwrap_or(&cfg_root);
    let arch = cfg_root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("DeepseekV41ForCausalLM")
        .to_string();
    let num_layers = text
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(40) as usize;
    let num_experts = text
        .get("n_routed_experts")
        .or_else(|| text.get("num_experts"))
        .and_then(Value::as_u64)
        .unwrap_or(384) as usize;
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4 | 8) {
        bail!("DeepSeek-V4.1 EXL3 packer requires tp_size in {{1, 2, 4, 8}} (got {tp})");
    }
    let pp = opts.pp_size;
    let stage = opts.pp_stage;
    let pp_counts = resolve_pp_partition(num_layers, pp, opts.layer_split.as_deref())?;
    let (start_layer, end_layer) =
        compute_stage_layer_range(num_layers, pp, stage, opts.layer_split.as_deref())?;
    let is_first = stage == 0;
    let is_last = stage + 1 == pp;
    let shard_lm_head = opts.shard_lm_head && tp > 1;

    info!(
        model = %model_dir.display(),
        arch = %arch,
        pp, tp, stage, start_layer, end_layer, num_experts,
        workers = packer_threads(),
        "packing DeepSeek-V4.1 EXL3 non-expert weights to hybrid .1cw (routed experts stay in EXL3)"
    );

    let store = RawSafetensorsStore::open(model_dir)?;
    let mut writers: Vec<StreamingOnecwWriter> = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                pp as u32,
                stage as u32,
                Some(start_layer),
                Some(end_layer),
                &arch,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    // Phase 1: Replicated tensors
    if is_first {
        let ek = store
            .resolve_key(&["embed.weight", "model.embed_tokens.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing embed weight"))?;
        emit_rep_fp16(
            &mut writers,
            &store,
            &ek,
            "embed_tokens.weight",
            opts.checksum,
        )?;
        store.release_shard(&ek);
    }
    if is_last {
        let nk = store
            .resolve_key(&["norm.weight", "model.norm.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing final norm.weight"))?;
        emit_rep_fp16(&mut writers, &store, &nk, "norm.weight", opts.checksum)?;
        if !shard_lm_head {
            let (fp16, n, k) = load_lm_head_fp16_bytes(&store)?;
            emit_rep_bytes(
                &mut writers,
                "lm_head.weight",
                &fp16,
                "fp16",
                "row_major",
                vec![n as i64, k as i64],
                opts.checksum,
            )?;
        }
    }

    let stage_layers = end_layer.saturating_sub(start_layer);
    run_ordered_pipeline(
        stage_layers,
        4,
        packer_threads().min(4),
        |off| prepare_exl3_rep_layer(&store, start_layer + off),
        |_off, entries| {
            for e in entries {
                emit_rep_bytes(
                    &mut writers,
                    &e.name,
                    &e.bytes,
                    e.dtype,
                    e.layout,
                    e.shape,
                    opts.checksum,
                )?;
            }
            Ok(())
        },
    )?;
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: TP-sharded non-expert tensors (routed EXL3 experts intentionally omitted!)
    run_ordered_pipeline(
        stage_layers,
        2,
        packer_threads().min(2),
        |off| prepare_exl3_sharded_layer(&store, &format!("layers.{}", start_layer + off), tp),
        |_off, entries| {
            write_sharded_entries_parallel(&mut writers, &entries, opts.checksum)?;
            write_ranks_parallel(&mut writers, |_r, w| w.flush_data())
        },
    )?;

    if is_last && shard_lm_head {
        let (fp16, vocab, hidden) = load_lm_head_fp16_bytes(&store)?;
        if !vocab.is_multiple_of(tp) {
            bail!("EXL3 lm_head vocab={vocab} not divisible by tp={tp}");
        }
        let vc = vocab / tp;
        let mut per_rank = Vec::with_capacity(tp);
        for r in 0..tp {
            per_rank.push(row_slice_bytes(&fp16, &[vocab, hidden], 2, r * vc, vc)?.to_vec());
        }
        let head_entry = PreparedShardedEntry {
            name: "lm_head.weight".to_string(),
            dtype: "fp16",
            layout: "row_major",
            shape: vec![vc as i64, hidden as i64],
            per_rank,
        };
        write_sharded_entries_parallel(&mut writers, &[head_entry], opts.checksum)?;
    }

    let stats = finalize_and_verify(writers, opts.skip_verify)?;
    let copied = copy_support_files_with_compat(model_dir, out_dir)?;
    let total_disk: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();

    let stage_meta = json!({
        "model_arch": arch,
        "quant_scheme": "exl3",
        "exl3_source_dir": model_dir.display().to_string(),
        "model_dir": model_dir.display().to_string(),
        "pp_size": pp,
        "tp_size": tp,
        "pp_stage": stage,
        "pp_partition": pp_counts,
        "start_layer": start_layer,
        "end_layer": end_layer,
        "num_experts": num_experts,
        "routed_experts_in_onecw": false,
        "dedup_replicated": opts.dedup_replicated,
        "shard_lm_head": shard_lm_head,
        "total_disk_bytes": total_disk,
        "pack_elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
        "copied_files": copied,
    });
    fs::write(
        out_dir.join("stage_info.json"),
        serde_json::to_vec_pretty(&stage_meta)?,
    )?;

    let mut has_dspark = false;
    if let Some(ref dspark_src) = opts.dspark_dir {
        let dspark_out = out_dir.join("dsv41_dspark");
        pack_deepseek_v41_dspark(
            dspark_src,
            &dspark_out,
            &DsparkPackOptions {
                tp_size: tp,
                embed_from: if pp > 1 {
                    Some(model_dir.to_path_buf())
                } else {
                    None
                },
                dedup_replicated: opts.dedup_replicated,
                checksum: opts.checksum,
                skip_verify: opts.skip_verify,
            },
        )?;
        has_dspark = true;
    } else if stage + 1 == pp && has_embedded_exl3_dspark(&store) {
        let dspark_out = out_dir.join("dsv41_dspark");
        pack_deepseek_v41_dspark_exl3(
            model_dir,
            &dspark_out,
            &DsparkPackOptions {
                tp_size: tp,
                embed_from: if pp > 1 {
                    Some(model_dir.to_path_buf())
                } else {
                    None
                },
                dedup_replicated: opts.dedup_replicated,
                checksum: opts.checksum,
                skip_verify: opts.skip_verify,
            },
        )?;
        has_dspark = true;
    }
    if has_dspark {
        let mut meta_obj = stage_meta;
        meta_obj["has_dspark"] = json!(true);
        fs::write(
            out_dir.join("stage_info.json"),
            serde_json::to_vec_pretty(&meta_obj)?,
        )?;
    }

    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: arch,
        tp_size: tp,
        pp_size: pp,
        total_disk_bytes: total_disk,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: has_dspark,
        has_dflash2: false,
    })
}
