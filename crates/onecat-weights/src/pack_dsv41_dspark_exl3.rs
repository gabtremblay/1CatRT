// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Pure-Rust EXL3 DSpark-5 3-layer speculative drafter `.1cw` sidecar packer.
//
// Reads embedded EXL3 `mtp.0..2.*` tensors (Flash-1214 `markov_w1`/`markov_w2` or Flash-1017
// `embed`/`head`, grouped `wo_a.slice.0..7`, and 128 routed experts per layer), dequantizes
// them in pure Rust, and emits a native TP-sharded `dsv41_dspark/rank{r}.1cw` sidecar:
//   - Dense projections & shared experts -> FP8 block-32 (prepacked to SM70 QPN8 at load)
//   - 3x128 routed experts -> MXFP4 UE8M0 `mxfp4_v41` (prepacked to SM70 QPN at load)
//   - On PP1 (`embed_from = None`), omits `embed_tokens.weight` so `DeepseekV41Rank` reuses
//     the main model's embedding table directly (saving 1.26 GiB VRAM/GPU + 5 GiB disk).

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, bail};
use serde_json::Value;
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::exl3::{load_dequant_exl3_linear_f32, quantize_f32_to_mxfp4_v41};
use crate::pack_dsv41::DsparkPackOptions;
use crate::pack_dsv41_exl3::{
    prepare_exl3_rep_fp8_linear, prepare_exl3_sharded_fp8_linear, prepare_exl3_shared_expert,
    prepare_exl3_wo_a_sharded,
};
use crate::pack_dsv41_layers::{
    PreparedShardedEntry, emit_rep_bytes, emit_rep_fp16, emit_rep_fp32, finalize_and_verify,
    load_embed_tokens_fp16, write_sharded_entries_parallel,
};
use crate::pack_qwen4_aux::{
    packer_threads, row_slice_bytes, run_ordered_pipeline, split_cols_tp, write_ranks_parallel,
};
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_bf16_raw, bytes_to_f32_raw, copy_support_files_with_compat,
};

const EXL3_DSPARK_EXPERT_BATCH: usize = 8;

/// Returns `true` when `store` contains embedded EXL3 DSpark-5 `mtp.0..2.*` tensors.
pub fn has_embedded_exl3_dspark(store: &RawSafetensorsStore) -> bool {
    store.has("mtp.0.main_proj.trellis")
        && store.has("mtp.0.ffn.experts.0.w1.trellis")
        && (store.has("mtp.2.markov_head.markov_w1.weight")
            || store.has("mtp.2.markov_head.embed.weight"))
}

struct Exl3Mxfp4Batch {
    w_ranks: Vec<Vec<u8>>,
    s_ranks: Vec<Vec<u8>>,
}

fn emit_exl3_mxfp4_experts_streaming(
    writers: &mut [StreamingOnecwWriter],
    store: &RawSafetensorsStore,
    src_lp: &str,
    dst_lp: &str,
    num_experts: usize,
    checksum: bool,
) -> Result<()> {
    let tp = writers.len();
    let ep0 = format!("{src_lp}.ffn.experts.0");
    let (_, inter_full, hidden) = load_dequant_exl3_linear_f32(store, &format!("{ep0}.w1"))?;
    if !inter_full.is_multiple_of(tp) {
        bail!("EXL3 DSpark5 inter_full={inter_full} not divisible by tp={tp}");
    }
    let inter_local = inter_full / tp;
    if !inter_local.is_multiple_of(32) || !hidden.is_multiple_of(32) {
        bail!(
            "EXL3 DSpark5 MXFP4 requires inter_local={inter_local} and hidden={hidden} divisible by 32"
        );
    }
    let h_half = hidden / 2;
    let h_groups = hidden / 32;
    let i_local_half = inter_local / 2;
    let i_local_groups = inter_local / 32;
    let num_batches = num_experts.div_ceil(EXL3_DSPARK_EXPERT_BATCH);
    let workers = packer_threads().min(8);

    // Pass A: W13 (`[E, 2 * inter_local, H/2]` codes + `[E, 2 * inter_local, H/32]` scales)
    let w13_nbytes = (num_experts * 2 * inter_local * h_half) as u64;
    let mut w13_scales: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(num_experts * 2 * inter_local * h_groups))
        .collect();
    for w in writers.iter_mut() {
        w.begin_streamed_tensor(
            format!("{dst_lp}.ffn.experts.w13.weight"),
            "mxfp4_e2m1",
            "mxfp4_v41",
            vec![num_experts as i64, (2 * inter_local) as i64, h_half as i64],
            w13_nbytes,
            false,
            1.0,
            checksum,
        )?;
    }
    run_ordered_pipeline(
        num_batches,
        3,
        workers,
        |b_idx| -> Result<Exl3Mxfp4Batch> {
            let e_start = b_idx * EXL3_DSPARK_EXPERT_BATCH;
            let e_end = (e_start + EXL3_DSPARK_EXPERT_BATCH).min(num_experts);
            let cnt = e_end - e_start;
            let mut w_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * 2 * inter_local * h_half))
                .collect();
            let mut s_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * 2 * inter_local * h_groups))
                .collect();
            for e in e_start..e_end {
                let ep = format!("{src_lp}.ffn.experts.{e}");
                let (w1_f, n1, k1) = load_dequant_exl3_linear_f32(store, &format!("{ep}.w1"))?;
                let (w3_f, n3, k3) = load_dequant_exl3_linear_f32(store, &format!("{ep}.w3"))?;
                if n1 != inter_full || k1 != hidden || n3 != inter_full || k3 != hidden {
                    bail!(
                        "EXL3 DSpark5 '{ep}' shape mismatch w1=({n1},{k1}) w3=({n3},{k3}) expected ({inter_full},{hidden})"
                    );
                }
                let (c1, s1) = quantize_f32_to_mxfp4_v41(&w1_f, n1, k1)?;
                let (c3, s3) = quantize_f32_to_mxfp4_v41(&w3_f, n3, k3)?;
                for r in 0..tp {
                    let r0 = r * inter_local;
                    w_ranks[r].extend_from_slice(row_slice_bytes(
                        &c1,
                        &[inter_full, h_half],
                        1,
                        r0,
                        inter_local,
                    )?);
                    w_ranks[r].extend_from_slice(row_slice_bytes(
                        &c3,
                        &[inter_full, h_half],
                        1,
                        r0,
                        inter_local,
                    )?);
                    s_ranks[r].extend_from_slice(row_slice_bytes(
                        &s1,
                        &[inter_full, h_groups],
                        1,
                        r0,
                        inter_local,
                    )?);
                    s_ranks[r].extend_from_slice(row_slice_bytes(
                        &s3,
                        &[inter_full, h_groups],
                        1,
                        r0,
                        inter_local,
                    )?);
                }
            }
            Ok(Exl3Mxfp4Batch { w_ranks, s_ranks })
        },
        |_b_idx, batch| {
            write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&batch.w_ranks[r]))?;
            for (dst, src) in w13_scales.iter_mut().zip(&batch.s_ranks) {
                dst.extend_from_slice(src);
            }
            Ok(())
        },
    )?;
    write_ranks_parallel(writers, |r, w| {
        w.end_streamed_tensor()?;
        w.add_tensor(
            format!("{dst_lp}.ffn.experts.w13.scale"),
            Some(&w13_scales[r]),
            "uint8",
            "mxfp4_v41",
            vec![
                num_experts as i64,
                (2 * inter_local) as i64,
                h_groups as i64,
            ],
            w13_scales[r].len() as u64,
            false,
            1.0,
            checksum,
        )
    })?;

    // Pass B: W2 (`[E, H, inter_local/2]` codes + `[E, H, inter_local/32]` scales)
    let w2_nbytes = (num_experts * hidden * i_local_half) as u64;
    let mut w2_scales: Vec<Vec<u8>> = (0..tp)
        .map(|_| Vec::with_capacity(num_experts * hidden * i_local_groups))
        .collect();
    for w in writers.iter_mut() {
        w.begin_streamed_tensor(
            format!("{dst_lp}.ffn.experts.w2.weight"),
            "mxfp4_e2m1",
            "mxfp4_v41",
            vec![num_experts as i64, hidden as i64, i_local_half as i64],
            w2_nbytes,
            false,
            1.0,
            checksum,
        )?;
    }
    run_ordered_pipeline(
        num_batches,
        3,
        workers,
        |b_idx| -> Result<Exl3Mxfp4Batch> {
            let e_start = b_idx * EXL3_DSPARK_EXPERT_BATCH;
            let e_end = (e_start + EXL3_DSPARK_EXPERT_BATCH).min(num_experts);
            let cnt = e_end - e_start;
            let mut w_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * hidden * i_local_half))
                .collect();
            let mut s_ranks: Vec<Vec<u8>> = (0..tp)
                .map(|_| Vec::with_capacity(cnt * hidden * i_local_groups))
                .collect();
            for e in e_start..e_end {
                let ep = format!("{src_lp}.ffn.experts.{e}");
                let (w2_f, n2, k2) = load_dequant_exl3_linear_f32(store, &format!("{ep}.w2"))?;
                if n2 != hidden || k2 != inter_full {
                    bail!(
                        "EXL3 DSpark5 '{ep}.w2' shape ({n2},{k2}) != expected ({hidden},{inter_full})"
                    );
                }
                let (c2, s2) = quantize_f32_to_mxfp4_v41(&w2_f, n2, k2)?;
                let wc = split_cols_tp(&c2, hidden, i_local_half * tp, 1, tp)?;
                let sc = split_cols_tp(&s2, hidden, i_local_groups * tp, 1, tp)?;
                for r in 0..tp {
                    w_ranks[r].extend_from_slice(&wc[r]);
                    s_ranks[r].extend_from_slice(&sc[r]);
                }
            }
            Ok(Exl3Mxfp4Batch { w_ranks, s_ranks })
        },
        |_b_idx, batch| {
            write_ranks_parallel(writers, |r, w| w.write_streamed_chunk(&batch.w_ranks[r]))?;
            for (dst, src) in w2_scales.iter_mut().zip(&batch.s_ranks) {
                dst.extend_from_slice(src);
            }
            Ok(())
        },
    )?;
    write_ranks_parallel(writers, |r, w| {
        w.end_streamed_tensor()?;
        w.add_tensor(
            format!("{dst_lp}.ffn.experts.w2.scale"),
            Some(&w2_scales[r]),
            "uint8",
            "mxfp4_v41",
            vec![num_experts as i64, hidden as i64, i_local_groups as i64],
            w2_scales[r].len() as u64,
            false,
            1.0,
            checksum,
        )
    })?;
    Ok(())
}

/// Packs embedded EXL3 DSpark-5 `mtp.0..2.*` weights into a TP-sharded `.1cw` sidecar.
pub fn pack_deepseek_v41_dspark_exl3(
    model_dir: &Path,
    out_dir: &Path,
    opts: &DsparkPackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)?;
    let cfg: Value = serde_json::from_str(&fs::read_to_string(model_dir.join("config.json"))?)?;
    let store = RawSafetensorsStore::open(model_dir)?;
    let mut num_layers = 0usize;
    while store.has(&format!("mtp.{num_layers}.attn_norm.weight")) {
        num_layers += 1;
    }
    if num_layers == 0 {
        bail!(
            "EXL3 DSpark5 packer found no `mtp.*.attn_norm.weight` in {}",
            model_dir.display()
        );
    }
    let mut num_experts = 0usize;
    while store.has(&format!("mtp.0.ffn.experts.{num_experts}.w1.trellis")) {
        num_experts += 1;
    }
    if num_experts == 0 {
        num_experts = cfg
            .get("dspark_n_routed_experts")
            .and_then(Value::as_u64)
            .unwrap_or(128) as usize;
    }
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4 | 8) {
        bail!("EXL3 DSpark5 packer requires tp_size in {{1, 2, 4, 8}} (got {tp})");
    }
    let arch = "DSparkDeepseekV41ForCausalLM";
    let last_l = num_layers.saturating_sub(1);
    info!(
        src = %model_dir.display(),
        dst = %out_dir.display(),
        tp,
        num_layers,
        num_experts,
        include_embed = opts.embed_from.is_some(),
        "packing embedded EXL3 DSpark-5 sidecar (FP8 QPN8 dense + MXFP4 QPN experts)"
    );

    let mut writers: Vec<StreamingOnecwWriter> = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                1,
                0,
                Some(0),
                Some(num_layers),
                arch,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    // Phase 1: Replicated
    if let Some(ref ef) = opts.embed_from {
        let (eb, esh) = load_embed_tokens_fp16(ef)?;
        emit_rep_bytes(
            &mut writers,
            "embed_tokens.weight",
            &eb,
            "fp16",
            "row_major",
            esh,
            opts.checksum,
        )?;
    }
    for e in prepare_exl3_rep_fp8_linear(&store, "mtp.0.main_proj", "main_proj")? {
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
    emit_rep_fp16(
        &mut writers,
        &store,
        "mtp.0.main_norm.weight",
        "main_norm.weight",
        opts.checksum,
    )?;
    emit_rep_fp16(
        &mut writers,
        &store,
        &format!("mtp.{last_l}.norm.weight"),
        "norm.weight",
        opts.checksum,
    )?;
    let markov_emb_key = if store.has(&format!("mtp.{last_l}.markov_head.markov_w1.weight")) {
        format!("mtp.{last_l}.markov_head.markov_w1.weight")
    } else {
        format!("mtp.{last_l}.markov_head.embed.weight")
    };
    emit_rep_fp16(
        &mut writers,
        &store,
        &markov_emb_key,
        "markov_embed.weight",
        opts.checksum,
    )?;

    for l in 0..num_layers {
        let sp = format!("mtp.{l}");
        let dp = format!("layers.{l}");
        for suffix in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn.q_norm.weight",
            "attn.kv_norm.weight",
        ] {
            emit_rep_fp16(
                &mut writers,
                &store,
                &format!("{sp}.{suffix}"),
                &format!("{dp}.{suffix}"),
                opts.checksum,
            )?;
        }
        for hc in ["hc_attn", "hc_ffn"] {
            emit_rep_fp16(
                &mut writers,
                &store,
                &format!("{sp}.{hc}_fn"),
                &format!("{dp}.{hc}_fn.weight"),
                opts.checksum,
            )?;
            emit_rep_fp32(
                &mut writers,
                &store,
                &format!("{sp}.{hc}_base"),
                &format!("{dp}.{hc}_base"),
                opts.checksum,
            )?;
            emit_rep_fp32(
                &mut writers,
                &store,
                &format!("{sp}.{hc}_scale"),
                &format!("{dp}.{hc}_scale"),
                opts.checksum,
            )?;
        }
        for (s_sub, d_sub) in [("attn.wq_a", "attn.wq_a"), ("attn.wkv", "attn.wkv")] {
            for e in prepare_exl3_rep_fp8_linear(
                &store,
                &format!("{sp}.{s_sub}"),
                &format!("{dp}.{d_sub}"),
            )? {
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
        }
        emit_rep_fp16(
            &mut writers,
            &store,
            &format!("{sp}.ffn.gate.weight"),
            &format!("{dp}.ffn.gate.weight"),
            opts.checksum,
        )?;
        emit_rep_fp32(
            &mut writers,
            &store,
            &format!("{sp}.ffn.gate.bias"),
            &format!("{dp}.ffn.gate.bias"),
            opts.checksum,
        )?;
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }

    // Phase 2: Sharded
    for l in 0..num_layers {
        let sp = format!("mtp.{l}");
        let dp = format!("layers.{l}");
        let mut entries = Vec::with_capacity(11);
        entries.extend(prepare_exl3_sharded_fp8_linear(
            &store,
            &format!("{sp}.attn.wq_b"),
            &format!("{dp}.attn.wq_b"),
            false,
            tp,
        )?);
        entries.extend(prepare_exl3_wo_a_sharded(&store, &sp, &dp, tp)?);
        entries.extend(prepare_exl3_sharded_fp8_linear(
            &store,
            &format!("{sp}.attn.wo_b"),
            &format!("{dp}.attn.wo_b"),
            true,
            tp,
        )?);
        let sk = format!("{sp}.attn.attn_sink");
        let sm = store
            .meta(&sk)
            .ok_or_else(|| anyhow::anyhow!("missing '{sk}'"))?;
        if !sm.shape[0].is_multiple_of(tp) {
            bail!(
                "EXL3 DSpark5 '{sk}' dim0={} not divisible by tp={tp}",
                sm.shape[0]
            );
        }
        let sc = sm.shape[0] / tp;
        let s_raw = store.read_tensor(&sk)?;
        let s_eb = sm.dtype.elem_bytes();
        let mut sink_ranks = Vec::with_capacity(tp);
        for r in 0..tp {
            let sl = row_slice_bytes(&s_raw, &sm.shape, s_eb, r * sc, sc)?;
            sink_ranks.push(bytes_to_f32_raw(sm.dtype, sl)?);
        }
        entries.push(PreparedShardedEntry {
            name: format!("{dp}.attn.attn_sink"),
            dtype: "fp32",
            layout: "row_major",
            shape: vec![sc as i64],
            per_rank: sink_ranks,
        });
        entries.extend(prepare_exl3_shared_expert(&store, &sp, &dp, tp)?);
        write_sharded_entries_parallel(&mut writers, &entries, opts.checksum)?;
        emit_exl3_mxfp4_experts_streaming(
            &mut writers,
            &store,
            &sp,
            &dp,
            num_experts,
            opts.checksum,
        )?;
        write_ranks_parallel(&mut writers, |_r, w| w.flush_data())?;
    }

    // Vocab-sharded Markov head (`markov_w2.weight` on Flash-1214 or `head.weight` on Flash-1017)
    let mhk = if store.has(&format!("mtp.{last_l}.markov_head.markov_w2.weight")) {
        format!("mtp.{last_l}.markov_head.markov_w2.weight")
    } else {
        format!("mtp.{last_l}.markov_head.head.weight")
    };
    let mhm = store
        .meta(&mhk)
        .ok_or_else(|| anyhow::anyhow!("missing '{mhk}'"))?;
    if !mhm.shape[0].is_multiple_of(tp) {
        bail!(
            "EXL3 DSpark5 '{mhk}' rows={} not divisible by tp={tp}",
            mhm.shape[0]
        );
    }
    let vc = mhm.shape[0] / tp;
    let mh_raw = store.read_tensor(&mhk)?;
    let mh_eb = mhm.dtype.elem_bytes();
    let per_rank: Vec<Vec<u8>> = (0..tp)
        .map(|r| -> Result<Vec<u8>> {
            let sl = row_slice_bytes(&mh_raw, &mhm.shape, mh_eb, r * vc, vc)?;
            bytes_to_bf16_raw(mhm.dtype, sl)
        })
        .collect::<Result<Vec<_>>>()?;
    let markov_entry = PreparedShardedEntry {
        name: "markov_head.weight".to_string(),
        dtype: "bf16",
        layout: "row_major",
        shape: vec![vc as i64, mhm.shape[1] as i64],
        per_rank,
    };
    write_sharded_entries_parallel(&mut writers, &[markov_entry], opts.checksum)?;

    let stats = finalize_and_verify(writers, opts.skip_verify)?;
    copy_support_files_with_compat(model_dir, out_dir)?;
    let total_disk: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();

    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: arch.to_string(),
        tp_size: tp,
        pp_size: 1,
        total_disk_bytes: total_disk,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: true,
        has_dflash2: false,
    })
}
