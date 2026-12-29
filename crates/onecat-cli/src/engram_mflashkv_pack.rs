// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Pure-Rust DeepSeek-V4.1 Engram Raw-NVMe MFlashKV Packer (`deepseek_v41_engram_lba_v1`).
//
// Packs `layers.<L>.engram.embed.{weight,scale}` from either a HuggingFace checkpoint or
// pre-extracted POSIX `engram-XX.rows` sidecars into 4 KiB raw NVMe LBAs (15 x 264 B rows
// + 136 B zero pad per LBA) via `onecat_ops::mflashkv::MFlashKvClient`, verifies CRC32
// spot-checks and `gather_rows` readback, and writes `engram_nvme_manifest.json`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::mflashkv::{
    MFLASHKV_LBA_BYTES, MFlashKvClient, MFlashKvOpenParams, MIN_SAFE_ENGRAM_BASE_LBA,
};
use onecat_weights::{
    ENGRAM_CODE_BYTES, ENGRAM_ROW_BYTES, ENGRAM_SCALE_BYTES, SafetensorsSource, SourceDtype,
    WeightSource, copy_engram_sidecar_safetensors, crc32_ieee, resolve_engram_layers,
};
use serde_json::{Map, Value, json};
use tracing::info;

const ROWS_PER_LBA: usize = MFLASHKV_LBA_BYTES / ENGRAM_ROW_BYTES; // 15
const ALIGN_1GIB_LBAS: u64 = (1024 * 1024 * 1024) / MFLASHKV_LBA_BYTES as u64; // 262,144

pub(crate) enum MFlashPackTarget {
    Device {
        device_path: String,
        gpu: i32,
        target_index: u32,
        qid: u32,
    },
    LbaFile(PathBuf),
}

pub(crate) struct EngramMFlashPackOptions {
    pub(crate) source_dir: PathBuf,
    pub(crate) out_dir: PathBuf,
    pub(crate) layers: Vec<usize>,
    pub(crate) verify: bool,
    pub(crate) target: MFlashPackTarget,
    pub(crate) base_lba: u64,
    pub(crate) chunk_lbas: u32,
}

pub(crate) struct EngramMFlashLayerSummary {
    pub(crate) layer_id: usize,
    pub(crate) num_embeddings: u64,
    pub(crate) base_lba: u64,
    pub(crate) lba_count: u64,
    pub(crate) end_lba_exclusive: u64,
    pub(crate) spot_first: String,
    pub(crate) spot_mid: String,
    pub(crate) spot_last: String,
}

pub(crate) struct EngramMFlashPackStats {
    pub(crate) out_dir: PathBuf,
    pub(crate) manifest_path: PathBuf,
    pub(crate) total_lbas: u64,
    pub(crate) total_gib: f64,
    pub(crate) recommended_cold_kv_base_lba: u64,
    pub(crate) layers: Vec<EngramMFlashLayerSummary>,
}

enum LayerRowSource {
    Safetensors {
        src: SafetensorsSource,
        w_name: String,
        s_name: String,
        num_rows: u64,
    },
    PosixRows {
        path: PathBuf,
        file: File,
        num_rows: u64,
    },
}

impl LayerRowSource {
    fn num_rows(&self) -> u64 {
        match self {
            Self::Safetensors { num_rows, .. } | Self::PosixRows { num_rows, .. } => *num_rows,
        }
    }

    fn read_packed_rows(&mut self, start_row: u64, count: usize, dst: &mut Vec<u8>) -> Result<()> {
        dst.clear();
        dst.resize(count * ENGRAM_ROW_BYTES, 0);
        match self {
            Self::Safetensors {
                src,
                w_name,
                s_name,
                ..
            } => {
                let start = usize::try_from(start_row).context("row offset exceeds usize")?;
                let codes = src.read_row_slice(w_name, start, count)?;
                let scales = src.read_row_slice(s_name, start, count)?;
                for i in 0..count {
                    let row_dst = &mut dst[i * ENGRAM_ROW_BYTES..(i + 1) * ENGRAM_ROW_BYTES];
                    row_dst[..ENGRAM_CODE_BYTES].copy_from_slice(
                        &codes[i * ENGRAM_CODE_BYTES..(i + 1) * ENGRAM_CODE_BYTES],
                    );
                    row_dst[ENGRAM_CODE_BYTES..].copy_from_slice(
                        &scales[i * ENGRAM_SCALE_BYTES..(i + 1) * ENGRAM_SCALE_BYTES],
                    );
                }
            }
            Self::PosixRows { file, .. } => {
                file.read_exact(dst)?;
            }
        }
        Ok(())
    }

    fn read_single_row(&self, row_id: u64) -> Result<Vec<u8>> {
        let mut row = vec![0u8; ENGRAM_ROW_BYTES];
        match self {
            Self::Safetensors {
                src,
                w_name,
                s_name,
                ..
            } => {
                let idx = usize::try_from(row_id).context("row_id exceeds usize")?;
                let code = src.read_row_slice(w_name, idx, 1)?;
                let scale = src.read_row_slice(s_name, idx, 1)?;
                row[..ENGRAM_CODE_BYTES].copy_from_slice(&code);
                row[ENGRAM_CODE_BYTES..].copy_from_slice(&scale);
            }
            Self::PosixRows { path, .. } => {
                use std::os::unix::fs::FileExt;
                let f = File::open(path)?;
                let off = row_id
                    .checked_mul(ENGRAM_ROW_BYTES as u64)
                    .context("row byte offset overflow")?;
                f.read_exact_at(&mut row, off)?;
            }
        }
        Ok(row)
    }
}

pub(crate) fn pack_engram_to_mflashkv(
    opts: &EngramMFlashPackOptions,
) -> Result<EngramMFlashPackStats> {
    ensure!(opts.chunk_lbas > 0, "--mflashkv-chunk-lbas must be > 0");
    fs::create_dir_all(&opts.out_dir)
        .with_context(|| format!("cannot create {}", opts.out_dir.display()))?;

    let sidecar_layers = discover_posix_sidecar_layers(&opts.source_dir, &opts.layers)?;
    let (use_sidecars, layers) = if !sidecar_layers.is_empty() {
        (true, sidecar_layers)
    } else {
        (
            false,
            resolve_engram_layers(&opts.source_dir, &opts.layers)?,
        )
    };

    let (client, target_type, target_path, file_base_lba) = match &opts.target {
        MFlashPackTarget::Device {
            device_path,
            gpu,
            target_index,
            qid,
        } => {
            ensure!(
                opts.base_lba >= MIN_SAFE_ENGRAM_BASE_LBA,
                "--mflashkv-base-lba ({}) must be >= {MIN_SAFE_ENGRAM_BASE_LBA} (64 GiB floor protecting Partition A)",
                opts.base_lba
            );
            let params = MFlashKvOpenParams {
                gpu: *gpu,
                target_index: *target_index,
                qid: *qid,
                device_path: device_path.clone(),
                chunk_blocks: 32,
                block_cache_mib: 0,
                min_write_lba: opts.base_lba,
                explicit_lib_path: None,
            };
            let c = MFlashKvClient::open_bridge_for_engram_pack(&params, opts.base_lba)?;
            (c, "mflashkv_bridge", device_path.clone(), 0u64)
        }
        MFlashPackTarget::LbaFile(path) => {
            let c = MFlashKvClient::create_file_fallback(path, opts.base_lba, opts.base_lba)?;
            (c, "file", path.display().to_string(), opts.base_lba)
        }
    };

    let dev_blocks = client.stats()?.block_count;
    info!(
        target: "pack_engram_mflashkv",
        target = %target_path,
        block_count = dev_blocks,
        base_lba = opts.base_lba,
        layers = ?layers,
        source_mode = if use_sidecars { "posix_rows" } else { "safetensors" },
        "opened MFlashKV target for DeepSeek-V4.1 Engram packing"
    );

    let vram_heads_path =
        prepare_sidecar_safetensors(&opts.source_dir, &opts.out_dir, &layers, use_sidecars)?;

    let mut next_lba = opts.base_lba;
    let mut summaries = Vec::with_capacity(layers.len());
    let mut layers_json = Map::new();

    for &layer_id in &layers {
        let mut row_src = open_layer_source(&opts.source_dir, layer_id, use_sidecars)?;
        let num_rows = row_src.num_rows();
        let total_lbas = num_rows.div_ceil(ROWS_PER_LBA as u64);
        let end_lba = next_lba
            .checked_add(total_lbas)
            .context("Engram end LBA overflow")?;
        ensure!(
            end_lba <= dev_blocks,
            "target {target_path} too small for layer {layer_id}: needs LBA {end_lba} > capacity {dev_blocks}"
        );

        let summary = pack_one_layer(
            &client,
            &mut row_src,
            layer_id,
            next_lba,
            total_lbas,
            opts.chunk_lbas,
            opts.verify,
        )?;

        layers_json.insert(
            layer_id.to_string(),
            json!({
                "layer_id": summary.layer_id,
                "source_shard": if use_sidecars {
                    format!("engram-{layer_id:02}.rows")
                } else {
                    format!("layers.{layer_id}.engram.embed")
                },
                "num_embeddings": summary.num_embeddings,
                "head_dim": ENGRAM_CODE_BYTES,
                "scales_per_row": ENGRAM_SCALE_BYTES,
                "row_bytes": ENGRAM_ROW_BYTES,
                "rows_per_lba": ROWS_PER_LBA,
                "lba_bytes": MFLASHKV_LBA_BYTES,
                "base_lba": summary.base_lba,
                "lba_count": summary.lba_count,
                "end_lba_exclusive": summary.end_lba_exclusive,
                "spot_checks": {
                    "first": summary.spot_first,
                    "mid": summary.spot_mid,
                    "last": summary.spot_last,
                }
            }),
        );
        next_lba = summary.end_lba_exclusive;
        summaries.push(summary);
    }

    let total_lbas = next_lba.saturating_sub(opts.base_lba);
    let total_gib = (total_lbas as f64 * MFLASHKV_LBA_BYTES as f64) / (1024.0 * 1024.0 * 1024.0);
    let recommended_kv_base = next_lba.div_ceil(ALIGN_1GIB_LBAS) * ALIGN_1GIB_LBAS;

    let manifest = json!({
        "format": "deepseek_v41_engram_lba_v1",
        "lba_bytes": MFLASHKV_LBA_BYTES,
        "row_bytes": ENGRAM_ROW_BYTES,
        "rows_per_lba": ROWS_PER_LBA,
        "target_type": target_type,
        "target_path": target_path,
        "file_base_lba": file_base_lba,
        "engram_start_lba": opts.base_lba,
        "engram_end_lba_exclusive": next_lba,
        "total_lbas": total_lbas,
        "total_gib": (total_gib * 10_000.0).round() / 10_000.0,
        "recommended_mflashkv_cold_kv_base_lba": recommended_kv_base,
        "vram_heads_file": vram_heads_path.display().to_string(),
        "layers": Value::Object(layers_json),
    });

    let manifest_path = opts.out_dir.join("engram_nvme_manifest.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest)?)
        .with_context(|| format!("failed to write {}", manifest_path.display()))?;

    Ok(EngramMFlashPackStats {
        out_dir: opts.out_dir.clone(),
        manifest_path,
        total_lbas,
        total_gib,
        recommended_cold_kv_base_lba: recommended_kv_base,
        layers: summaries,
    })
}

fn pack_one_layer(
    client: &MFlashKvClient,
    src: &mut LayerRowSource,
    layer_id: usize,
    base_lba: u64,
    total_lbas: u64,
    chunk_lbas: u32,
    verify: bool,
) -> Result<EngramMFlashLayerSummary> {
    let num_rows = src.num_rows();
    let mid_lba_rel = total_lbas / 2;
    let rows_per_chunk = (chunk_lbas as usize) * ROWS_PER_LBA;

    let mut raw_rows = Vec::with_capacity(rows_per_chunk * ENGRAM_ROW_BYTES);
    let mut lba_buf = vec![0u8; (chunk_lbas as usize) * MFLASHKV_LBA_BYTES];
    let mut spot_first = String::new();
    let mut spot_mid = String::new();
    let mut spot_last = String::new();

    let t0 = Instant::now();
    let mut row_cursor = 0u64;
    let mut lba_written = 0u64;

    while row_cursor < num_rows {
        let n_rows = (num_rows - row_cursor).min(rows_per_chunk as u64) as usize;
        src.read_packed_rows(row_cursor, n_rows, &mut raw_rows)?;

        let n_lbas = n_rows.div_ceil(ROWS_PER_LBA);
        let write_bytes = n_lbas * MFLASHKV_LBA_BYTES;
        lba_buf[..write_bytes].fill(0);
        for i in 0..n_rows {
            let lba_idx = i / ROWS_PER_LBA;
            let row_in_lba = i % ROWS_PER_LBA;
            let dst_off = lba_idx * MFLASHKV_LBA_BYTES + row_in_lba * ENGRAM_ROW_BYTES;
            let src_off = i * ENGRAM_ROW_BYTES;
            lba_buf[dst_off..dst_off + ENGRAM_ROW_BYTES]
                .copy_from_slice(&raw_rows[src_off..src_off + ENGRAM_ROW_BYTES]);
        }

        if lba_written == 0 && n_lbas > 0 {
            spot_first = format!("{:08x}", crc32_ieee(&lba_buf[..MFLASHKV_LBA_BYTES]));
        }
        if lba_written <= mid_lba_rel && mid_lba_rel < lba_written + n_lbas as u64 {
            let rel = (mid_lba_rel - lba_written) as usize;
            let off = rel * MFLASHKV_LBA_BYTES;
            spot_mid = format!(
                "{:08x}",
                crc32_ieee(&lba_buf[off..off + MFLASHKV_LBA_BYTES])
            );
        }
        if row_cursor + n_rows as u64 == num_rows && n_lbas > 0 {
            let off = (n_lbas - 1) * MFLASHKV_LBA_BYTES;
            spot_last = format!(
                "{:08x}",
                crc32_ieee(&lba_buf[off..off + MFLASHKV_LBA_BYTES])
            );
        }

        let is_final = row_cursor + n_rows as u64 == num_rows;
        client.write_host(
            base_lba + lba_written,
            u32::try_from(n_lbas).context("chunk LBA count exceeds u32")?,
            &lba_buf[..write_bytes],
            is_final,
        )?;

        lba_written += n_lbas as u64;
        row_cursor += n_rows as u64;
        if is_final || lba_written.is_multiple_of((chunk_lbas as u64) * 16) {
            let dt = t0.elapsed().as_secs_f64().max(1e-3);
            let gib = (lba_written as f64 * MFLASHKV_LBA_BYTES as f64) / (1024.0 * 1024.0 * 1024.0);
            info!(
                target: "pack_engram_mflashkv",
                layer = layer_id,
                rows_done = row_cursor,
                rows_total = num_rows,
                lbas_done = lba_written,
                lbas_total = total_lbas,
                gib = format_args!("{gib:.2}"),
                gib_s = format_args!("{:.2}", gib / dt),
                "packing Engram layer to MFlashKV"
            );
        }
    }

    ensure!(lba_written == total_lbas, "LBA count mismatch after pack");

    if verify && total_lbas > 0 {
        verify_layer_readback(
            client,
            src,
            layer_id,
            base_lba,
            total_lbas,
            mid_lba_rel,
            (&spot_first, &spot_mid, &spot_last),
        )?;
    }

    Ok(EngramMFlashLayerSummary {
        layer_id,
        num_embeddings: num_rows,
        base_lba,
        lba_count: total_lbas,
        end_lba_exclusive: base_lba + total_lbas,
        spot_first,
        spot_mid,
        spot_last,
    })
}

fn verify_layer_readback(
    client: &MFlashKvClient,
    src: &LayerRowSource,
    layer_id: usize,
    base_lba: u64,
    total_lbas: u64,
    mid_lba_rel: u64,
    spots: (&str, &str, &str),
) -> Result<()> {
    let mut page = vec![0u8; MFLASHKV_LBA_BYTES];
    for (tag, lba, expected) in [
        ("first", base_lba, spots.0),
        ("mid", base_lba + mid_lba_rel, spots.1),
        ("last", base_lba + total_lbas - 1, spots.2),
    ] {
        client.read_host(lba, 1, &mut page)?;
        let actual = format!("{:08x}", crc32_ieee(&page));
        ensure!(
            actual == expected,
            "layer {layer_id} {tag} LBA {lba} CRC32 mismatch: expected {expected}, got {actual}"
        );
    }

    let num_rows = src.num_rows();
    let mut sample_ids: Vec<u64> = [
        0,
        1,
        14,
        15,
        num_rows / 4,
        num_rows / 2,
        num_rows.saturating_sub(2),
        num_rows.saturating_sub(1),
    ]
    .into_iter()
    .filter(|&r| r < num_rows)
    .collect();
    sample_ids.sort_unstable();
    sample_ids.dedup();

    let ids_i64: Vec<i64> = sample_ids
        .iter()
        .map(|&r| i64::try_from(r).context("sample row_id exceeds i64"))
        .collect::<Result<_>>()?;
    let mut gathered = vec![0u8; sample_ids.len() * ENGRAM_ROW_BYTES];
    client.gather_rows(
        &ids_i64,
        ENGRAM_ROW_BYTES as u32,
        ROWS_PER_LBA as u32,
        base_lba,
        &mut gathered,
    )?;

    for (i, &rid) in sample_ids.iter().enumerate() {
        let expected = src.read_single_row(rid)?;
        let actual = &gathered[i * ENGRAM_ROW_BYTES..(i + 1) * ENGRAM_ROW_BYTES];
        ensure!(
            actual == expected.as_slice(),
            "layer {layer_id} gather_rows byte mismatch on row {rid}"
        );
    }
    Ok(())
}

fn discover_posix_sidecar_layers(
    source_dir: &Path,
    override_layers: &[usize],
) -> Result<Vec<usize>> {
    if !override_layers.is_empty() {
        let all_exist = override_layers
            .iter()
            .all(|l| source_dir.join(format!("engram-{l:02}.rows")).is_file());
        return Ok(if all_exist {
            override_layers.to_vec()
        } else {
            Vec::new()
        });
    }
    let mut found = BTreeMap::new();
    if let Ok(rd) = fs::read_dir(source_dir) {
        for entry in rd.flatten() {
            let name = entry.file_name();
            let Some(s) = name.to_str() else { continue };
            if let Some(rest) = s
                .strip_prefix("engram-")
                .and_then(|x| x.strip_suffix(".rows"))
                && rest.len() == 2
                && let Ok(id) = rest.parse::<usize>()
            {
                found.insert(id, ());
            }
        }
    }
    Ok(found.into_keys().collect())
}

fn open_layer_source(
    source_dir: &Path,
    layer_id: usize,
    use_sidecars: bool,
) -> Result<LayerRowSource> {
    if use_sidecars {
        let path = source_dir.join(format!("engram-{layer_id:02}.rows"));
        let file =
            File::open(&path).with_context(|| format!("failed to open {}", path.display()))?;
        let bytes = file.metadata()?.len();
        ensure!(
            bytes > 0 && bytes.is_multiple_of(ENGRAM_ROW_BYTES as u64),
            "{} size {} is not a positive multiple of {ENGRAM_ROW_BYTES} bytes",
            path.display(),
            bytes
        );
        return Ok(LayerRowSource::PosixRows {
            path,
            file,
            num_rows: bytes / ENGRAM_ROW_BYTES as u64,
        });
    }

    let src = SafetensorsSource::open(source_dir)?;
    let w_name = format!("layers.{layer_id}.engram.embed.weight");
    let s_name = format!("layers.{layer_id}.engram.embed.scale");
    let w_meta = src
        .meta(&w_name)
        .with_context(|| format!("missing tensor '{w_name}' in {}", source_dir.display()))?;
    let s_meta = src
        .meta(&s_name)
        .with_context(|| format!("missing tensor '{s_name}' in {}", source_dir.display()))?;
    let num_rows = match (w_meta.shape.as_slice(), s_meta.shape.as_slice()) {
        ([n, wc], [ns, sc]) if *wc == ENGRAM_CODE_BYTES && *sc == ENGRAM_SCALE_BYTES && n == ns => {
            *n as u64
        }
        _ => bail!(
            "engram layer {layer_id} shape mismatch: weight={:?}, scale={:?}",
            w_meta.shape,
            s_meta.shape
        ),
    };
    ensure!(
        matches!(w_meta.dtype, SourceDtype::Fp8E4m3 | SourceDtype::U8)
            && matches!(s_meta.dtype, SourceDtype::Fp8E8m0 | SourceDtype::U8),
        "engram layer {layer_id} unsupported dtypes: weight={}, scale={}",
        w_meta.dtype.as_str(),
        s_meta.dtype.as_str()
    );
    Ok(LayerRowSource::Safetensors {
        src,
        w_name,
        s_name,
        num_rows,
    })
}

fn prepare_sidecar_safetensors(
    source_dir: &Path,
    out_dir: &Path,
    layers: &[usize],
    use_sidecars: bool,
) -> Result<PathBuf> {
    if !use_sidecars {
        let src = SafetensorsSource::open(source_dir)?;
        copy_engram_sidecar_safetensors(&src, layers, out_dir)?;
        return Ok(out_dir.join("engram_small.safetensors"));
    }

    let same_dir = fs::canonicalize(source_dir).ok() == fs::canonicalize(out_dir).ok();
    for name in [
        "engram_hash.safetensors",
        "engram_small.safetensors",
        "engram_vram_heads.safetensors",
    ] {
        let src_p = source_dir.join(name);
        let dst_p = out_dir.join(name);
        if src_p.is_file() && !same_dir {
            fs::copy(&src_p, &dst_p).with_context(|| {
                format!("failed to copy {} -> {}", src_p.display(), dst_p.display())
            })?;
        }
    }
    let small = out_dir.join("engram_small.safetensors");
    if small.is_file() {
        return Ok(small);
    }
    Ok(out_dir.join("engram_vram_heads.safetensors"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut hdr = String::from("{");
        let mut off = 0usize;
        for (i, (name, dtype, shape, data)) in tensors.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let shape_str = serde_json::to_string(shape).unwrap();
            hdr.push_str(&format!(
                r#""{name}":{{"dtype":"{dtype}","shape":{shape_str},"data_offsets":[{},{ }]}}"#,
                off,
                off + data.len()
            ));
            off += data.len();
        }
        hdr.push('}');
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        for (_, _, _, data) in tensors {
            f.write_all(data).unwrap();
        }
    }

    #[test]
    fn pack_hf_and_posix_sidecars_to_mflashkv_lba_file() {
        let root = std::env::temp_dir().join(format!(
            "onecat_engram_mflashkv_pack_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let hf_dir = root.join("hf");
        let out_hf = root.join("out_hf");
        let sidecar_dir = root.join("sidecars");
        let out_sc = root.join("out_sc");
        fs::create_dir_all(&hf_dir).unwrap();
        fs::create_dir_all(&sidecar_dir).unwrap();

        fs::write(
            hf_dir.join("config.json"),
            r#"{"engram_layer_ids":[1,14],"engram_num_embeddings":[32,20]}"#,
        )
        .unwrap();

        let make_rows = |n: usize, seed: u8| -> (Vec<u8>, Vec<u8>) {
            let mut w = vec![0u8; n * ENGRAM_CODE_BYTES];
            let mut s = vec![0u8; n * ENGRAM_SCALE_BYTES];
            for r in 0..n {
                for j in 0..ENGRAM_CODE_BYTES {
                    w[r * ENGRAM_CODE_BYTES + j] = seed
                        .wrapping_add((r as u8).wrapping_mul(7))
                        .wrapping_add(j as u8);
                }
                for j in 0..ENGRAM_SCALE_BYTES {
                    s[r * ENGRAM_SCALE_BYTES + j] = 120u8.wrapping_add((r + j) as u8 % 10);
                }
            }
            (w, s)
        };
        let (w1, s1) = make_rows(32, 0x10);
        let (w14, s14) = make_rows(20, 0x70);

        let dummy_i32 = [1u8; 16];
        let dummy_i64 = [2u8; 32];
        let dummy_bf16 = [0x33u8; 24];
        let dummy_wkv = [0x44u8; 32];
        let dummy_wkvs = [125u8; 8];
        write_test_safetensors(
            &hf_dir.join("model.safetensors"),
            &[
                ("model.engram_token_map", "I32", &[4], &dummy_i32),
                ("model.engram_primes", "I64", &[2, 2], &dummy_i64),
                ("model.engram_offsets", "I64", &[2, 2], &dummy_i64),
                ("model.engram_multipliers", "I64", &[2, 2], &dummy_i64),
                ("layers.1.engram.q_weight", "BF16", &[4, 3], &dummy_bf16),
                ("layers.1.engram.k_weight", "BF16", &[4, 3], &dummy_bf16),
                (
                    "layers.1.engram.wkv.weight",
                    "F8_E4M3",
                    &[1, 32],
                    &dummy_wkv,
                ),
                ("layers.1.engram.wkv.scale", "F8_E8M0", &[1, 8], &dummy_wkvs),
                ("layers.1.engram.embed.weight", "F8_E4M3", &[32, 256], &w1),
                ("layers.1.engram.embed.scale", "F8_E8M0", &[32, 8], &s1),
                ("layers.14.engram.q_weight", "BF16", &[4, 3], &dummy_bf16),
                ("layers.14.engram.k_weight", "BF16", &[4, 3], &dummy_bf16),
                (
                    "layers.14.engram.wkv.weight",
                    "F8_E4M3",
                    &[1, 32],
                    &dummy_wkv,
                ),
                (
                    "layers.14.engram.wkv.scale",
                    "F8_E8M0",
                    &[1, 8],
                    &dummy_wkvs,
                ),
                ("layers.14.engram.embed.weight", "F8_E4M3", &[20, 256], &w14),
                ("layers.14.engram.embed.scale", "F8_E8M0", &[20, 8], &s14),
            ],
        );

        let img_hf = root.join("engram_hf.lba");
        let stats_hf = pack_engram_to_mflashkv(&EngramMFlashPackOptions {
            source_dir: hf_dir.clone(),
            out_dir: out_hf.clone(),
            layers: vec![],
            verify: true,
            target: MFlashPackTarget::LbaFile(img_hf.clone()),
            base_lba: MIN_SAFE_ENGRAM_BASE_LBA,
            chunk_lbas: 2,
        })
        .unwrap();

        assert_eq!(stats_hf.layers.len(), 2);
        assert_eq!(stats_hf.layers[0].lba_count, 3); // ceil(32/15) = 3
        assert_eq!(stats_hf.layers[1].lba_count, 2); // ceil(20/15) = 2
        assert_eq!(stats_hf.total_lbas, 5);
        assert!(out_hf.join("engram_hash.safetensors").is_file());
        assert!(out_hf.join("engram_small.safetensors").is_file());
        assert!(out_hf.join("engram_nvme_manifest.json").is_file());

        // Also test repacking from POSIX `engram-XX.rows` sidecars -> exact same CRC32 spot-checks!
        onecat_weights::pack_engram_sidecars(&onecat_weights::EngramPackOptions {
            model_dir: hf_dir,
            out_dir: sidecar_dir.clone(),
            layers: vec![],
            verify: true,
        })
        .unwrap();
        let img_sc = root.join("engram_sc.lba");
        let stats_sc = pack_engram_to_mflashkv(&EngramMFlashPackOptions {
            source_dir: sidecar_dir,
            out_dir: out_sc.clone(),
            layers: vec![],
            verify: true,
            target: MFlashPackTarget::LbaFile(img_sc.clone()),
            base_lba: MIN_SAFE_ENGRAM_BASE_LBA,
            chunk_lbas: 4,
        })
        .unwrap();

        for (a, b) in stats_hf.layers.iter().zip(stats_sc.layers.iter()) {
            assert_eq!(a.layer_id, b.layer_id);
            assert_eq!(a.base_lba, b.base_lba);
            assert_eq!(a.lba_count, b.lba_count);
            assert_eq!(a.spot_first, b.spot_first);
            assert_eq!(a.spot_mid, b.spot_mid);
            assert_eq!(a.spot_last, b.spot_last);
        }
        assert_eq!(fs::read(&img_hf).unwrap(), fs::read(&img_sc).unwrap());

        let _ = fs::remove_dir_all(&root);
    }
}
