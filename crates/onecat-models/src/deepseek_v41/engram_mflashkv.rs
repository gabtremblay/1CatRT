// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Pluggable MFlashKV Raw NVMe Backend for DeepSeek-V4.1 Engram Tables.
//
// Zero-`unsafe` reader targeting raw 4 KiB NVMe LBAs packed 15 x 264 B rows per LBA
// (`deepseek_v41_engram_lba_v1`, Partition B read-only, `row_bias == 0`), powered by
// the dynamically loaded `libmflashkv_bridge.so` plugin (or local LBA file fallback).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Context, Result, anyhow, ensure};
use onecat_ops::mflashkv::{
    MFLASHKV_LBA_BYTES, MFlashKvClient, MFlashKvOpenParams, MIN_SAFE_COLD_KV_BASE_LBA,
};
use onecat_plan::model_config::ModelSources;
use serde_json::Value;
use tracing::info;

use super::engram_io::EngramPreadPool;
use super::types::DSV41_ENGRAM_ROW_BYTES;

pub(super) const ENGRAM_MFLASHKV_ROWS_PER_LBA: u32 = 15;

#[derive(Debug, Clone)]
pub(super) struct EngramNvmeLayerManifest {
    pub(super) layer_id: usize,
    pub(super) num_embeddings: u64,
    pub(super) row_bytes: usize,
    pub(super) rows_per_lba: u32,
    pub(super) lba_bytes: usize,
    pub(super) base_lba: u64,
    #[allow(dead_code)]
    pub(super) lba_count: u64,
}

#[derive(Debug, Clone)]
pub(super) struct EngramNvmeManifest {
    #[allow(dead_code)]
    pub(super) format: String,
    pub(super) lba_bytes: usize,
    pub(super) row_bytes: usize,
    pub(super) rows_per_lba: u32,
    pub(super) target_path: Option<String>,
    pub(super) file_base_lba: u64,
    pub(super) vram_heads_file: Option<String>,
    pub(super) layers: HashMap<String, EngramNvmeLayerManifest>,
}

fn json_u64(obj: &serde_json::Map<String, Value>, key: &str, default: Option<u64>) -> Result<u64> {
    match obj.get(key) {
        Some(v) => v
            .as_u64()
            .ok_or_else(|| anyhow!("manifest field '{key}' must be an unsigned integer")),
        None => default.ok_or_else(|| anyhow!("manifest missing required field '{key}'")),
    }
}

impl EngramNvmeManifest {
    pub(super) fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path)
            .with_context(|| format!("failed to read Engram NVMe manifest {}", path.display()))?;
        let root_val: Value = serde_json::from_slice(&raw)
            .with_context(|| format!("invalid JSON in Engram NVMe manifest {}", path.display()))?;
        let root = root_val
            .as_object()
            .ok_or_else(|| anyhow!("Engram NVMe manifest root must be a JSON object"))?;

        let format = root
            .get("format")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        let lba_bytes = json_u64(root, "lba_bytes", Some(MFLASHKV_LBA_BYTES as u64))? as usize;
        let row_bytes = json_u64(root, "row_bytes", Some(DSV41_ENGRAM_ROW_BYTES as u64))? as usize;
        let rows_per_lba = json_u64(
            root,
            "rows_per_lba",
            Some(ENGRAM_MFLASHKV_ROWS_PER_LBA as u64),
        )? as u32;
        let target_path = root
            .get("target_path")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let file_base_lba = json_u64(root, "file_base_lba", Some(0))?;
        let vram_heads_file = root
            .get("vram_heads_file")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);

        let layers_obj = root
            .get("layers")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow!("Engram NVMe manifest missing 'layers' object"))?;
        let mut layers = HashMap::with_capacity(layers_obj.len());
        for (k, v) in layers_obj {
            let entry = v
                .as_object()
                .ok_or_else(|| anyhow!("Engram NVMe manifest layer '{k}' must be a JSON object"))?;
            let parsed_layer = EngramNvmeLayerManifest {
                layer_id: json_u64(entry, "layer_id", None)? as usize,
                num_embeddings: json_u64(entry, "num_embeddings", None)?,
                row_bytes: json_u64(entry, "row_bytes", Some(row_bytes as u64))? as usize,
                rows_per_lba: json_u64(entry, "rows_per_lba", Some(rows_per_lba as u64))? as u32,
                lba_bytes: json_u64(entry, "lba_bytes", Some(lba_bytes as u64))? as usize,
                base_lba: json_u64(entry, "base_lba", None)?,
                lba_count: json_u64(entry, "lba_count", Some(0))?,
            };
            layers.insert(k.clone(), parsed_layer);
        }

        let parsed = Self {
            format,
            lba_bytes,
            row_bytes,
            rows_per_lba,
            target_path,
            file_base_lba,
            vram_heads_file,
            layers,
        };
        ensure!(
            parsed.lba_bytes == MFLASHKV_LBA_BYTES,
            "unsupported Engram NVMe lba_bytes={} (expected {MFLASHKV_LBA_BYTES})",
            parsed.lba_bytes
        );
        ensure!(
            parsed.row_bytes == DSV41_ENGRAM_ROW_BYTES,
            "unsupported Engram NVMe row_bytes={} (expected {DSV41_ENGRAM_ROW_BYTES})",
            parsed.row_bytes
        );
        ensure!(
            parsed.rows_per_lba > 0
                && (parsed.rows_per_lba as usize) * parsed.row_bytes <= parsed.lba_bytes,
            "invalid Engram NVMe rows_per_lba={}",
            parsed.rows_per_lba
        );
        Ok(parsed)
    }

    pub(super) fn layer_entry(&self, layer: usize) -> Result<&EngramNvmeLayerManifest> {
        let key = layer.to_string();
        let entry = self
            .layers
            .get(&key)
            .ok_or_else(|| anyhow!("Engram NVMe manifest has no entry for layer {layer}"))?;
        ensure!(
            entry.layer_id == layer
                && entry.row_bytes == DSV41_ENGRAM_ROW_BYTES
                && entry.lba_bytes == MFLASHKV_LBA_BYTES
                && entry.rows_per_lba > 0,
            "Engram NVMe manifest layer {layer} geometry mismatch"
        );
        Ok(entry)
    }
}

/// Unified Tier-3 row store: either upstream `engram-XX.rows` POSIX file or MFlashKV raw NVMe.
#[derive(Clone)]
pub(super) enum EngramRowBacking {
    File(Arc<File>),
    MFlashKv(Arc<MFlashKvEngramLayer>),
}

impl EngramRowBacking {
    pub(super) fn read_rows(
        &self,
        pread_pool: &EngramPreadPool,
        row_ids: &[u64],
        raw: &mut [u8],
    ) -> Result<()> {
        match self {
            Self::File(file) => pread_pool.read_rows(file, row_ids, raw),
            Self::MFlashKv(mf) => mf.read_rows(row_ids, raw),
        }
    }
}

/// Per-layer read-only handle over a shared [`MFlashKvClient`] queue (Partition B).
pub(super) struct MFlashKvEngramLayer {
    client: Arc<MFlashKvClient>,
    layer: usize,
    base_lba: u64,
    rows_per_lba: u32,
    num_embeddings: u64,
}

impl MFlashKvEngramLayer {
    pub(super) fn new(
        client: Arc<MFlashKvClient>,
        layer: usize,
        base_lba: u64,
        rows_per_lba: u32,
        num_embeddings: u64,
    ) -> Self {
        Self {
            client,
            layer,
            base_lba,
            rows_per_lba,
            num_embeddings,
        }
    }

    pub(super) fn read_rows(&self, row_ids: &[u64], raw: &mut [u8]) -> Result<()> {
        if row_ids.is_empty() {
            return Ok(());
        }
        let mut ids_i64 = Vec::with_capacity(row_ids.len());
        for &rid in row_ids {
            ensure!(
                rid < self.num_embeddings,
                "Engram layer {} row_id {rid} out of bounds (num_embeddings={})",
                self.layer,
                self.num_embeddings
            );
            ids_i64.push(i64::try_from(rid).context("Engram row_id exceeds i64::MAX")?);
        }
        self.client.gather_rows(
            &ids_i64,
            DSV41_ENGRAM_ROW_BYTES as u32,
            self.rows_per_lba,
            self.base_lba,
            raw,
        )
    }
}

/// Process-shared MFlashKV client keyed by `(device_or_file, qid)` so Layers 1 & 14 reuse one queue.
fn open_shared_mflashkv_engram_client(
    manifest: &EngramNvmeManifest,
) -> Result<Arc<MFlashKvClient>> {
    static CLIENTS: Mutex<Vec<(String, Weak<MFlashKvClient>)>> = Mutex::new(Vec::new());

    let lba_file_env = std::env::var_os("ONECAT_ENGRAM_MFLASHKV_LBA_FILE")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let device_path = std::env::var("ONECAT_ENGRAM_MFLASHKV_DEVICE")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .or_else(|| manifest.target_path.clone())
        .unwrap_or_else(|| "/dev/mflashkv_target".to_string());
    let qid = std::env::var("ONECAT_ENGRAM_MFLASHKV_QID")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(1);
    let gpu = std::env::var("ONECAT_ENGRAM_MFLASHKV_GPU")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(0);
    let chunk_blocks = std::env::var("ONECAT_ENGRAM_MFLASHKV_CHUNK_BLOCKS")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(32);
    let block_cache_mib = std::env::var("ONECAT_ENGRAM_MFLASHKV_CACHE_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(4096);

    let key = match &lba_file_env {
        Some(p) => format!("file:{}", p.display()),
        None => format!("bridge:{device_path}:gpu={gpu}:qid={qid}"),
    };

    let mut reg = CLIENTS
        .lock()
        .map_err(|_| anyhow!("MFlashKV Engram client registry poisoned"))?;
    reg.retain(|(_, w)| w.strong_count() > 0);
    if let Some(existing) = reg
        .iter()
        .find(|(k, _)| k == &key)
        .and_then(|(_, w)| w.upgrade())
    {
        return Ok(existing);
    }

    let client = if let Some(file_path) = lba_file_env {
        Arc::new(MFlashKvClient::open_file_fallback(
            &file_path,
            manifest.file_base_lba,
            false,
            MIN_SAFE_COLD_KV_BASE_LBA,
        )?)
    } else {
        let params = MFlashKvOpenParams {
            gpu,
            target_index: 0,
            qid,
            device_path: device_path.clone(),
            chunk_blocks,
            block_cache_mib,
            min_write_lba: MIN_SAFE_COLD_KV_BASE_LBA,
            explicit_lib_path: None,
        };
        Arc::new(MFlashKvClient::open_bridge(&params)?)
    };

    reg.push((key, Arc::downgrade(&client)));
    Ok(client)
}

/// Resolves an explicit or auto-discovered `engram_nvme_manifest.json` path when present.
pub(super) fn find_mflashkv_manifest(sources: &ModelSources) -> Option<PathBuf> {
    if let Some(explicit) =
        std::env::var_os("ONECAT_ENGRAM_MFLASHKV_MANIFEST").filter(|v| !v.is_empty())
    {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            return Some(p);
        }
    }
    let mut dirs = Vec::new();
    if let Some(env_dir) = std::env::var_os("ONECAT_ENGRAM_DIR").filter(|v| !v.is_empty()) {
        let d = PathBuf::from(env_dir);
        dirs.push(d.clone());
        dirs.push(d.join("engram"));
    }
    for root in [&sources.pack_dir, &sources.model_dir] {
        if !root.as_os_str().is_empty() {
            dirs.push(root.clone());
            dirs.push(root.join("engram"));
        }
    }
    dirs.into_iter()
        .map(|d| d.join("engram_nvme_manifest.json"))
        .find(|p| p.is_file())
}

/// Resolves `(hash_path, small_path, backing, row_bias)` for an MFlashKV-backed Engram layer.
pub(super) fn open_mflashkv_engram_layer(
    sources: &ModelSources,
    manifest_path: &Path,
    layer: usize,
    expected_rows: Option<u64>,
) -> Result<(PathBuf, PathBuf, EngramRowBacking, i32)> {
    let manifest = EngramNvmeManifest::load(manifest_path)?;
    let entry = manifest.layer_entry(layer)?;
    if let Some(rows) = expected_rows {
        ensure!(
            entry.num_embeddings == rows,
            "Engram NVMe layer {layer} has {} rows in {}, expected {rows}",
            entry.num_embeddings,
            manifest_path.display()
        );
    }

    let manifest_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let mut search_dirs = vec![manifest_dir.to_path_buf()];
    if let Some(env_dir) = std::env::var_os("ONECAT_ENGRAM_DIR").filter(|v| !v.is_empty()) {
        let d = PathBuf::from(env_dir);
        search_dirs.push(d.clone());
        search_dirs.push(d.join("engram"));
    }
    for root in [&sources.pack_dir, &sources.model_dir] {
        if !root.as_os_str().is_empty() {
            search_dirs.push(root.clone());
            search_dirs.push(root.join("engram"));
        }
    }

    let hash_path = std::env::var_os("ONECAT_ENGRAM_HASH_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            search_dirs
                .iter()
                .map(|d| d.join("engram_hash.safetensors"))
                .find(|p| p.is_file())
        })
        .ok_or_else(|| {
            anyhow!(
                "MFlashKV Engram layer {layer} requires engram_hash.safetensors (set ONECAT_ENGRAM_HASH_PATH or place alongside {})",
                manifest_path.display()
            )
        })?;

    let small_path = search_dirs
        .iter()
        .flat_map(|d| [d.join("engram_vram_heads.safetensors"), d.join("engram_small.safetensors")])
        .find(|p| p.is_file())
        .or_else(|| {
            manifest
                .vram_heads_file
                .as_deref()
                .map(PathBuf::from)
                .filter(|p| p.is_file())
        })
        .ok_or_else(|| {
            anyhow!(
                "MFlashKV Engram layer {layer} requires engram_vram_heads.safetensors or engram_small.safetensors alongside {}",
                manifest_path.display()
            )
        })?;

    let client = open_shared_mflashkv_engram_client(&manifest)?;
    let layer_reader = Arc::new(MFlashKvEngramLayer::new(
        client,
        layer,
        entry.base_lba,
        entry.rows_per_lba,
        entry.num_embeddings,
    ));
    info!(
        layer,
        base_lba = entry.base_lba,
        rows = entry.num_embeddings,
        rows_per_lba = entry.rows_per_lba,
        manifest = %manifest_path.display(),
        "mounted DeepSeek-V4.1 MFlashKV raw NVMe Engram backend (row_bias=0, 0 GiB mandatory RAM)"
    );
    Ok((
        hash_path,
        small_path,
        EngramRowBacking::MFlashKv(layer_reader),
        0,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn manifest_parse_and_file_fallback_read_rows() {
        let dir = std::env::temp_dir().join(format!(
            "onecat_engram_mflashkv_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let manifest_path = dir.join("engram_nvme_manifest.json");
        let lba_path = dir.join("engram_lba.bin");

        let manifest_json = r#"{
            "format": "deepseek_v41_engram_lba_v1",
            "lba_bytes": 4096,
            "row_bytes": 264,
            "rows_per_lba": 15,
            "file_base_lba": 16777216,
            "layers": {
                "1": {
                    "layer_id": 1,
                    "num_embeddings": 30,
                    "row_bytes": 264,
                    "rows_per_lba": 15,
                    "lba_bytes": 4096,
                    "base_lba": 16777216,
                    "lba_count": 2
                }
            }
        }"#;
        std::fs::write(&manifest_path, manifest_json).unwrap();
        let manifest = EngramNvmeManifest::load(&manifest_path).unwrap();
        let entry = manifest.layer_entry(1).unwrap();
        assert_eq!(entry.base_lba, 16_777_216);
        assert_eq!(entry.num_embeddings, 30);

        let mut img = vec![0u8; 2 * MFLASHKV_LBA_BYTES];
        for r in 0..30usize {
            let lba = r / 15;
            let off = lba * MFLASHKV_LBA_BYTES + (r % 15) * DSV41_ENGRAM_ROW_BYTES;
            for b in 0..DSV41_ENGRAM_ROW_BYTES {
                img[off + b] = ((r * 7 + b) & 0xFF) as u8;
            }
        }
        let mut f = File::create(&lba_path).unwrap();
        f.write_all(&img).unwrap();
        drop(f);

        let client = Arc::new(
            MFlashKvClient::open_file_fallback(
                &lba_path,
                16_777_216,
                false,
                MIN_SAFE_COLD_KV_BASE_LBA,
            )
            .unwrap(),
        );
        let reader = MFlashKvEngramLayer::new(client, 1, 16_777_216, 15, 30);
        let mut out = vec![0u8; 3 * DSV41_ENGRAM_ROW_BYTES];
        reader.read_rows(&[0, 15, 29], &mut out).unwrap();
        for (i, rid) in [0usize, 15, 29].into_iter().enumerate() {
            for b in 0..DSV41_ENGRAM_ROW_BYTES {
                assert_eq!(
                    out[i * DSV41_ENGRAM_ROW_BYTES + b],
                    ((rid * 7 + b) & 0xFF) as u8
                );
            }
        }
        // Out-of-bounds row must fail cleanly.
        assert!(
            reader
                .read_rows(&[30], &mut out[..DSV41_ENGRAM_ROW_BYTES])
                .is_err()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
