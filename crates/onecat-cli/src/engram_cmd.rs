// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — `onecat engram`: generate the DeepSeek-V4.1 Engram sidecar set (#1887)
// or pack directly onto raw MFlashKV NVMe (`/dev/mflashkv_target`).

use std::path::PathBuf;

use anyhow::Result;
use onecat_weights::{EngramPackOptions, pack_engram_sidecars};

use crate::engram_mflashkv_pack::{
    EngramMFlashPackOptions, MFlashPackTarget, pack_engram_to_mflashkv,
};

pub(crate) struct EngramCliArgs {
    pub(crate) model: PathBuf,
    pub(crate) out: PathBuf,
    pub(crate) layers: Vec<usize>,
    pub(crate) verify: bool,
    pub(crate) mflashkv_device: Option<String>,
    pub(crate) mflashkv_lba_file: Option<PathBuf>,
    pub(crate) mflashkv_base_lba: u64,
    pub(crate) mflashkv_gpu: i32,
    pub(crate) mflashkv_target_index: u32,
    pub(crate) mflashkv_qid: u32,
    pub(crate) mflashkv_chunk_lbas: u32,
}

pub(crate) fn run_engram(args: EngramCliArgs) -> Result<()> {
    if let Some(target) = resolve_mflash_target(&args) {
        let stats = pack_engram_to_mflashkv(&EngramMFlashPackOptions {
            source_dir: args.model,
            out_dir: args.out,
            layers: args.layers,
            verify: args.verify,
            target,
            base_lba: args.mflashkv_base_lba,
            chunk_lbas: args.mflashkv_chunk_lbas,
        })?;
        println!(
            "MFlashKV Engram manifest written to {} ({:.2} GiB across {} LBAs):",
            stats.manifest_path.display(),
            stats.total_gib,
            stats.total_lbas
        );
        for l in &stats.layers {
            println!(
                "  layer {:02}: {} rows -> LBAs {}..{} ({} LBAs), crc32 first={} mid={} last={}",
                l.layer_id,
                l.num_embeddings,
                l.base_lba,
                l.end_lba_exclusive,
                l.lba_count,
                l.spot_first,
                l.spot_mid,
                l.spot_last,
            );
        }
        println!(
            "Recommended Partition C Cold KV base LBA: {} (ONECAT_COLD_KV_MFLASHKV=1).",
            stats.recommended_cold_kv_base_lba
        );
        println!(
            "Point ONECAT_ENGRAM_DIR at {} and set ONECAT_MFLASHKV_LIB=/path/to/libmflashkv_bridge.so when running `onecat serve`.",
            stats.out_dir.display()
        );
        return Ok(());
    }

    let stats = pack_engram_sidecars(&EngramPackOptions {
        model_dir: args.model,
        out_dir: args.out,
        layers: args.layers,
        verify: args.verify,
    })?;
    println!(
        "Engram sidecars written to {} (engram_hash.safetensors + engram_small.safetensors):",
        stats.out_dir.display()
    );
    for l in &stats.layers {
        println!(
            "  engram-{:02}.rows: {} rows x {} B, row_bias {}, scales {}..{}, nan_codes {}, crc32 {:#010x}",
            l.layer,
            l.rows,
            onecat_weights::ENGRAM_ROW_BYTES,
            l.row_bias,
            l.scale_min,
            l.scale_max,
            l.nan_codes,
            l.crc32
        );
    }
    println!(
        "Place the output next to the model/pack directory (or its `engram/` subdirectory), \
         or point ONECAT_ENGRAM_DIR at it."
    );
    Ok(())
}

fn resolve_mflash_target(args: &EngramCliArgs) -> Option<MFlashPackTarget> {
    if let Some(dev) = &args.mflashkv_device {
        return Some(MFlashPackTarget::Device {
            device_path: dev.clone(),
            gpu: args.mflashkv_gpu,
            target_index: args.mflashkv_target_index,
            qid: args.mflashkv_qid,
        });
    }
    args.mflashkv_lba_file
        .as_ref()
        .map(|p| MFlashPackTarget::LbaFile(p.clone()))
}
