// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Pluggable MFlashKV L3 Cold KV Prefix Store Adapter (Partition C, GPU-Direct).
//
// Zero-`unsafe` adapter implementing `onecat_kv::L3NvmeBlockIo` on top of `onecat_ops::mflashkv::MFlashKvClient`
// AND providing GPU-Direct slab read/write helpers for Partition C (`base_lba >= 68_157_440`).

#[path = "cold_kv_mflashkv_host.rs"]
mod host;

pub(super) use host::RankHiCacheHost;

use std::sync::Arc;

use anyhow::{Result, ensure};
use onecat_kv::{
    L3_LBA_BYTES, L3_MIN_SAFE_RAW_NVME_BASE_LBA, L3DualArenaLayout, L3NvmeBlockIo, L3SlabArena,
    L3SlabArenaStats, L3SlabEntry,
};
use onecat_ops::mflashkv::{MFlashKvClient, MFlashKvOpenParams, MIN_SAFE_COLD_KV_BASE_LBA};
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream};
use tracing::info;

/// Configuration for the optional MFlashKV Partition C Cold KV plugin.
#[derive(Debug, Clone)]
pub struct ColdKvMFlashConfig {
    pub device_path: String,
    pub gpu: i32,
    pub target_index: u32,
    pub qid: u32,
    pub chunk_blocks: u32,
    pub base_lba: u64,
    pub max_size_gib: f64,
    pub comp_arena_fraction: f64,
}

impl Default for ColdKvMFlashConfig {
    fn default() -> Self {
        Self {
            device_path: "/dev/mflashkv_target".to_string(),
            gpu: 0,
            target_index: 0,
            qid: 2,
            chunk_blocks: 64,
            base_lba: MIN_SAFE_COLD_KV_BASE_LBA,
            max_size_gib: 0.0,
            comp_arena_fraction: 0.70,
        }
    }
}

impl ColdKvMFlashConfig {
    /// Returns `true` when `ONECAT_COLD_KV_MFLASHKV` enables raw NVMe Partition C Cold KV.
    #[inline]
    pub fn is_enabled() -> bool {
        std::env::var("ONECAT_COLD_KV_MFLASHKV")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes" | "on"))
    }

    /// Reads optional Partition C Cold KV configuration from environment variables.
    /// Returns `None` unless `ONECAT_COLD_KV_MFLASHKV=1` is set.
    pub fn from_env() -> Option<Self> {
        if !Self::is_enabled() {
            return None;
        }
        let mut cfg = Self::default();
        if let Ok(dev) = std::env::var("ONECAT_COLD_KV_MFLASHKV_DEVICE")
            && !dev.trim().is_empty()
        {
            cfg.device_path = dev.trim().to_string();
        }
        if let Ok(v) = std::env::var("ONECAT_COLD_KV_MFLASHKV_QID")
            && let Ok(q) = v.trim().parse::<u32>()
        {
            cfg.qid = q;
        }
        if let Ok(v) = std::env::var("ONECAT_COLD_KV_MFLASHKV_BASE_LBA")
            && let Ok(lba) = v.trim().parse::<u64>()
        {
            cfg.base_lba = lba;
        }
        if let Ok(v) = std::env::var("ONECAT_COLD_KV_MFLASHKV_MAX_GIB")
            && let Ok(g) = v.trim().parse::<f64>()
            && g.is_finite()
            && g >= 0.0
        {
            cfg.max_size_gib = g;
        }
        if let Ok(v) = std::env::var("ONECAT_COLD_KV_MFLASHKV_COMP_FRACTION")
            && let Ok(f) = v.trim().parse::<f64>()
            && f.is_finite()
            && (0.1..=0.95).contains(&f)
        {
            cfg.comp_arena_fraction = f;
        }
        Some(cfg)
    }
}

/// Computes exact `(comp_slots, win_slots)` for scheduler `L2HostHiCache` sizing from the
/// Partition C usable byte budget reported by workers (zero RAM overhead, 1:1 with Partition C).
pub(super) fn mflashkv_scheduler_caps(
    usable_bytes: usize,
    kv_block_bytes: usize,
    gdn_slot_bytes: usize,
) -> Option<(usize, usize)> {
    let cfg = ColdKvMFlashConfig::from_env()?;
    mflashkv_scheduler_caps_for_cfg(&cfg, usable_bytes, kv_block_bytes, gdn_slot_bytes)
}

fn mflashkv_scheduler_caps_for_cfg(
    cfg: &ColdKvMFlashConfig,
    usable_bytes: usize,
    kv_block_bytes: usize,
    gdn_slot_bytes: usize,
) -> Option<(usize, usize)> {
    if usable_bytes < L3_LBA_BYTES || kv_block_bytes == 0 {
        return None;
    }
    let usable_lbas = (usable_bytes / L3_LBA_BYTES) as u64;
    let comp_slot_lbas = u32::try_from(kv_block_bytes.div_ceil(L3_LBA_BYTES)).ok()?;
    let win_slot_lbas = if gdn_slot_bytes > 0 {
        u32::try_from(gdn_slot_bytes.div_ceil(L3_LBA_BYTES)).ok()?
    } else {
        1
    };
    let frac = if gdn_slot_bytes > 0 {
        cfg.comp_arena_fraction
    } else {
        0.95
    };
    let layout = L3DualArenaLayout::compute(
        usable_lbas,
        0,
        None,
        comp_slot_lbas,
        win_slot_lbas,
        frac,
        false,
    )
    .ok()?;
    let win_slots = if gdn_slot_bytes > 0 {
        layout.win_capacity
    } else {
        0
    };
    Some((layout.comp_capacity, win_slots))
}

/// Bridges [`MFlashKvClient`] to `onecat-kv`'s [`L3NvmeBlockIo`] trait.
pub struct MFlashKvBlockIo {
    client: Arc<MFlashKvClient>,
    total_blocks: u64,
}

impl MFlashKvBlockIo {
    pub fn new(client: Arc<MFlashKvClient>) -> Result<Self> {
        let stats = client.stats()?;
        Ok(Self {
            client,
            total_blocks: stats.block_count,
        })
    }

    #[inline]
    pub fn client(&self) -> &Arc<MFlashKvClient> {
        &self.client
    }
}

impl L3NvmeBlockIo for MFlashKvBlockIo {
    fn backend_name(&self) -> &'static str {
        if self.client.is_bridge_backed() {
            "mflashkv_bridge"
        } else {
            "mflashkv_file_fallback"
        }
    }

    fn block_count(&self) -> u64 {
        self.total_blocks
    }

    fn read_lbas(&self, first_lba: u64, block_count: u32, dst: &mut [u8]) -> Result<()> {
        self.client.read_host(first_lba, block_count, dst)
    }

    fn write_lbas(&self, first_lba: u64, block_count: u32, src: &[u8], fua: bool) -> Result<()> {
        self.client.write_host(first_lba, block_count, src, fua)
    }
}

/// Rank-0 Dual-Arena L3 Cold KV manager backed by MFlashKV Partition C (GPU-Direct slabs).
pub struct MFlashKvColdKvStore {
    client: Arc<MFlashKvClient>,
    layout: L3DualArenaLayout,
    comp_arena: L3SlabArena,
    win_arena: L3SlabArena,
}

impl MFlashKvColdKvStore {
    pub fn open(
        cfg: &ColdKvMFlashConfig,
        comp_block_payload_bytes: usize,
        win_snap_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            cfg.base_lba >= L3_MIN_SAFE_RAW_NVME_BASE_LBA,
            "Cold KV base_lba={} < {} (refusing to overlap Partition A/B)",
            cfg.base_lba,
            L3_MIN_SAFE_RAW_NVME_BASE_LBA
        );
        let comp_slot_lbas = u32::try_from(comp_block_payload_bytes.div_ceil(L3_LBA_BYTES))
            .map_err(|_| anyhow::anyhow!("comp_slot_lbas overflow"))?;
        let win_slot_lbas = u32::try_from(win_snap_bytes.div_ceil(L3_LBA_BYTES))
            .map_err(|_| anyhow::anyhow!("win_slot_lbas overflow"))?;
        let client = Arc::new(MFlashKvClient::open_bridge(&MFlashKvOpenParams {
            gpu: cfg.gpu,
            target_index: cfg.target_index,
            qid: cfg.qid,
            device_path: cfg.device_path.clone(),
            chunk_blocks: cfg.chunk_blocks,
            block_cache_mib: 0,
            min_write_lba: cfg.base_lba.max(MIN_SAFE_COLD_KV_BASE_LBA),
            explicit_lib_path: None,
        })?);
        let total_lbas = client.stats()?.block_count;
        let max_lbas_cap = if cfg.max_size_gib > 0.0 {
            Some(((cfg.max_size_gib * 1024.0 * 1024.0 * 1024.0) / (L3_LBA_BYTES as f64)) as u64)
        } else {
            None
        };
        let layout = L3DualArenaLayout::compute(
            total_lbas,
            cfg.base_lba,
            max_lbas_cap,
            comp_slot_lbas,
            win_slot_lbas,
            cfg.comp_arena_fraction,
            true,
        )?;
        let comp_arena = L3SlabArena::new(
            layout.comp_base_lba,
            layout.comp_slot_lbas,
            layout.comp_capacity,
        );
        let win_arena = L3SlabArena::new(
            layout.win_base_lba,
            layout.win_slot_lbas,
            layout.win_capacity,
        );
        info!(
            device = %cfg.device_path,
            qid = cfg.qid,
            base_lba = layout.comp_base_lba,
            comp_slots = layout.comp_capacity,
            win_slots = layout.win_capacity,
            total_gib = format_args!(
                "{:.2}",
                layout.total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
            ),
            "mounted MFlashKV Partition C Cold KV store"
        );
        Ok(Self {
            client,
            layout,
            comp_arena,
            win_arena,
        })
    }

    #[inline]
    pub fn layout(&self) -> L3DualArenaLayout {
        self.layout
    }

    #[inline]
    pub fn comp_stats(&self) -> L3SlabArenaStats {
        self.comp_arena.stats()
    }

    #[inline]
    pub fn win_stats(&self) -> L3SlabArenaStats {
        self.win_arena.stats()
    }

    /// Writes a batch of compressed KV slabs directly from GPU VRAM to Partition C.
    pub fn store_comp_slabs_gpu(
        &mut self,
        keys_and_checksums: &[(u64, u64)],
        gpu_srcs: &[DevicePtr],
        stream: OnecatStream,
    ) -> Result<Vec<L3SlabEntry>> {
        ensure!(
            keys_and_checksums.len() == gpu_srcs.len(),
            "store_comp_slabs_gpu length mismatch"
        );
        let mut lbas = Vec::with_capacity(keys_and_checksums.len());
        let mut counts = Vec::with_capacity(keys_and_checksums.len());
        let mut entries = Vec::with_capacity(keys_and_checksums.len());
        let slot_lbas = self.comp_arena.slot_lbas();
        for &(key, checksum) in keys_and_checksums {
            let entry = self
                .comp_arena
                .put(key, checksum)
                .ok_or_else(|| anyhow::anyhow!("comp L3 arena full/disabled"))?;
            lbas.push(entry.lba);
            counts.push(slot_lbas);
            entries.push(entry);
        }
        self.client
            .write_slabs_gpu(&lbas, &counts, gpu_srcs, stream, false, true)?;
        Ok(entries)
    }

    /// Reads cached compressed KV slabs directly into GPU VRAM from Partition C.
    /// Returns the matching [`L3SlabEntry`] list (for caller checksum verification) or `None` if
    /// any requested key is absent.
    pub fn restore_comp_slabs_gpu(
        &mut self,
        keys: &[u64],
        gpu_dsts: &[DeviceMutPtr],
        stream: OnecatStream,
    ) -> Result<Option<Vec<L3SlabEntry>>> {
        ensure!(
            keys.len() == gpu_dsts.len(),
            "restore_comp_slabs_gpu length mismatch"
        );
        if !keys.iter().all(|k| self.comp_arena.contains(*k)) {
            return Ok(None);
        }
        let mut lbas = Vec::with_capacity(keys.len());
        let mut counts = Vec::with_capacity(keys.len());
        let mut entries = Vec::with_capacity(keys.len());
        let slot_lbas = self.comp_arena.slot_lbas();
        for &key in keys {
            let Some(entry) = self.comp_arena.get(key) else {
                return Ok(None);
            };
            lbas.push(entry.lba);
            counts.push(slot_lbas);
            entries.push(entry);
        }
        self.client
            .read_slabs_gpu(&lbas, &counts, gpu_dsts, stream, true)?;
        Ok(Some(entries))
    }

    /// Stores a full sliding-window snapshot directly from GPU VRAM to Partition C.
    pub fn store_window_snapshot_gpu(
        &mut self,
        key: u64,
        checksum: u64,
        gpu_src: DevicePtr,
        stream: OnecatStream,
    ) -> Result<L3SlabEntry> {
        let entry = self
            .win_arena
            .put(key, checksum)
            .ok_or_else(|| anyhow::anyhow!("window L3 arena full/disabled"))?;
        self.client.write_slabs_gpu(
            &[entry.lba],
            &[self.win_arena.slot_lbas()],
            &[gpu_src],
            stream,
            false,
            true,
        )?;
        Ok(entry)
    }

    /// Restores a cached sliding-window snapshot directly into GPU VRAM from Partition C.
    pub fn restore_window_snapshot_gpu(
        &mut self,
        key: u64,
        gpu_dst: DeviceMutPtr,
        stream: OnecatStream,
    ) -> Result<Option<L3SlabEntry>> {
        let Some(entry) = self.win_arena.get(key) else {
            return Ok(None);
        };
        self.client.read_slabs_gpu(
            &[entry.lba],
            &[self.win_arena.slot_lbas()],
            &[gpu_dst],
            stream,
            true,
        )?;
        Ok(Some(entry))
    }

    pub fn invalidate_comp_corrupt(&mut self, key: u64) {
        self.comp_arena.invalidate_corrupt(key);
    }

    pub fn invalidate_win_corrupt(&mut self, key: u64) {
        self.win_arena.invalidate_corrupt(key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_kv::payload_fingerprint_u64;

    #[test]
    fn block_io_roundtrip_and_partition_b_write_guard() {
        let path = std::env::temp_dir().join(format!(
            "onecat_cold_kv_mflashkv_test_{}.bin",
            std::process::id()
        ));
        let base_lba = MIN_SAFE_COLD_KV_BASE_LBA;
        std::fs::write(&path, vec![0u8; 8 * L3_LBA_BYTES]).unwrap();

        let client =
            Arc::new(MFlashKvClient::open_file_fallback(&path, base_lba, true, base_lba).unwrap());
        let io = MFlashKvBlockIo::new(client).unwrap();
        assert_eq!(io.backend_name(), "mflashkv_file_fallback");
        assert_eq!(io.block_count(), base_lba + 8);

        let payload: Vec<u8> = (0..(2 * L3_LBA_BYTES))
            .map(|i| ((i * 13 + 7) & 0xFF) as u8)
            .collect();
        let fp = payload_fingerprint_u64(&payload);

        // Writes below Partition C base LBA must be rejected.
        assert!(
            io.write_lbas(base_lba - 1, 1, &payload[..L3_LBA_BYTES], false)
                .is_err()
        );

        // Partition C write + readback + fingerprint check.
        let mut arena = L3SlabArena::new(base_lba, 2, 4);
        let entry = arena.put(0xCAFE, fp).unwrap();
        io.write_lbas(entry.lba, 2, &payload, false).unwrap();

        let hit = arena.get(0xCAFE).unwrap();
        let mut readback = vec![0u8; 2 * L3_LBA_BYTES];
        io.read_lbas(hit.lba, 2, &mut readback).unwrap();
        assert_eq!(payload_fingerprint_u64(&readback), hit.checksum);
        assert_eq!(readback, payload);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn scheduler_caps_match_partition_c_dual_arena_layout() {
        // Exact reference Partition C geometry: total_lbas=125_026_902, base=68_157_440, tail=16_384.
        let cfg = ColdKvMFlashConfig::default();
        let total_lbas: u64 = 125_026_902;
        let usable_lbas: u64 = total_lbas - MIN_SAFE_COLD_KV_BASE_LBA - 16_384;
        let usable_bytes = (usable_lbas as usize) * L3_LBA_BYTES;
        let kv_block_bytes = 27_200usize; // DeepSeek-V4.1 4 KV sources
        let gdn_slot_bytes = 5_910_528usize; // DeepSeek-V4.1 40-layer window + 3 C2 prefix state
        let (comp_cap, win_cap) =
            mflashkv_scheduler_caps_for_cfg(&cfg, usable_bytes, kv_block_bytes, gdn_slot_bytes)
                .expect("caps should be computed");
        let worker_layout = L3DualArenaLayout::compute(
            total_lbas,
            cfg.base_lba,
            None,
            kv_block_bytes.div_ceil(L3_LBA_BYTES) as u32,
            gdn_slot_bytes.div_ceil(L3_LBA_BYTES) as u32,
            cfg.comp_arena_fraction,
            true,
        )
        .expect("worker layout should succeed");
        assert_eq!(comp_cap, worker_layout.comp_capacity);
        assert_eq!(win_cap, worker_layout.win_capacity);
        assert!(
            comp_cap > 5_000_000,
            "expected >5M cold KV blocks, got {comp_cap}"
        );
        assert!(
            win_cap > 10_000,
            "expected >10K window checkpoints, got {win_cap}"
        );
    }
}
