// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Safe Typed MFlashKV Plugin Client (Raw NVMe Engram & GPU-Direct L3 Cold KV).
//
// Wraps `onecat_sys::mflashkv` with thread-safe synchronization, Partition A/B write-protection
// guards (`MIN_SAFE_COLD_KV_BASE_LBA = 68_157_440`), and an optional pure-Rust local LBA file
// fallback so all upper crates (`onecat-kv`, `onecat-models`, `onecat-engine`) stay 100% safe.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result, anyhow, bail, ensure};
use onecat_sys::mflashkv::{self, MFlashKvHandle};

use crate::{DeviceMutPtr, DevicePtr, OnecatStream};

pub use onecat_sys::mflashkv::{MFLASHKV_LBA_BYTES, MFlashKvGatherStats, MFlashKvStats};

/// Hard LBA floor for writable Cold KV partitions on raw MFlashKV NVMe targets.
/// LBAs `0..16,777,215` (Partition A) and `16,777,216..67,978,741` (Partition B) are strictly
/// read-only weight/Engram partitions and must NEVER be overwritten.
pub const MIN_SAFE_COLD_KV_BASE_LBA: u64 = 68_157_440;

/// Hard LBA floor for packing read-only Partition B Engram tables (`64 GiB`).
/// LBAs `0..16,777,215` (Partition A) are reserved and must never be overwritten by Engram packing.
pub const MIN_SAFE_ENGRAM_BASE_LBA: u64 = 16_777_216;

#[derive(Debug, Clone)]
pub struct MFlashKvOpenParams {
    pub gpu: i32,
    pub target_index: u32,
    pub qid: u32,
    pub device_path: String,
    pub chunk_blocks: u32,
    pub block_cache_mib: u64,
    pub min_write_lba: u64,
    pub explicit_lib_path: Option<PathBuf>,
}

impl Default for MFlashKvOpenParams {
    fn default() -> Self {
        Self {
            gpu: 0,
            target_index: 0,
            qid: 1,
            device_path: "/dev/mflashkv_target".to_string(),
            chunk_blocks: 32,
            block_cache_mib: 0,
            min_write_lba: MIN_SAFE_COLD_KV_BASE_LBA,
            explicit_lib_path: None,
        }
    }
}

enum ClientInner {
    Bridge(Mutex<MFlashKvHandle>),
    FileFallback {
        file: File,
        file_base_lba: u64,
        block_count: u64,
        writable: bool,
    },
}

/// Safe, `Send + Sync` client for raw 4 KiB LBA NVMe row gather and GPU-Direct slab transfers.
pub struct MFlashKvClient {
    inner: ClientInner,
    min_write_lba: u64,
}

impl MFlashKvClient {
    /// Returns `true` when `libmflashkv_bridge.so` is loadable on this host.
    pub fn is_plugin_available(explicit_lib_path: Option<&Path>) -> bool {
        mflashkv::is_available(explicit_lib_path)
    }

    /// Opens a live MFlashKV raw NVMe queue via the dynamically loaded `libmflashkv_bridge.so`.
    pub fn open_bridge(params: &MFlashKvOpenParams) -> Result<Self> {
        let mut handle = MFlashKvHandle::open(
            params.gpu,
            params.target_index,
            params.qid,
            &params.device_path,
            params.chunk_blocks,
            params.explicit_lib_path.as_deref(),
        )
        .map_err(|e| anyhow!(e))?;
        if params.block_cache_mib > 0 {
            handle
                .configure_block_cache(params.block_cache_mib)
                .map_err(|e| anyhow!(e))?;
        }
        Ok(Self {
            inner: ClientInner::Bridge(Mutex::new(handle)),
            min_write_lba: params.min_write_lba.max(MIN_SAFE_COLD_KV_BASE_LBA),
        })
    }

    /// Opens a live MFlashKV raw NVMe queue specifically for offline Partition B Engram packing.
    /// Enforces `base_lba >= MIN_SAFE_ENGRAM_BASE_LBA` (64 GiB) so Partition A is never overwritten.
    pub fn open_bridge_for_engram_pack(params: &MFlashKvOpenParams, base_lba: u64) -> Result<Self> {
        ensure!(
            base_lba >= MIN_SAFE_ENGRAM_BASE_LBA,
            "refusing Engram pack at base_lba={base_lba} < {MIN_SAFE_ENGRAM_BASE_LBA} \
             (protects 64 GiB Partition A)"
        );
        let handle = MFlashKvHandle::open(
            params.gpu,
            params.target_index,
            params.qid,
            &params.device_path,
            params.chunk_blocks,
            params.explicit_lib_path.as_deref(),
        )
        .map_err(|e| anyhow!(e))?;
        Ok(Self {
            inner: ClientInner::Bridge(Mutex::new(handle)),
            min_write_lba: base_lba,
        })
    }

    /// Creates (or truncates) a local flat LBA image file for offline Engram packing or testing.
    pub fn create_file_fallback(
        path: &Path,
        file_base_lba: u64,
        min_write_lba: u64,
    ) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create parent dir for {}", path.display()))?;
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .with_context(|| format!("failed to create LBA image file {}", path.display()))?;
        Ok(Self {
            inner: ClientInner::FileFallback {
                file,
                file_base_lba,
                block_count: u64::MAX,
                writable: true,
            },
            min_write_lba,
        })
    }

    /// Opens a local LBA image file fallback (read-only or read-write) using the exact same
    /// 4 KiB LBA addressing and packed-row layout as `libmflashkv_bridge.so`.
    pub fn open_file_fallback(
        path: &Path,
        file_base_lba: u64,
        writable: bool,
        min_write_lba: u64,
    ) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(writable)
            .open(path)
            .with_context(|| format!("failed to open LBA fallback file {}", path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("failed to stat {}", path.display()))?
            .len();
        let block_count = file_base_lba.saturating_add(len / MFLASHKV_LBA_BYTES as u64);
        Ok(Self {
            inner: ClientInner::FileFallback {
                file,
                file_base_lba,
                block_count,
                writable,
            },
            min_write_lba,
        })
    }

    #[inline]
    pub fn is_bridge_backed(&self) -> bool {
        matches!(self.inner, ClientInner::Bridge(_))
    }

    #[inline]
    pub fn min_write_lba(&self) -> u64 {
        self.min_write_lba
    }

    pub fn stats(&self) -> Result<MFlashKvStats> {
        match &self.inner {
            ClientInner::Bridge(mu) => {
                let guard = mu
                    .lock()
                    .map_err(|_| anyhow!("MFlashKvClient mutex poisoned"))?;
                guard.stats().map_err(|e| anyhow!(e))
            }
            ClientInner::FileFallback { block_count, .. } => Ok(MFlashKvStats {
                block_count: *block_count,
                ..MFlashKvStats::default()
            }),
        }
    }

    pub fn gather_stats(&self) -> Result<MFlashKvGatherStats> {
        match &self.inner {
            ClientInner::Bridge(mu) => {
                let guard = mu
                    .lock()
                    .map_err(|_| anyhow!("MFlashKvClient mutex poisoned"))?;
                guard.gather_stats().map_err(|e| anyhow!(e))
            }
            ClientInner::FileFallback { .. } => Ok(MFlashKvGatherStats::default()),
        }
    }

    /// Gathers `row_ids.len()` fixed-size rows packed `rows_per_block` per 4 KiB LBA starting at
    /// `base_lba` into `out_rows` (`row_ids.len() * row_bytes` bytes).
    pub fn gather_rows(
        &self,
        row_ids: &[i64],
        row_bytes: u32,
        rows_per_block: u32,
        base_lba: u64,
        out_rows: &mut [u8],
    ) -> Result<()> {
        ensure!(
            row_bytes > 0 && rows_per_block > 0,
            "invalid gather geometry: row_bytes={row_bytes}, rows_per_block={rows_per_block}"
        );
        ensure!(
            (row_bytes as usize).saturating_mul(rows_per_block as usize) <= MFLASHKV_LBA_BYTES,
            "packed rows exceed 4 KiB LBA ({row_bytes} * {rows_per_block} > {MFLASHKV_LBA_BYTES})"
        );
        let need = row_ids
            .len()
            .checked_mul(row_bytes as usize)
            .ok_or_else(|| anyhow!("gather_rows byte length overflow"))?;
        ensure!(
            out_rows.len() >= need,
            "gather_rows output buffer too small: {} < {need}",
            out_rows.len()
        );
        if row_ids.is_empty() {
            return Ok(());
        }

        match &self.inner {
            ClientInner::Bridge(mu) => {
                let mut guard = mu
                    .lock()
                    .map_err(|_| anyhow!("MFlashKvClient mutex poisoned"))?;
                guard
                    .gather_rows(row_ids, row_bytes, rows_per_block, base_lba, out_rows)
                    .map_err(|e| anyhow!(e))
            }
            ClientInner::FileFallback {
                file,
                file_base_lba,
                ..
            } => {
                let rb = row_bytes as usize;
                let rpb = rows_per_block as u64;
                let mut block_cache: HashMap<u64, [u8; MFLASHKV_LBA_BYTES]> = HashMap::new();
                for (i, &rid) in row_ids.iter().enumerate() {
                    ensure!(rid >= 0, "negative row_id {rid} in gather_rows");
                    let rid_u = rid as u64;
                    let rel_lba = rid_u / rpb;
                    let row_in_lba = (rid_u % rpb) as usize;
                    let abs_lba = base_lba
                        .checked_add(rel_lba)
                        .ok_or_else(|| anyhow!("LBA overflow for row {rid_u}"))?;
                    let file_lba = abs_lba.checked_sub(*file_base_lba).ok_or_else(|| {
                        anyhow!("LBA {abs_lba} below file_base_lba {file_base_lba}")
                    })?;
                    let block = match block_cache.entry(file_lba) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            let mut buf = [0u8; MFLASHKV_LBA_BYTES];
                            let byte_off = file_lba
                                .checked_mul(MFLASHKV_LBA_BYTES as u64)
                                .ok_or_else(|| anyhow!("file byte offset overflow"))?;
                            file.read_exact_at(&mut buf, byte_off).with_context(|| {
                                format!("LBA fallback pread failed at LBA {abs_lba}")
                            })?;
                            e.insert(buf)
                        }
                    };
                    let src_off = row_in_lba * rb;
                    let dst_off = i * rb;
                    out_rows[dst_off..dst_off + rb].copy_from_slice(&block[src_off..src_off + rb]);
                }
                Ok(())
            }
        }
    }

    pub fn read_host(&self, first_block: u64, block_count: u32, host_dst: &mut [u8]) -> Result<()> {
        let need = (block_count as usize) * MFLASHKV_LBA_BYTES;
        ensure!(
            host_dst.len() >= need,
            "read_host dst too small: {} < {need}",
            host_dst.len()
        );
        if block_count == 0 {
            return Ok(());
        }
        match &self.inner {
            ClientInner::Bridge(mu) => {
                let mut guard = mu
                    .lock()
                    .map_err(|_| anyhow!("MFlashKvClient mutex poisoned"))?;
                guard
                    .read_host(first_block, block_count, host_dst)
                    .map_err(|e| anyhow!(e))
            }
            ClientInner::FileFallback {
                file,
                file_base_lba,
                ..
            } => {
                let rel = first_block.checked_sub(*file_base_lba).ok_or_else(|| {
                    anyhow!("read_host LBA {first_block} below file_base_lba {file_base_lba}")
                })?;
                let byte_off = rel
                    .checked_mul(MFLASHKV_LBA_BYTES as u64)
                    .ok_or_else(|| anyhow!("read_host offset overflow"))?;
                file.read_exact_at(&mut host_dst[..need], byte_off)
                    .with_context(|| format!("read_host failed at LBA {first_block}"))?;
                Ok(())
            }
        }
    }

    pub fn write_host(
        &self,
        first_block: u64,
        block_count: u32,
        host_src: &[u8],
        fua: bool,
    ) -> Result<()> {
        ensure!(
            first_block >= self.min_write_lba,
            "refusing MFlashKV write at LBA {first_block} < min_write_lba {} (protects read-only partitions)",
            self.min_write_lba
        );
        let need = (block_count as usize) * MFLASHKV_LBA_BYTES;
        ensure!(
            host_src.len() >= need,
            "write_host src too small: {} < {need}",
            host_src.len()
        );
        if block_count == 0 {
            return Ok(());
        }
        match &self.inner {
            ClientInner::Bridge(mu) => {
                let mut guard = mu
                    .lock()
                    .map_err(|_| anyhow!("MFlashKvClient mutex poisoned"))?;
                guard
                    .write_host(first_block, block_count, host_src, fua)
                    .map_err(|e| anyhow!(e))
            }
            ClientInner::FileFallback {
                file,
                file_base_lba,
                writable,
                ..
            } => {
                ensure!(*writable, "file fallback opened read-only");
                let rel = first_block.checked_sub(*file_base_lba).ok_or_else(|| {
                    anyhow!("write_host LBA {first_block} below file_base_lba {file_base_lba}")
                })?;
                let byte_off = rel
                    .checked_mul(MFLASHKV_LBA_BYTES as u64)
                    .ok_or_else(|| anyhow!("write_host offset overflow"))?;
                file.write_all_at(&host_src[..need], byte_off)
                    .with_context(|| format!("write_host failed at LBA {first_block}"))?;
                Ok(())
            }
        }
    }

    /// Reads one or more 4 KiB LBA slabs directly into GPU VRAM via MFlashKV GPU-Direct.
    /// Synchronizes `stream` before starting the NVMe DMA so prior kernels writing metadata
    /// have completed before the bridge touches GPU memory.
    pub fn read_slabs_gpu(
        &self,
        first_blocks: &[u64],
        block_counts: &[u32],
        gpu_dsts: &[DeviceMutPtr],
        stream: OnecatStream,
        sync: bool,
    ) -> Result<()> {
        ensure!(
            first_blocks.len() == block_counts.len() && first_blocks.len() == gpu_dsts.len(),
            "read_slabs_gpu slice length mismatch"
        );
        if first_blocks.is_empty() {
            return Ok(());
        }
        let ClientInner::Bridge(mu) = &self.inner else {
            bail!("read_slabs_gpu requires live libmflashkv_bridge.so (not file fallback)");
        };
        if !stream.is_null() {
            crate::stream_sync(stream)?;
        }
        let ptrs: Vec<u64> = gpu_dsts.iter().map(|p| p.as_u64()).collect();
        let mut guard = mu
            .lock()
            .map_err(|_| anyhow!("MFlashKvClient mutex poisoned"))?;
        // SAFETY: `DeviceMutPtr` encapsulates validated GPU buffer addresses from `onecat-ops`;
        // null stream targets MFlashKV's default CUDA stream after `stream_sync`.
        unsafe {
            guard.read_slabs_gpu(
                first_blocks,
                block_counts,
                &ptrs,
                std::ptr::null_mut(),
                sync,
            )
        }
        .map_err(|e| anyhow!(e))
    }

    /// Writes one or more GPU VRAM slabs directly to raw NVMe Partition C (`first_block >= min_write_lba`).
    pub fn write_slabs_gpu(
        &self,
        first_blocks: &[u64],
        block_counts: &[u32],
        gpu_srcs: &[DevicePtr],
        stream: OnecatStream,
        fua: bool,
        sync: bool,
    ) -> Result<()> {
        ensure!(
            first_blocks.len() == block_counts.len() && first_blocks.len() == gpu_srcs.len(),
            "write_slabs_gpu slice length mismatch"
        );
        for &lba in first_blocks {
            ensure!(
                lba >= self.min_write_lba,
                "refusing GPU-Direct NVMe write at LBA {lba} < min_write_lba {} (protects read-only partitions)",
                self.min_write_lba
            );
        }
        if first_blocks.is_empty() {
            return Ok(());
        }
        let ClientInner::Bridge(mu) = &self.inner else {
            bail!("write_slabs_gpu requires live libmflashkv_bridge.so (not file fallback)");
        };
        if !stream.is_null() {
            crate::stream_sync(stream)?;
        }
        let ptrs: Vec<u64> = gpu_srcs.iter().map(|p| p.as_u64()).collect();
        let mut guard = mu
            .lock()
            .map_err(|_| anyhow!("MFlashKvClient mutex poisoned"))?;
        // SAFETY: `DevicePtr` encapsulates validated GPU buffer addresses from `onecat-ops`;
        // null stream targets MFlashKV's default CUDA stream after `stream_sync`.
        unsafe {
            guard.write_slabs_gpu(
                first_blocks,
                block_counts,
                &ptrs,
                std::ptr::null_mut(),
                fua,
                sync,
            )
        }
        .map_err(|e| anyhow!(e))
    }

    pub fn sync_stream(&self, stream: OnecatStream) -> Result<()> {
        if !stream.is_null() {
            crate::stream_sync(stream)?;
        }
        match &self.inner {
            ClientInner::Bridge(mu) => {
                let mut guard = mu
                    .lock()
                    .map_err(|_| anyhow!("MFlashKvClient mutex poisoned"))?;
                // SAFETY: null stream synchronizes the MFlashKV bridge default stream.
                unsafe { guard.sync_stream(std::ptr::null_mut()) }.map_err(|e| anyhow!(e))
            }
            ClientInner::FileFallback { .. } => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn file_fallback_gather_rows_and_write_guard() {
        let dir = std::env::temp_dir().join(format!("onecat_mflashkv_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("engram_lba.bin");

        // Build 2 LBAs (15 rows of 264 bytes per LBA) starting at base_lba = 100.
        let mut img = vec![0u8; 2 * MFLASHKV_LBA_BYTES];
        for row in 0..20usize {
            let lba = row / 15;
            let off = lba * MFLASHKV_LBA_BYTES + (row % 15) * 264;
            for b in 0..264 {
                img[off + b] = ((row * 13 + b) & 0xFF) as u8;
            }
        }
        let mut f = File::create(&path).unwrap();
        f.write_all(&img).unwrap();
        drop(f);

        let client = MFlashKvClient::open_file_fallback(&path, 100, true, 101).unwrap();
        let row_ids = [0i64, 14, 15, 19, 0];
        let mut out = vec![0u8; row_ids.len() * 264];
        client
            .gather_rows(&row_ids, 264, 15, 100, &mut out)
            .unwrap();
        for (i, &rid) in row_ids.iter().enumerate() {
            for b in 0..264 {
                assert_eq!(out[i * 264 + b], ((rid as usize * 13 + b) & 0xFF) as u8);
            }
        }

        // Write guard must reject LBA 100 (< min_write_lba 101) and accept LBA 101.
        let page = vec![0x5Au8; MFLASHKV_LBA_BYTES];
        assert!(client.write_host(100, 1, &page, false).is_err());
        client.write_host(101, 1, &page, false).unwrap();
        let mut rd = vec![0u8; MFLASHKV_LBA_BYTES];
        client.read_host(101, 1, &mut rd).unwrap();
        assert_eq!(rd, page);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
