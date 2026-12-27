// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Pluggable L3 NVMe Raw Block I/O & Dual-Arena Prefix Cold KV Store.
//
// Zero-`unsafe`, zero-GPU-dependency L3 storage layer complementing [`crate::L3NvmeKvCache`]:
//   - [`L3NvmeBlockIo`] trait: pluggable 4 KiB LBA transport (implemented by standard file I/O
//     here and by GPU-Direct MFlashKV Partition C plugin in `onecat-ops`/`onecat-models`).
//   - [`L3SlabArena`]: fixed-slot O(1) LRU arena on raw 4 KiB LBAs with hard read-only partition
//     guard (`L3_MIN_SAFE_RAW_NVME_BASE_LBA = 68_157_440`) and 64-bit integrity checksums.
//   - [`L3DualArenaLayout`]: zero-fragmentation split into Compressed-KV blocks + Sliding-Window
//     snapshots for hybrid MLA/SWA models (e.g. DeepSeek-V4.1 Partition C).

use std::collections::{HashMap, VecDeque};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

pub const L3_LBA_BYTES: usize = 4096;

/// Minimum writable LBA on raw multi-partition MFlashKV NVMe namespaces.
/// Strictly protects Partition A (PLE, LBAs `0..16,777,215`) and Partition B
/// (Engram, LBAs `16,777,216..67,978,741`) from ever being overwritten by Cold KV.
pub const L3_MIN_SAFE_RAW_NVME_BASE_LBA: u64 = 68_157_440;

/// Tail safety margin (64 MiB = 16,384 LBAs) reserved before end of raw NVMe namespace.
pub const L3_TAIL_GUARD_LBAS: u64 = 16_384;

/// Pluggable 4 KiB block-level backing transport for L3 NVMe Cold KV storage.
pub trait L3NvmeBlockIo: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn block_count(&self) -> u64;
    fn read_lbas(&self, first_lba: u64, block_count: u32, dst: &mut [u8]) -> Result<()>;
    fn write_lbas(&self, first_lba: u64, block_count: u32, src: &[u8], fua: bool) -> Result<()>;
}

/// Pure-Rust POSIX file-backed [`L3NvmeBlockIo`] implementation (zero external dependencies).
pub struct FileL3BlockIo {
    file: File,
    base_lba: u64,
    total_lbas: u64,
}

impl FileL3BlockIo {
    pub fn open_or_create(path: &Path, total_lbas: u64, base_lba: u64) -> Result<Self> {
        ensure!(total_lbas > 0, "total_lbas must be > 0");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .with_context(|| format!("failed to open L3 file {}", path.display()))?;
        let target_bytes = total_lbas
            .checked_mul(L3_LBA_BYTES as u64)
            .ok_or_else(|| anyhow::anyhow!("L3 file size overflow"))?;
        if file.metadata()?.len() < target_bytes {
            file.set_len(target_bytes)
                .with_context(|| format!("failed to size L3 file {}", path.display()))?;
        }
        Ok(Self {
            file,
            base_lba,
            total_lbas,
        })
    }
}

impl L3NvmeBlockIo for FileL3BlockIo {
    fn backend_name(&self) -> &'static str {
        "file_l3_lba"
    }

    fn block_count(&self) -> u64 {
        self.base_lba.saturating_add(self.total_lbas)
    }

    fn read_lbas(&self, first_lba: u64, block_count: u32, dst: &mut [u8]) -> Result<()> {
        let need = (block_count as usize) * L3_LBA_BYTES;
        ensure!(dst.len() >= need, "read_lbas dst too small");
        let rel = first_lba
            .checked_sub(self.base_lba)
            .ok_or_else(|| anyhow::anyhow!("LBA {first_lba} below base_lba {}", self.base_lba))?;
        ensure!(
            rel.saturating_add(u64::from(block_count)) <= self.total_lbas,
            "read_lbas range out of bounds"
        );
        self.file
            .read_exact_at(&mut dst[..need], rel * L3_LBA_BYTES as u64)
            .with_context(|| format!("L3 file read failed at LBA {first_lba}"))?;
        Ok(())
    }

    fn write_lbas(&self, first_lba: u64, block_count: u32, src: &[u8], _fua: bool) -> Result<()> {
        let need = (block_count as usize) * L3_LBA_BYTES;
        ensure!(src.len() >= need, "write_lbas src too small");
        let rel = first_lba
            .checked_sub(self.base_lba)
            .ok_or_else(|| anyhow::anyhow!("LBA {first_lba} below base_lba {}", self.base_lba))?;
        ensure!(
            rel.saturating_add(u64::from(block_count)) <= self.total_lbas,
            "write_lbas range out of bounds"
        );
        self.file
            .write_all_at(&src[..need], rel * L3_LBA_BYTES as u64)
            .with_context(|| format!("L3 file write failed at LBA {first_lba}"))?;
        Ok(())
    }
}

/// Fast 64-bit integrity fingerprint over a 4-byte-aligned payload (matches GPU sum+stride hash).
#[inline]
pub fn payload_fingerprint_u64(payload: &[u8]) -> u64 {
    let mut s1: i64 = 0;
    let mut s2: i64 = 0;
    let (chunks, rem) = payload.as_chunks::<4>();
    for (idx, c) in chunks.iter().enumerate() {
        let v = i64::from(i32::from_le_bytes(*c));
        s1 = s1.wrapping_add(v);
        if idx % 17 == 0 {
            s2 = s2.wrapping_add(v);
        }
    }
    for &b in rem {
        s1 = s1.wrapping_add(i64::from(b));
    }
    (s1 as u64) ^ (((s2 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 3)
}

/// Chained 64-bit prefix block hash for fixed-size token blocks.
pub fn chained_prefix_block_hashes(token_ids: &[i32], block_tokens: usize, salt: u64) -> Vec<u64> {
    if block_tokens == 0 {
        return Vec::new();
    }
    let n_blocks = token_ids.len() / block_tokens;
    let mut out = Vec::with_capacity(n_blocks);
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ salt;
    for chunk in token_ids.chunks_exact(block_tokens) {
        for &tok in chunk {
            h ^= (tok as u32) as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
        // Finalize mix step per block while keeping chaining across blocks.
        h ^= h >> 33;
        h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 33;
        out.push(h);
    }
    out
}

/// Geometry of a 2-arena L3 NVMe partition (Compressed KV blocks + Window KV snapshots).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L3DualArenaLayout {
    pub comp_base_lba: u64,
    pub comp_slot_lbas: u32,
    pub comp_capacity: usize,
    pub win_base_lba: u64,
    pub win_slot_lbas: u32,
    pub win_capacity: usize,
    pub end_lba_exclusive: u64,
}

impl L3DualArenaLayout {
    /// Partitions `[base_lba, total_device_lbas - tail_guard)` into two disjoint fixed-slot arenas.
    /// Enforces `base_lba >= L3_MIN_SAFE_RAW_NVME_BASE_LBA` when `enforce_raw_nvme_guard` is true.
    pub fn compute(
        total_device_lbas: u64,
        base_lba: u64,
        max_lbas_cap: Option<u64>,
        comp_slot_lbas: u32,
        win_slot_lbas: u32,
        comp_fraction: f64,
        enforce_raw_nvme_guard: bool,
    ) -> Result<Self> {
        if enforce_raw_nvme_guard && base_lba < L3_MIN_SAFE_RAW_NVME_BASE_LBA {
            bail!(
                "refusing L3 Cold KV layout at base_lba={base_lba} < {L3_MIN_SAFE_RAW_NVME_BASE_LBA} \
                 (would overlap read-only Partition A / Partition B)"
            );
        }
        ensure!(
            comp_slot_lbas > 0 && win_slot_lbas > 0,
            "slot LBA sizes must be > 0"
        );
        let tail_guard = if enforce_raw_nvme_guard {
            L3_TAIL_GUARD_LBAS
        } else {
            0
        };
        let min_end = base_lba.saturating_add(tail_guard);
        ensure!(
            total_device_lbas > min_end,
            "NVMe capacity ({total_device_lbas} LBAs) too small for base_lba={base_lba}"
        );
        let avail_lbas = total_device_lbas - min_end;
        let usable_lbas = match max_lbas_cap {
            Some(cap) if cap > 0 => avail_lbas.min(cap),
            _ => avail_lbas,
        };
        let frac = comp_fraction.clamp(0.1, 0.95);
        let comp_budget = ((usable_lbas as f64) * frac) as u64;
        let comp_capacity = (comp_budget / u64::from(comp_slot_lbas)) as usize;
        let comp_used = (comp_capacity as u64) * u64::from(comp_slot_lbas);
        let win_base_lba = base_lba + comp_used;
        let win_budget = usable_lbas.saturating_sub(comp_used);
        let win_capacity = (win_budget / u64::from(win_slot_lbas)) as usize;
        let end_lba_exclusive = win_base_lba + (win_capacity as u64) * u64::from(win_slot_lbas);
        ensure!(
            comp_capacity > 0 && win_capacity > 0,
            "L3 dual arena capacity too small: comp={comp_capacity}, win={win_capacity}"
        );
        Ok(Self {
            comp_base_lba: base_lba,
            comp_slot_lbas,
            comp_capacity,
            win_base_lba,
            win_slot_lbas,
            win_capacity,
            end_lba_exclusive,
        })
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.end_lba_exclusive
            .saturating_sub(self.comp_base_lba)
            .saturating_mul(L3_LBA_BYTES as u64)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct L3SlabEntry {
    pub slot_idx: usize,
    pub lba: u64,
    pub checksum: u64,
    generation: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct L3SlabArenaStats {
    pub capacity_slots: usize,
    pub used_slots: usize,
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    pub evictions: u64,
    pub checksum_mismatches: u64,
}

/// Fixed-slot O(1) LRU LBA arena with checksum tracking for raw NVMe Cold KV slabs.
#[derive(Debug)]
pub struct L3SlabArena {
    base_lba: u64,
    slot_lbas: u32,
    capacity: usize,
    entries: HashMap<u64, L3SlabEntry>,
    free_slots: Vec<usize>,
    lru: VecDeque<(u64, u64)>,
    next_gen: u64,
    stats: L3SlabArenaStats,
}

impl L3SlabArena {
    pub fn new(base_lba: u64, slot_lbas: u32, capacity: usize) -> Self {
        let free_slots = (0..capacity).rev().collect();
        Self {
            base_lba,
            slot_lbas,
            capacity,
            entries: HashMap::with_capacity(capacity.min(65_536)),
            free_slots,
            lru: VecDeque::with_capacity(capacity.min(65_536)),
            next_gen: 1,
            stats: L3SlabArenaStats {
                capacity_slots: capacity,
                ..L3SlabArenaStats::default()
            },
        }
    }

    #[inline]
    pub fn slot_lbas(&self) -> u32 {
        self.slot_lbas
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        (self.slot_lbas as usize) * L3_LBA_BYTES
    }

    #[inline]
    pub fn stats(&self) -> L3SlabArenaStats {
        self.stats
    }

    #[inline]
    pub fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key)
    }

    fn bump_gen(&mut self) -> u64 {
        let g = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        g
    }

    /// Allocates (or refreshes) an LBA slot for `key` with integrity `checksum`.
    pub fn put(&mut self, key: u64, checksum: u64) -> Option<L3SlabEntry> {
        if self.capacity == 0 {
            return None;
        }
        if self.entries.contains_key(&key) {
            let g = self.bump_gen();
            let entry = self.entries.get_mut(&key)?;
            entry.checksum = checksum;
            entry.generation = g;
            let copy = *entry;
            self.lru.push_back((key, g));
            self.stats.writes = self.stats.writes.saturating_add(1);
            return Some(copy);
        }
        let slot_idx = self.alloc_or_evict_slot()?;
        let g = self.bump_gen();
        let lba = self.base_lba + (slot_idx as u64) * u64::from(self.slot_lbas);
        let entry = L3SlabEntry {
            slot_idx,
            lba,
            checksum,
            generation: g,
        };
        self.entries.insert(key, entry);
        self.lru.push_back((key, g));
        self.stats.used_slots = self.entries.len();
        self.stats.writes = self.stats.writes.saturating_add(1);
        Some(entry)
    }

    /// Looks up `key`, promoting its LRU recency on hit.
    pub fn get(&mut self, key: u64) -> Option<L3SlabEntry> {
        if !self.entries.contains_key(&key) {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        }
        let g = self.bump_gen();
        let entry = self.entries.get_mut(&key)?;
        entry.generation = g;
        let copy = *entry;
        self.lru.push_back((key, g));
        self.stats.hits = self.stats.hits.saturating_add(1);
        Some(copy)
    }

    /// Evicts a corrupted entry upon checksum mismatch and returns its slot to the free list.
    pub fn invalidate_corrupt(&mut self, key: u64) {
        if let Some(removed) = self.entries.remove(&key) {
            self.free_slots.push(removed.slot_idx);
            self.stats.used_slots = self.entries.len();
            self.stats.checksum_mismatches = self.stats.checksum_mismatches.saturating_add(1);
        }
    }

    fn alloc_or_evict_slot(&mut self) -> Option<usize> {
        if let Some(slot) = self.free_slots.pop() {
            return Some(slot);
        }
        while let Some((k, g)) = self.lru.pop_front() {
            if let Some(e) = self.entries.get(&k)
                && e.generation == g
            {
                let evicted = self.entries.remove(&k)?;
                self.stats.evictions = self.stats.evictions.saturating_add(1);
                self.stats.used_slots = self.entries.len();
                return Some(evicted.slot_idx);
            }
        }
        None
    }

    /// Convenience host-side write + index update over any [`L3NvmeBlockIo`].
    pub fn write_block(
        &mut self,
        io: &dyn L3NvmeBlockIo,
        key: u64,
        payload: &[u8],
        fua: bool,
    ) -> Result<L3SlabEntry> {
        let need = self.slot_bytes();
        ensure!(
            payload.len() == need,
            "L3SlabArena::write_block expects {need} bytes, got {}",
            payload.len()
        );
        let checksum = payload_fingerprint_u64(payload);
        let entry = self
            .put(key, checksum)
            .ok_or_else(|| anyhow::anyhow!("L3SlabArena has zero capacity"))?;
        io.write_lbas(entry.lba, self.slot_lbas, payload, fua)?;
        Ok(entry)
    }

    /// Convenience host-side read + integrity check over any [`L3NvmeBlockIo`].
    /// Returns `Ok(true)` on verified hit, `Ok(false)` on miss or invalidated checksum mismatch.
    pub fn read_block_verified(
        &mut self,
        io: &dyn L3NvmeBlockIo,
        key: u64,
        dst: &mut [u8],
    ) -> Result<bool> {
        let need = self.slot_bytes();
        ensure!(
            dst.len() >= need,
            "L3SlabArena::read_block_verified dst too small: {} < {need}",
            dst.len()
        );
        let Some(entry) = self.get(key) else {
            return Ok(false);
        };
        io.read_lbas(entry.lba, self.slot_lbas, &mut dst[..need])?;
        let actual = payload_fingerprint_u64(&dst[..need]);
        if actual != entry.checksum {
            self.invalidate_corrupt(key);
            return Ok(false);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_nvme_guard_rejects_engram_overlap() {
        let bad = L3DualArenaLayout::compute(
            125_010_355,
            16_777_216, // Partition B Engram!
            None,
            200,
            1280,
            0.75,
            true,
        );
        assert!(bad.is_err());

        let good = L3DualArenaLayout::compute(
            125_010_355,
            L3_MIN_SAFE_RAW_NVME_BASE_LBA,
            None,
            200,
            1280,
            0.75,
            true,
        )
        .unwrap();
        assert_eq!(good.comp_base_lba, L3_MIN_SAFE_RAW_NVME_BASE_LBA);
        assert!(good.win_base_lba >= good.comp_base_lba + (good.comp_capacity as u64) * 200);
        assert!(good.end_lba_exclusive <= 125_010_355 - L3_TAIL_GUARD_LBAS);
        assert!(good.comp_capacity > 200_000);
        assert!(good.win_capacity > 10_000);
    }

    #[test]
    fn file_l3_roundtrip_lru_and_corrupt_detection() {
        let dir = std::env::temp_dir().join(format!("onecat_l3_arena_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("cold_kv.bin");

        let io = FileL3BlockIo::open_or_create(&path, 8, 1000).unwrap();
        let mut arena = L3SlabArena::new(1000, 2, 2);
        let p1 = vec![0x11u8; 2 * L3_LBA_BYTES];
        let p2 = vec![0x22u8; 2 * L3_LBA_BYTES];
        let p3 = vec![0x33u8; 2 * L3_LBA_BYTES];

        arena.write_block(&io, 10, &p1, false).unwrap();
        arena.write_block(&io, 20, &p2, false).unwrap();
        // Touch 10 so 20 becomes LRU victim.
        let mut buf = vec![0u8; 2 * L3_LBA_BYTES];
        assert!(arena.read_block_verified(&io, 10, &mut buf).unwrap());
        assert_eq!(buf, p1);

        // Insert 30 -> evicts 20.
        let e3 = arena.write_block(&io, 30, &p3, false).unwrap();
        assert!(arena.contains(10));
        assert!(!arena.contains(20));
        assert!(arena.contains(30));
        assert_eq!(arena.stats().evictions, 1);

        // Corrupt slot on disk behind arena's back -> read must detect & invalidate.
        let corrupt = vec![0xFFu8; 2 * L3_LBA_BYTES];
        io.write_lbas(e3.lba, 2, &corrupt, false).unwrap();
        assert!(!arena.read_block_verified(&io, 30, &mut buf).unwrap());
        assert!(!arena.contains(30));
        assert_eq!(arena.stats().checksum_mismatches, 1);

        let hashes = chained_prefix_block_hashes(&[1, 2, 3, 4, 5, 6, 7, 8], 4, 42);
        assert_eq!(hashes.len(), 2);
        assert_ne!(hashes[0], hashes[1]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
