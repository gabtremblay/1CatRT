// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 6-token speculative verify capture/replay, C2 rollback, & KV block copy.

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attn;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatMlaDcpInt8AttnDesc,
    OnecatStream, Session,
};

use crate::blocks::require_comm;
use crate::{GraphCaptureDims, StepInput};

use super::types::{
    DSPARK_RING_LEN, DSPARK_VERIFY_K, DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES,
    DSV41_WIN_RING_LEN,
};
use super::{DSV41_SEGMENT_PACK_MAX_BATCH, DeepseekV41Rank, Dsv41SegmentPacker};

impl DeepseekV41Rank {
    fn clear_dspark_ctx_ring_slot(&self, slot: i32, stream: OnecatStream) -> Result<()> {
        let Some(dspark) = &self.dspark else {
            return Ok(());
        };
        if slot < 0 || slot >= self.dummy_state_slot {
            return Ok(());
        }
        let ring_slot_bytes = (DSPARK_RING_LEN as usize) * 512 * 2;
        let off = (slot as usize) * ring_slot_bytes;
        for ring in &dspark.ctx_rings {
            if off + ring_slot_bytes <= ring.len() {
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf_offset(ring, off),
                    0,
                    ring_slot_bytes,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn reset_c2_slots(&self, slots: &[i32], stream: OnecatStream) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        let slot_bytes = 2 * 512 * 4;
        let ring_slot_bytes = (DSV41_WIN_RING_LEN as usize) * 512 * 2;
        for &slot in slots {
            if slot < 0 || slot >= self.dummy_state_slot {
                continue;
            }
            if !self.c2_partial_states.is_empty() {
                let off = (slot as usize) * slot_bytes;
                for buf in &self.c2_partial_states {
                    ops_mem::memset_async(
                        DeviceMutPtr::from_buf_offset(buf, off),
                        0,
                        slot_bytes,
                        stream,
                    )?;
                }
            }
            if self.exl3_bank.is_some() {
                let ring_off = (slot as usize) * ring_slot_bytes;
                for ring in &self.win_ring_caches {
                    if ring_off + ring_slot_bytes <= ring.len() {
                        ops_mem::memset_async(
                            DeviceMutPtr::from_buf_offset(ring, ring_off),
                            0,
                            ring_slot_bytes,
                            stream,
                        )?;
                    }
                }
            }
            self.clear_dspark_ctx_ring_slot(slot, stream)?;
        }
        Ok(())
    }

    /// Async D2D copies of per-layer FP16 144-token Sliding Window Rings and C2 partial
    /// compressor states between active slots `[0..max_batch)` and dedicated prefix snapshot
    /// slots `[prefix_slot_start..total_slots)` (~1.8 us total per snapshot on V100 HBM2).
    pub fn copy_prefix_state_slots(
        &self,
        copies: &[(i32, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let total_slots = (self.prefix_slot_start as usize) + self.num_prefix_slots;
        let ring_slot_bytes = (DSV41_WIN_RING_LEN as usize) * 512 * 2;
        let c2_slot_bytes = 2 * 512 * 4;
        for &(src, dst) in copies {
            if src < 0
                || dst < 0
                || src == dst
                || (src as usize) >= total_slots
                || (dst as usize) >= total_slots
            {
                continue;
            }
            let src_ring_off = (src as usize) * ring_slot_bytes;
            let dst_ring_off = (dst as usize) * ring_slot_bytes;
            for ring in &self.win_ring_caches {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(ring, dst_ring_off),
                    DevicePtr::from_buf_offset(ring, src_ring_off),
                    ring_slot_bytes,
                    stream,
                )?;
            }
            let src_c2_off = (src as usize) * c2_slot_bytes;
            let dst_c2_off = (dst as usize) * c2_slot_bytes;
            for c2 in &self.c2_partial_states {
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(c2, dst_c2_off),
                    DevicePtr::from_buf_offset(c2, src_c2_off),
                    c2_slot_bytes,
                    stream,
                )?;
            }
            // Restoring a prefix snapshot into an active slot starts a new request trajectory;
            // zero stale DSpark-5 draft context ring on Stage 3 so old sessions never leak in.
            if dst < self.dummy_state_slot {
                self.clear_dspark_ctx_ring_slot(dst, stream)?;
            }
        }
        Ok(())
    }

    #[inline]
    pub(super) fn kv_host_bytes_per_block_impl(&self) -> usize {
        self.comp_cache_ratios
            .iter()
            .map(|&r| ((self.block_size / r.max(1)) as usize) * 680)
            .sum()
    }

    #[inline]
    pub(super) fn owns_kv_block_impl(&self, block_id: usize) -> bool {
        let dcp = self.dcp_size.max(1);
        block_id < self.usable_kv_blocks && (block_id % dcp) == self.dcp_rank
    }

    /// Lazily initializes the fused GPU segmented packer for DeepSeek-V4.1's 84 compressed KV
    /// segments and 43 prefix-state segments (plus a 1-slot 5.64 MiB GPU bounce buffer so
    /// `HostStateSlab` demote/promote runs in 1 kernel + 1 contiguous PCIe DMA).
    pub(super) fn init_segment_packer_impl(
        &self,
        sess: &Session,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.segment_packer.get().is_some() || self.comp_cache_ratios.is_empty() {
            return Ok(());
        }
        let mut kv_ptrs: Vec<u64> = Vec::with_capacity(self.comp_cache_ratios.len() * 4);
        let mut kv_bytes: Vec<i32> = Vec::with_capacity(self.comp_cache_ratios.len() * 4);
        let mut kv_offs: Vec<i32> = Vec::with_capacity(self.comp_cache_ratios.len() * 4);
        let mut kv_off = 0usize;
        for (i, &ratio) in self.comp_cache_ratios.iter().enumerate() {
            let comp_bs = (self.block_size / ratio.max(1)) as usize;
            for (buf, bytes) in [
                (&self.comp_kv_i8[i], comp_bs * 512),
                (&self.comp_kv_scales[i], comp_bs * 8 * 4),
                (&self.k_idx_i8[i], comp_bs * 128),
                (&self.k_idx_scales[i], comp_bs * 2 * 4),
            ] {
                if bytes == 0 || !bytes.is_multiple_of(16) || !kv_off.is_multiple_of(16) {
                    return Ok(());
                }
                kv_ptrs.push(DevicePtr::from_buf(buf).as_u64());
                kv_bytes.push(bytes as i32);
                kv_offs.push(kv_off as i32);
                kv_off = kv_off.saturating_add(bytes);
            }
        }
        if kv_ptrs.is_empty() || !kv_off.is_multiple_of(16) {
            return Ok(());
        }

        let ring_slot_bytes = (DSV41_WIN_RING_LEN as usize) * 512 * 2;
        let c2_slot_bytes = 2 * 512 * 4;
        let mut st_ptrs: Vec<u64> =
            Vec::with_capacity(self.win_ring_caches.len() + self.c2_partial_states.len());
        let mut st_bytes: Vec<i32> = Vec::with_capacity(st_ptrs.capacity());
        let mut st_offs: Vec<i32> = Vec::with_capacity(st_ptrs.capacity());
        let mut st_off = 0usize;
        for ring in &self.win_ring_caches {
            st_ptrs.push(DevicePtr::from_buf(ring).as_u64());
            st_bytes.push(ring_slot_bytes as i32);
            st_offs.push(st_off as i32);
            st_off = st_off.saturating_add(ring_slot_bytes);
        }
        for c2 in &self.c2_partial_states {
            st_ptrs.push(DevicePtr::from_buf(c2).as_u64());
            st_bytes.push(c2_slot_bytes as i32);
            st_offs.push(st_off as i32);
            st_off = st_off.saturating_add(c2_slot_bytes);
        }

        let d_kv_seg_ptrs = sess.alloc_buffer(kv_ptrs.len() * 8)?;
        let d_kv_seg_bytes = sess.alloc_buffer(kv_bytes.len() * 4)?;
        let d_kv_seg_offsets = sess.alloc_buffer(kv_offs.len() * 4)?;
        d_kv_seg_ptrs.copy_from_host_slice(&kv_ptrs, stream)?;
        d_kv_seg_bytes.copy_from_host_slice(&kv_bytes, stream)?;
        d_kv_seg_offsets.copy_from_host_slice(&kv_offs, stream)?;
        let d_kv_item_ids = sess.alloc_zeroed(DSV41_SEGMENT_PACK_MAX_BATCH * 4, stream)?;

        let (
            d_state_seg_ptrs,
            d_state_seg_bytes,
            d_state_seg_offsets,
            d_state_item_ids,
            d_state_bounce,
        ) = if !st_ptrs.is_empty() && st_off.is_multiple_of(16) {
            let ptrs_buf = sess.alloc_buffer(st_ptrs.len() * 8)?;
            let bytes_buf = sess.alloc_buffer(st_bytes.len() * 4)?;
            let offs_buf = sess.alloc_buffer(st_offs.len() * 4)?;
            ptrs_buf.copy_from_host_slice(&st_ptrs, stream)?;
            bytes_buf.copy_from_host_slice(&st_bytes, stream)?;
            offs_buf.copy_from_host_slice(&st_offs, stream)?;
            let ids_buf = sess.alloc_zeroed(4, stream)?;
            let bounce = sess.alloc_buffer(st_off).ok();
            (ptrs_buf, bytes_buf, offs_buf, ids_buf, bounce)
        } else {
            (
                sess.alloc_zeroed(8, stream)?,
                sess.alloc_zeroed(4, stream)?,
                sess.alloc_zeroed(4, stream)?,
                sess.alloc_zeroed(4, stream)?,
                None,
            )
        };

        let _ = self.segment_packer.set(Dsv41SegmentPacker {
            max_kv_batch: DSV41_SEGMENT_PACK_MAX_BATCH,
            kv_block_bytes: kv_off,
            num_kv_segments: kv_ptrs.len(),
            d_kv_seg_ptrs,
            d_kv_seg_bytes,
            d_kv_seg_offsets,
            d_kv_item_ids,
            state_slot_bytes: st_off,
            num_state_segments: st_ptrs.len(),
            d_state_seg_ptrs,
            d_state_seg_bytes,
            d_state_seg_offsets,
            d_state_item_ids,
            d_state_bounce,
        });
        Ok(())
    }

    #[inline]
    pub(super) fn has_segment_packer_impl(&self) -> bool {
        self.segment_packer.get().is_some()
    }

    pub(super) fn pack_kv_blocks_to_gpu_async_impl(
        &self,
        block_ids: &[usize],
        dst_gpu: DeviceMutPtr,
        item_stride: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if block_ids.is_empty() {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let packer = self
            .segment_packer
            .get()
            .ok_or_else(|| anyhow::anyhow!("DeepseekV41Rank segment_packer not initialized"))?;
        if dst_gpu.is_null()
            || item_stride < packer.kv_block_bytes
            || !item_stride.is_multiple_of(16)
        {
            bail!(
                "DeepseekV41Rank::pack_kv_blocks_to_gpu_async: invalid dst_gpu or item_stride {item_stride}"
            );
        }
        let dcp = self.dcp_size.max(1);
        let mut phys_ids = [0i32; DSV41_SEGMENT_PACK_MAX_BATCH];
        let mut processed = 0usize;
        for chunk in block_ids.chunks(packer.max_kv_batch) {
            let n = chunk.len();
            for (i, &bid) in chunk.iter().enumerate() {
                if !self.owns_kv_block_impl(bid) {
                    bail!("DeepseekV41Rank::pack_kv_blocks_to_gpu_async: unowned block_id {bid}");
                }
                phys_ids[i] = (bid / dcp) as i32;
            }
            packer
                .d_kv_item_ids
                .copy_from_host_slice(&phys_ids[..n], dma_stream)?;
            ops_attn::tiered_kv_pack_segments_gather(
                DevicePtr::from_buf(&packer.d_kv_seg_ptrs),
                DevicePtr::from_buf(&packer.d_kv_seg_bytes),
                DevicePtr::from_buf(&packer.d_kv_seg_offsets),
                DevicePtr::from_buf(&packer.d_kv_item_ids),
                dst_gpu.byte_add(processed * item_stride),
                n as i32,
                packer.num_kv_segments as i32,
                item_stride as i32,
                dma_stream,
            )?;
            processed += n;
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(processed * packer.kv_block_bytes)
    }

    pub(super) fn unpack_kv_blocks_from_gpu_async_impl(
        &self,
        src_gpu: DevicePtr,
        block_ids: &[usize],
        item_stride: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if block_ids.is_empty() {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let packer = self
            .segment_packer
            .get()
            .ok_or_else(|| anyhow::anyhow!("DeepseekV41Rank segment_packer not initialized"))?;
        if src_gpu.is_null()
            || item_stride < packer.kv_block_bytes
            || !item_stride.is_multiple_of(16)
        {
            bail!(
                "DeepseekV41Rank::unpack_kv_blocks_from_gpu_async: invalid src_gpu or item_stride {item_stride}"
            );
        }
        let dcp = self.dcp_size.max(1);
        let mut phys_ids = [0i32; DSV41_SEGMENT_PACK_MAX_BATCH];
        let mut processed = 0usize;
        for chunk in block_ids.chunks(packer.max_kv_batch) {
            let n = chunk.len();
            for (i, &bid) in chunk.iter().enumerate() {
                if !self.owns_kv_block_impl(bid) {
                    bail!(
                        "DeepseekV41Rank::unpack_kv_blocks_from_gpu_async: unowned block_id {bid}"
                    );
                }
                phys_ids[i] = (bid / dcp) as i32;
            }
            packer
                .d_kv_item_ids
                .copy_from_host_slice(&phys_ids[..n], dma_stream)?;
            ops_attn::tiered_kv_pack_segments_scatter(
                DevicePtr::from_buf(&packer.d_kv_seg_ptrs),
                DevicePtr::from_buf(&packer.d_kv_seg_bytes),
                DevicePtr::from_buf(&packer.d_kv_seg_offsets),
                DevicePtr::from_buf(&packer.d_kv_item_ids),
                src_gpu.byte_add(processed * item_stride),
                n as i32,
                packer.num_kv_segments as i32,
                item_stride as i32,
                dma_stream,
            )?;
            processed += n;
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(processed * packer.kv_block_bytes)
    }

    pub(super) fn pack_prefix_state_slot_to_gpu_async_impl(
        &self,
        slot: usize,
        dst_gpu: DeviceMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let total_bytes = self.prefix_state_host_bytes_per_slot();
        if total_bytes == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let packer = self
            .segment_packer
            .get()
            .ok_or_else(|| anyhow::anyhow!("DeepseekV41Rank segment_packer not initialized"))?;
        let total_slots = (self.prefix_slot_start as usize) + self.num_prefix_slots;
        if slot >= total_slots || dst_gpu.is_null() || packer.num_state_segments == 0 {
            bail!(
                "DeepseekV41Rank::pack_prefix_state_slot_to_gpu_async: invalid slot {slot}/{total_slots}"
            );
        }
        let slot_id = [slot as i32];
        packer
            .d_state_item_ids
            .copy_from_host_slice(&slot_id, dma_stream)?;
        ops_attn::tiered_kv_pack_segments_gather(
            DevicePtr::from_buf(&packer.d_state_seg_ptrs),
            DevicePtr::from_buf(&packer.d_state_seg_bytes),
            DevicePtr::from_buf(&packer.d_state_seg_offsets),
            DevicePtr::from_buf(&packer.d_state_item_ids),
            dst_gpu,
            1,
            packer.num_state_segments as i32,
            packer.state_slot_bytes as i32,
            dma_stream,
        )?;
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(packer.state_slot_bytes)
    }

    pub(super) fn unpack_prefix_state_slot_from_gpu_async_impl(
        &self,
        src_gpu: DevicePtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let total_bytes = self.prefix_state_host_bytes_per_slot();
        if total_bytes == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let packer = self
            .segment_packer
            .get()
            .ok_or_else(|| anyhow::anyhow!("DeepseekV41Rank segment_packer not initialized"))?;
        let total_slots = (self.prefix_slot_start as usize) + self.num_prefix_slots;
        if slot >= total_slots || src_gpu.is_null() || packer.num_state_segments == 0 {
            bail!(
                "DeepseekV41Rank::unpack_prefix_state_slot_from_gpu_async: invalid slot {slot}/{total_slots}"
            );
        }
        let slot_id = [slot as i32];
        packer
            .d_state_item_ids
            .copy_from_host_slice(&slot_id, dma_stream)?;
        ops_attn::tiered_kv_pack_segments_scatter(
            DevicePtr::from_buf(&packer.d_state_seg_ptrs),
            DevicePtr::from_buf(&packer.d_state_seg_bytes),
            DevicePtr::from_buf(&packer.d_state_seg_offsets),
            DevicePtr::from_buf(&packer.d_state_item_ids),
            src_gpu,
            1,
            packer.num_state_segments as i32,
            packer.state_slot_bytes as i32,
            dma_stream,
        )?;
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(packer.state_slot_bytes)
    }

    pub(super) fn evict_kv_block_to_host_async_impl(
        &self,
        block_id: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if self.comp_cache_ratios.is_empty() || !self.owns_kv_block_impl(block_id) {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        if dst_host_buf.is_null() {
            bail!("DeepseekV41Rank::evict_kv_block_to_host_async: null dst_host_buf");
        }
        let phys = block_id / self.dcp_size.max(1);
        let mut off = 0usize;
        for (i, &ratio) in self.comp_cache_ratios.iter().enumerate() {
            let comp_bs = (self.block_size / ratio.max(1)) as usize;
            for (buf, bytes) in [
                (&self.comp_kv_i8[i], comp_bs * 512),
                (&self.comp_kv_scales[i], comp_bs * 8 * 4),
                (&self.k_idx_i8[i], comp_bs * 128),
                (&self.k_idx_scales[i], comp_bs * 2 * 4),
            ] {
                ops_mem::memcpy_d2h_host_async(
                    dst_host_buf.byte_add(off),
                    DevicePtr::from_buf_offset(buf, phys * bytes),
                    bytes,
                    dma_stream,
                )?;
                off = off.saturating_add(bytes);
            }
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(off)
    }

    pub(super) fn prefetch_kv_block_from_host_async_impl(
        &self,
        src_host_buf: HostPtr,
        block_id: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        if self.comp_cache_ratios.is_empty() || !self.owns_kv_block_impl(block_id) {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        if src_host_buf.is_null() {
            bail!("DeepseekV41Rank::prefetch_kv_block_from_host_async: null src_host_buf");
        }
        let phys = block_id / self.dcp_size.max(1);
        let mut off = 0usize;
        for (i, &ratio) in self.comp_cache_ratios.iter().enumerate() {
            let comp_bs = (self.block_size / ratio.max(1)) as usize;
            for (buf, bytes) in [
                (&self.comp_kv_i8[i], comp_bs * 512),
                (&self.comp_kv_scales[i], comp_bs * 8 * 4),
                (&self.k_idx_i8[i], comp_bs * 128),
                (&self.k_idx_scales[i], comp_bs * 2 * 4),
            ] {
                ops_mem::memcpy_h2d_host_async(
                    DeviceMutPtr::from_buf_offset(buf, phys * bytes),
                    src_host_buf.byte_add(off),
                    bytes,
                    dma_stream,
                )?;
                off = off.saturating_add(bytes);
            }
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(off)
    }

    #[inline]
    pub(super) fn prefix_state_host_bytes_per_slot(&self) -> usize {
        let ring_slot_bytes = (DSV41_WIN_RING_LEN as usize) * 512 * 2;
        let c2_slot_bytes = 2 * 512 * 4;
        self.win_ring_caches
            .len()
            .saturating_mul(ring_slot_bytes)
            .saturating_add(self.c2_partial_states.len().saturating_mul(c2_slot_bytes))
    }

    pub(super) fn evict_prefix_state_slot_to_host_async(
        &self,
        slot: usize,
        dst_host_buf: HostMutPtr,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let total_bytes = self.prefix_state_host_bytes_per_slot();
        if total_bytes == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let total_slots = (self.prefix_slot_start as usize) + self.num_prefix_slots;
        if slot >= total_slots || dst_host_buf.is_null() {
            bail!(
                "DeepseekV41Rank::evict_prefix_state_slot_to_host_async: invalid slot {slot}/{total_slots}"
            );
        }
        if let Some(packer) = self.segment_packer.get()
            && let Some(d_bounce) = &packer.d_state_bounce
            && packer.num_state_segments > 0
            && packer.state_slot_bytes == total_bytes
        {
            let slot_id = [slot as i32];
            packer
                .d_state_item_ids
                .copy_from_host_slice(&slot_id, dma_stream)?;
            ops_attn::tiered_kv_pack_segments_gather(
                DevicePtr::from_buf(&packer.d_state_seg_ptrs),
                DevicePtr::from_buf(&packer.d_state_seg_bytes),
                DevicePtr::from_buf(&packer.d_state_seg_offsets),
                DevicePtr::from_buf(&packer.d_state_item_ids),
                DeviceMutPtr::from_buf(d_bounce),
                1,
                packer.num_state_segments as i32,
                total_bytes as i32,
                dma_stream,
            )?;
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf,
                DevicePtr::from_buf(d_bounce),
                total_bytes,
                dma_stream,
            )?;
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(total_bytes);
        }
        let ring_slot_bytes = (DSV41_WIN_RING_LEN as usize) * 512 * 2;
        let c2_slot_bytes = 2 * 512 * 4;
        let mut off = 0usize;
        for ring in &self.win_ring_caches {
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(off),
                DevicePtr::from_buf_offset(ring, slot * ring_slot_bytes),
                ring_slot_bytes,
                dma_stream,
            )?;
            off = off.saturating_add(ring_slot_bytes);
        }
        for c2 in &self.c2_partial_states {
            ops_mem::memcpy_d2h_host_async(
                dst_host_buf.byte_add(off),
                DevicePtr::from_buf_offset(c2, slot * c2_slot_bytes),
                c2_slot_bytes,
                dma_stream,
            )?;
            off = off.saturating_add(c2_slot_bytes);
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(off)
    }

    pub(super) fn prefetch_prefix_state_slot_from_host_async(
        &self,
        src_host_buf: HostPtr,
        slot: usize,
        dma_stream: OnecatStream,
        done_event: &Event,
    ) -> Result<usize> {
        let total_bytes = self.prefix_state_host_bytes_per_slot();
        if total_bytes == 0 {
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(0);
        }
        let total_slots = (self.prefix_slot_start as usize) + self.num_prefix_slots;
        if slot >= total_slots || src_host_buf.is_null() {
            bail!(
                "DeepseekV41Rank::prefetch_prefix_state_slot_from_host_async: invalid slot {slot}/{total_slots}"
            );
        }
        if let Some(packer) = self.segment_packer.get()
            && let Some(d_bounce) = &packer.d_state_bounce
            && packer.num_state_segments > 0
            && packer.state_slot_bytes == total_bytes
        {
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf(d_bounce),
                src_host_buf,
                total_bytes,
                dma_stream,
            )?;
            let slot_id = [slot as i32];
            packer
                .d_state_item_ids
                .copy_from_host_slice(&slot_id, dma_stream)?;
            ops_attn::tiered_kv_pack_segments_scatter(
                DevicePtr::from_buf(&packer.d_state_seg_ptrs),
                DevicePtr::from_buf(&packer.d_state_seg_bytes),
                DevicePtr::from_buf(&packer.d_state_seg_offsets),
                DevicePtr::from_buf(&packer.d_state_item_ids),
                DevicePtr::from_buf(d_bounce),
                1,
                packer.num_state_segments as i32,
                total_bytes as i32,
                dma_stream,
            )?;
            ops_mem::event_record(done_event, dma_stream)?;
            return Ok(total_bytes);
        }
        let ring_slot_bytes = (DSV41_WIN_RING_LEN as usize) * 512 * 2;
        let c2_slot_bytes = 2 * 512 * 4;
        let mut off = 0usize;
        for ring in &self.win_ring_caches {
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(ring, slot * ring_slot_bytes),
                src_host_buf.byte_add(off),
                ring_slot_bytes,
                dma_stream,
            )?;
            off = off.saturating_add(ring_slot_bytes);
        }
        for c2 in &self.c2_partial_states {
            ops_mem::memcpy_h2d_host_async(
                DeviceMutPtr::from_buf_offset(c2, slot * c2_slot_bytes),
                src_host_buf.byte_add(off),
                c2_slot_bytes,
                dma_stream,
            )?;
            off = off.saturating_add(c2_slot_bytes);
        }
        ops_mem::event_record(done_event, dma_stream)?;
        Ok(off)
    }

    pub(super) fn warmup_dcp_p2p(
        &self,
        sess: &Session,
        dcp_comm: &Comm,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mla::attn_mla_ring_prep_dcp_ag_fp16(
            dcp_comm,
            &onecat_ops::OnecatMlaRingPrepDesc {
                num_tokens: 0,
                ..Default::default()
            },
            DeviceMutPtr::null(),
            stream,
        )?;
        ops_mla::attn_mla_dcp_int8_ll_fused(
            sess,
            dcp_comm,
            &OnecatMlaDcpInt8AttnDesc {
                num_tokens: 0,
                ..Default::default()
            },
            &onecat_ops::OnecatMlaDcpCombineDesc {
                num_tokens: 0,
                ..Default::default()
            },
            DeviceMutPtr::null(),
            false,
            stream,
        )?;
        if dcp_comm.has_nvlink_p2p() || dcp_comm.has_all_p2p() {
            for out_ptr in [
                self.d_dcp_o_lse_recv.as_mut_ptr(),
                self.d_workspace.as_mut_ptr(),
            ] {
                if !out_ptr.is_null() {
                    ops_mla::attn_mla_dcp_int8_p2p(
                        sess,
                        dcp_comm,
                        &OnecatMlaDcpInt8AttnDesc {
                            q_fp16: self.d_q_full.as_ptr(),
                            out_local_fp16: out_ptr,
                            num_tokens: 0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Prepares fixed-shape `(batch_size, batch_size * verify_k)` dummy metadata for capturing
    /// a 6-token speculative verify CUDA Graph across all 4 PP stages.
    pub fn prepare_verify_capture(
        &mut self,
        _sess: &Session,
        batch_size: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let total_toks = batch_size * verify_k;
        let dims = self.step_io.prepare_verify_graph_capture(
            batch_size,
            verify_k,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        for channel in &self.engram_channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&channel.raw),
                0,
                total_toks * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                stream,
            )?;
        }
        self.verify_save_c2 = true;
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = total_toks as i32;
            dspark.aux_capture_direct = true;
        }
        Ok(dims)
    }

    pub fn end_verify_capture(&mut self) {
        self.verify_save_c2 = false;
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = 0;
            dspark.aux_capture_direct = false;
        }
    }

    /// Uploads `actual_b * verify_k` verify tokens padded to `batch_bucket * verify_k` for
    /// 6-token CUDA Graph verify replay (including Engram rows with pre-verify history snapshot!).
    pub fn prepare_verify_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        batch_bucket: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_verify_replay_impl(input, batch_bucket, verify_k, false, stream)
    }

    /// Same as `prepare_verify_replay`, launching Engram local/IB-peer fetch asynchronously so PP
    /// stages overlap Engram fetch with `step_io` H2D and upstream IB recv; caller MUST invoke
    /// `finish_engram_upload(stream)` right before `graph_cache.launch`.
    pub fn prepare_verify_replay_async_engram(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        batch_bucket: usize,
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_verify_replay_impl(input, batch_bucket, verify_k, true, stream)
    }

    fn prepare_verify_replay_impl(
        &mut self,
        input: &StepInput,
        batch_bucket: usize,
        verify_k: usize,
        async_engram: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let total_toks = batch_bucket * verify_k;
        self.step_image_runs.clear();
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, total_toks, async_engram, stream)?;
        self.step_io.prepare_verify_step_replay(
            input,
            batch_bucket,
            verify_k,
            self.dummy_kv_block,
            self.dummy_state_slot,
            stream,
        )
    }

    /// Snapshots per-batch C2 verify history (`c2_verify_hists[0..vb*verify_k]`) into per-slot
    /// history (`c2_slot_hists[slot * DSPARK_VERIFY_K ..]`) right after verify forward so concurrent
    /// pipelined PP4 micro-batches never overwrite each other's rollback state, even when `verify_k`
    /// varies dynamically across rounds (`#1690` adaptive widths).
    pub fn snapshot_verify_c2_by_slot(
        &self,
        state_slots: &[i32],
        verify_k: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.c2_slot_hists.is_empty() || state_slots.is_empty() || verify_k == 0 {
            return Ok(());
        }
        let max_slot = self.dummy_state_slot as usize;
        let state_bytes = 2 * 512 * 4;
        let copy_bytes = verify_k.min(DSPARK_VERIFY_K) * state_bytes;
        let src_stride_bytes = verify_k * state_bytes;
        let dst_stride_bytes = DSPARK_VERIFY_K * state_bytes;
        for c2_idx in 0..self.c2_slot_hists.len() {
            let src_buf = &self.c2_verify_hists[c2_idx];
            let dst_buf = &self.c2_slot_hists[c2_idx];
            for (s, &slot) in state_slots.iter().enumerate() {
                if slot < 0 || (slot as usize) > max_slot {
                    continue;
                }
                let src_off = s * src_stride_bytes;
                let dst_off = (slot as usize) * dst_stride_bytes;
                if src_off + copy_bytes <= src_buf.len() && dst_off + copy_bytes <= dst_buf.len() {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(dst_buf, dst_off),
                        DevicePtr::from_buf_offset(src_buf, src_off),
                        copy_bytes,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Commits exact post-verify C2 partial compressor states and Engram 3-token histories
    /// after `accept_idx[s] in 0..verify_k` (`accept_len = accept_idx + 1`) tokens were accepted.
    pub fn commit_verify_accept(
        &mut self,
        state_slots: &[i32],
        accept_idx: &[i32],
        verify_k: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = state_slots.len().min(accept_idx.len());
        if n == 0 || verify_k <= 0 {
            return Ok(());
        }
        if !self.c2_partial_states.is_empty() {
            let max_slot = self.dummy_state_slot as usize;
            let max_acc = (verify_k as usize).min(DSPARK_VERIFY_K);
            let state_bytes = 2 * 512 * 4;
            for c2_idx in 0..self.c2_partial_states.len() {
                let hist_buf = &self.c2_slot_hists[c2_idx];
                let ps_buf = &self.c2_partial_states[c2_idx];
                for i in 0..n {
                    let slot = state_slots[i];
                    let acc = accept_idx[i];
                    if slot < 0
                        || (slot as usize) > max_slot
                        || acc < 0
                        || (acc as usize) >= max_acc
                    {
                        continue;
                    }
                    let src_off =
                        ((slot as usize) * DSPARK_VERIFY_K + (acc as usize)) * state_bytes;
                    let dst_off = (slot as usize) * state_bytes;
                    if src_off + state_bytes <= hist_buf.len()
                        && dst_off + state_bytes <= ps_buf.len()
                    {
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(ps_buf, dst_off),
                            DevicePtr::from_buf_offset(hist_buf, src_off),
                            state_bytes,
                            stream,
                        )?;
                    }
                }
            }
        }
        // Deduplicated across all TP ranks by monotonic commit_seq inside `SharedEngramHost`.
        if !self.engram_channels.is_empty() {
            let acc_lens: Vec<usize> = accept_idx[..n]
                .iter()
                .map(|&a| (a.max(0) as usize) + 1)
                .collect();
            for channel in &self.engram_channels {
                channel
                    .host
                    .commit_verify_accept(self.rank, &state_slots[..n], &acc_lens);
            }
        }
        Ok(())
    }

    /// Copies physical INT8 compressed latent & indexer-K KV blocks (`src_blocks[i] -> dst_blocks[i]`)
    /// across all KV caches on this stage (used when speculative verify crosses a 16-token page
    /// boundary into a reserved staging block before scheduler allocation).
    /// Same-DCP-rank pairs run via local `kv_block_copy_bytes`; rare cross-DCP-rank pairs (under
    /// heavy pool fragmentation) transfer losslessly over NVLink P2P `broadcast` via `d_workspace`.
    pub fn copy_kv_blocks(
        &mut self,
        comm: Option<&Comm>,
        src_blocks: &[i32],
        dst_blocks: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let n = src_blocks.len().min(dst_blocks.len());
        if n == 0 || self.comp_cache_ratios.is_empty() {
            return Ok(());
        }
        let dcp = self.dcp_size.max(1);
        let mut same_src = Vec::with_capacity(n);
        let mut same_dst = Vec::with_capacity(n);
        let mut cross_pairs = Vec::new();
        for i in 0..n {
            let s = src_blocks[i];
            let d = dst_blocks[i];
            if s < 0 || d < 0 || s == d {
                continue;
            }
            if dcp == 1
                || s == self.dummy_kv_block
                || d == self.dummy_kv_block
                || ((s as usize) % dcp) == ((d as usize) % dcp)
            {
                same_src.push(s);
                same_dst.push(d);
            } else {
                cross_pairs.push((s, d));
            }
        }

        let max_pairs = (self.d_kv_copy_src.len() / std::mem::size_of::<i32>())
            .min(self.d_kv_copy_dst.len() / std::mem::size_of::<i32>())
            .min(self.h_kv_copy_src.len())
            .min(self.h_kv_copy_dst.len());
        if !same_src.is_empty() && max_pairs > 0 {
            let mut off = 0usize;
            while off < same_src.len() {
                if off > 0 {
                    ops_mem::stream_sync(stream)?;
                }
                let chunk = (same_src.len() - off).min(max_pairs);
                self.h_kv_copy_src[..chunk].copy_from_slice(&same_src[off..off + chunk]);
                self.h_kv_copy_dst[..chunk].copy_from_slice(&same_dst[off..off + chunk]);
                self.d_kv_copy_src
                    .copy_from_host_slice(&self.h_kv_copy_src[..chunk], stream)?;
                self.d_kv_copy_dst
                    .copy_from_host_slice(&self.h_kv_copy_dst[..chunk], stream)?;
                let dcp_i32 = dcp as i32;
                let rank_i32 = self.dcp_rank as i32;
                for (i, &ratio) in self.comp_cache_ratios.iter().enumerate() {
                    let comp_bs = self.block_size / ratio.max(1);
                    let copy_buf = |cache_bytes: DeviceMutPtr, bytes_per_block: i32| {
                        ops_mla::kv_block_copy_bytes(
                            &ops_mla::KvBlockCopyBytesArgs {
                                cache_bytes,
                                src_vblocks: DevicePtr::from_buf(&self.d_kv_copy_src),
                                dst_vblocks: DevicePtr::from_buf(&self.d_kv_copy_dst),
                                num_pairs: chunk as i32,
                                bytes_per_block,
                                dcp_size: dcp_i32,
                                dcp_rank: rank_i32,
                                virtual_dummy_block: self.dummy_kv_block,
                                phys_dummy_block: self.phys_dummy_kv_block,
                            },
                            stream,
                        )
                    };
                    copy_buf(DeviceMutPtr::from_buf(&self.comp_kv_i8[i]), comp_bs * 512)?;
                    copy_buf(
                        DeviceMutPtr::from_buf(&self.comp_kv_scales[i]),
                        comp_bs * 8 * 4,
                    )?;
                    copy_buf(DeviceMutPtr::from_buf(&self.k_idx_i8[i]), comp_bs * 128)?;
                    copy_buf(
                        DeviceMutPtr::from_buf(&self.k_idx_scales[i]),
                        comp_bs * 2 * 4,
                    )?;
                }
                off += chunk;
            }
        }

        if !cross_pairs.is_empty() {
            let tp_comm = require_comm(
                self.dcp_comm.as_ref().or(comm),
                "DCP cross-rank KV block copy",
            )?;
            let ws_mut = DeviceMutPtr::from_buf(&self.d_workspace);
            let ws_ptr = DevicePtr::from_buf(&self.d_workspace);
            for (svb, dvb) in cross_pairs {
                let src_rank = (svb as usize) % dcp;
                let dst_rank = (dvb as usize) % dcp;
                let src_pb = (svb as usize) / dcp;
                let dst_pb = (dvb as usize) / dcp;
                for (i, &ratio) in self.comp_cache_ratios.iter().enumerate() {
                    let comp_bs = (self.block_size / ratio.max(1)) as usize;
                    let b_kv = comp_bs * 512;
                    let b_kvs = comp_bs * 8 * 4;
                    let b_ik = comp_bs * 128;
                    let b_iks = comp_bs * 2 * 4;
                    let total_b = b_kv + b_kvs + b_ik + b_iks;
                    if self.dcp_rank == src_rank {
                        let mut o = 0usize;
                        ops_mem::memcpy_d2d_async(
                            ws_mut.byte_add(o),
                            DevicePtr::from_buf_offset(&self.comp_kv_i8[i], src_pb * b_kv),
                            b_kv,
                            stream,
                        )?;
                        o += b_kv;
                        ops_mem::memcpy_d2d_async(
                            ws_mut.byte_add(o),
                            DevicePtr::from_buf_offset(&self.comp_kv_scales[i], src_pb * b_kvs),
                            b_kvs,
                            stream,
                        )?;
                        o += b_kvs;
                        ops_mem::memcpy_d2d_async(
                            ws_mut.byte_add(o),
                            DevicePtr::from_buf_offset(&self.k_idx_i8[i], src_pb * b_ik),
                            b_ik,
                            stream,
                        )?;
                        o += b_ik;
                        ops_mem::memcpy_d2d_async(
                            ws_mut.byte_add(o),
                            DevicePtr::from_buf_offset(&self.k_idx_scales[i], src_pb * b_iks),
                            b_iks,
                            stream,
                        )?;
                    }
                    ops_comm::broadcast(tp_comm, ws_mut, total_b, src_rank as i32, stream)?;
                    if self.dcp_rank == dst_rank {
                        let mut o = 0usize;
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(&self.comp_kv_i8[i], dst_pb * b_kv),
                            ws_ptr.byte_add(o),
                            b_kv,
                            stream,
                        )?;
                        o += b_kv;
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(&self.comp_kv_scales[i], dst_pb * b_kvs),
                            ws_ptr.byte_add(o),
                            b_kvs,
                            stream,
                        )?;
                        o += b_kvs;
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(&self.k_idx_i8[i], dst_pb * b_ik),
                            ws_ptr.byte_add(o),
                            b_ik,
                            stream,
                        )?;
                        o += b_ik;
                        ops_mem::memcpy_d2d_async(
                            DeviceMutPtr::from_buf_offset(&self.k_idx_scales[i], dst_pb * b_iks),
                            ws_ptr.byte_add(o),
                            b_iks,
                            stream,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Sets `verify_save_c2` flag (used for eager verify steps outside CUDA Graphs).
    pub fn set_verify_save_c2(&mut self, enabled: bool) {
        self.verify_save_c2 = enabled;
    }
}
