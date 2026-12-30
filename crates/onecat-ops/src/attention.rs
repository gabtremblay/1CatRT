// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.0.0 — Safe wrappers for RoPE, KV-write, Paged Attention, QSA Sparse/Dense, and Spec GQA.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatDcpLseCombineDesc, OnecatDcpPagedLseDesc, OnecatDcpSlotMapDesc,
    OnecatKvClipNormWriteDesc, OnecatKvCodec, OnecatPagedAttnDesc, OnecatQkNormMropeKvDesc,
    OnecatQkNormRopeKvDesc, OnecatQrClipScaleDesc, OnecatQsaDenseDecodeDesc,
    OnecatQsaFusedPrepDesc, OnecatQsaPreIndexDesc, OnecatQsaScorerDesc, OnecatQsaShardSelectDesc,
    OnecatQsaSparseAttnDesc, OnecatQsaTopkPagesDesc, OnecatRelPagedAttnDesc,
    OnecatSegmentedPackDesc, OnecatSpecCtxKvWriteDesc, OnecatSpecPagedGqaDesc, OnecatStream,
    OnecatTieredKvLayerDesc, OnecatTieredKvPackDesc, OnecatTieredKvResolveDesc,
    OnecatTieredKvWriteDesc,
};
use onecat_sys::{Session, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

pub use crate::mla::*;
pub use onecat_sys::ffi::OnecatDcpTokenSparseMqaDesc;

// ============================================================================
// RoPE, QK-Norm+KV-Write, and Paged Attention
// ============================================================================

#[inline]
pub fn rope_init_fp64_cache(
    cos_sin_cache_fp32: DeviceMutPtr,
    max_position: i32,
    rotary_dim: i32,
    rope_theta: f64,
    yarn_factor: f64,
    stream: OnecatStream,
) -> Result<()> {
    rope_init_fp64_cache_ex(
        cos_sin_cache_fp32,
        max_position,
        rotary_dim,
        rope_theta,
        yarn_factor,
        0,
        stream,
    )
}

#[inline]
pub fn rope_init_fp64_cache_ex(
    cos_sin_cache_fp32: DeviceMutPtr,
    max_position: i32,
    rotary_dim: i32,
    rope_theta: f64,
    yarn_factor: f64,
    yarn_original_max_position: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_rope_init_fp64_cache_ex(
            cos_sin_cache_fp32.as_mut_ptr(),
            max_position,
            rotary_dim,
            rope_theta,
            yarn_factor,
            yarn_original_max_position,
            stream,
        )
    })?;
    Ok(())
}

/// The arguments of `rope_init_fp64_cache_ex` that say which table it writes.
#[derive(Debug, Copy, Clone)]
pub struct RopeFp64Table {
    pub max_position: i32,
    pub rotary_dim: i32,
    pub rope_theta: f64,
    pub yarn_factor: f64,
    pub yarn_original_max_position: i32,
}

/// Fills `rows_fp32` (`[num_rows, rotary_dim]` FP32) with the cos/sin rows of `positions`
/// (`[num_rows]` i32 on the device): row `r` is, bit for bit, row `positions[r]` of `table` as
/// `rope_init_fp64_cache_ex` writes it.
#[inline]
pub fn rope_fill_fp64_rows(
    rows_fp32: DeviceMutPtr,
    positions: DevicePtr,
    num_rows: i32,
    table: &RopeFp64Table,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_rope_fill_fp64_rows(
            rows_fp32.as_mut_ptr(),
            positions.as_typed_ptr::<i32>(),
            num_rows,
            table.max_position,
            table.rotary_dim,
            table.rope_theta,
            table.yarn_factor,
            table.yarn_original_max_position,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qk_norm_rope_kv_write(desc: &OnecatQkNormRopeKvDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_qk_norm_rope_kv_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qk_norm_mrope_kv_write(desc: &OnecatQkNormMropeKvDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qk_norm_mrope_kv_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn paged_attention(
    sess: &Session,
    desc: &OnecatPagedAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_paged_attention(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn paged_attention_gated_fp16(
    sess: &Session,
    desc: &OnecatPagedAttnDesc,
    gate: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_paged_attention_gated_fp16(sess.raw(), desc, gate.as_ptr(), stream)
    })?;
    Ok(())
}

// ============================================================================
// QSA Indexer & Sparse / Dense Attention
// ============================================================================

#[inline]
pub fn qsa_index_score(
    sess: &Session,
    desc: &OnecatQsaScorerDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_index_score(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_index_score_gated(
    sess: &Session,
    desc: &OnecatQsaScorerDesc,
    min_sparse_cblocks: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_index_score_gated(sess.raw(), desc, min_sparse_cblocks, stream)
    })?;
    Ok(())
}

#[inline]
pub fn qsa_index_score_sharded(
    sess: &Session,
    desc: &OnecatQsaScorerDesc,
    min_sparse_cblocks: i32,
    shard_rank: i32,
    shard_count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_index_score_sharded(
            sess.raw(),
            desc,
            min_sparse_cblocks,
            shard_rank,
            shard_count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qsa_sparse_attention(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_sparse_attention(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_sparse_decode_gated(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    q_gate: DevicePtr,
    min_sparse_kv_len: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_sparse_decode_gated(
            sess.raw(),
            desc,
            q_gate.as_ptr(),
            min_sparse_kv_len,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qsa_sparse_prefill_union_d256_fp16(
    sess: &Session,
    desc: &OnecatQsaSparseAttnDesc,
    q_gate: DevicePtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_sparse_prefill_union_d256_fp16(sess.raw(), desc, q_gate.as_ptr(), stream)
    })?;
    Ok(())
}

#[inline]
pub fn qsa_dense_decode_g4_m8_fp16(
    desc: &OnecatQsaDenseDecodeDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_dense_decode_g4_m8_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_qsa_pre_index_fp16(desc: &OnecatQsaPreIndexDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qsa_pre_index_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_qsa_scores_to_topk_pages(
    desc: &OnecatQsaTopkPagesDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qsa_scores_to_topk_pages(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_scores_to_topk_pages_gated(
    desc: &OnecatQsaTopkPagesDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_scores_to_topk_pages_gated(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_topk_pages_local_sharded(
    desc: &OnecatQsaTopkPagesDesc,
    out_local_pairs: DeviceMutPtr,
    shard_rank: i32,
    shard_count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_topk_pages_local_sharded(
            desc,
            out_local_pairs.as_mut_ptr(),
            shard_rank,
            shard_count,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn qsa_topk_pages_merge_sharded(
    desc: &OnecatQsaTopkPagesDesc,
    gathered_pairs: DevicePtr,
    shard_count: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_topk_pages_merge_sharded(desc, gathered_pairs.as_ptr(), shard_count, stream)
    })?;
    Ok(())
}

/// Scores the index groups this rank stores.
#[inline]
pub fn qsa_shard_select_score(
    sess: &Session,
    desc: &OnecatQsaShardSelectDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_shard_select_score(sess.raw(), desc, stream) })?;
    Ok(())
}

/// Lists this rank's best pages, tail page excluded, as `(score, page)` pairs.
#[inline]
pub fn qsa_shard_select_local(desc: &OnecatQsaShardSelectDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_shard_select_local(desc, stream) })?;
    Ok(())
}

/// Merges the candidates of all ranks: the tail page, then the best pages.
#[inline]
pub fn qsa_shard_select_merge(desc: &OnecatQsaShardSelectDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_shard_select_merge(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_qk_norm_rope_kv_write_and_pre_index_fp16(
    desc: &OnecatQsaFusedPrepDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_qsa_qk_norm_rope_kv_write_and_pre_index_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn qsa_qk_norm_rope_kv_write_and_pre_index_quant(
    desc: &OnecatQsaFusedPrepDesc,
    kv_codec: OnecatKvCodec,
    k_scales: DeviceMutPtr,
    v_scales: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_qsa_qk_norm_rope_kv_write_and_pre_index_quant(
            desc,
            kv_codec,
            k_scales.as_typed_mut_ptr::<f32>(),
            v_scales.as_typed_mut_ptr::<f32>(),
            stream,
        )
    })?;
    Ok(())
}

// ============================================================================
// Speculative Paged GQA & Multi-Layer Context KV Write
// ============================================================================

#[inline]
pub fn spec_paged_gqa_fp16(desc: &OnecatSpecPagedGqaDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_spec_paged_gqa_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_ctx_kv_norm_rope_write(
    desc: &OnecatSpecCtxKvWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_spec_ctx_kv_norm_rope_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn spec_ctx_kv_norm_rope_write_quant(
    desc: &OnecatSpecCtxKvWriteDesc,
    k_scale_ptrs: Option<&[DeviceMutPtr]>,
    v_scale_ptrs: Option<&[DeviceMutPtr]>,
    head_dim: i32,
    kv_codec: OnecatKvCodec,
    stream: OnecatStream,
) -> Result<()> {
    let ks_raw = k_scale_ptrs.map_or(std::ptr::null(), |s| {
        DeviceMutPtr::slice_as_raw_ptrs(s).cast::<*mut f32>()
    });
    let vs_raw = v_scale_ptrs.map_or(std::ptr::null(), |s| {
        DeviceMutPtr::slice_as_raw_ptrs(s).cast::<*mut f32>()
    });
    check(unsafe {
        ffi::onecat_spec_ctx_kv_norm_rope_write_quant(
            desc, ks_raw, vs_raw, head_dim, kv_codec, stream,
        )
    })?;
    Ok(())
}

// ============================================================================
// Relative-Bias Paged Attention, Log-Scaling Tau & Per-Head L2-Clip
// ============================================================================

#[inline]
pub fn attn_log_scaling_tau(
    positions: DevicePtr,
    out_tau_fp32: DeviceMutPtr,
    num_tokens: i32,
    n_floor: i32,
    alpha: f32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_attn_log_scaling_tau(
            positions.as_typed_ptr::<i32>(),
            out_tau_fp32.as_typed_mut_ptr::<f32>(),
            num_tokens,
            n_floor,
            alpha,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn attn_qr_l2_clip_scale(desc: &OnecatQrClipScaleDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_qr_l2_clip_scale(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_kv_clip_norm_write(
    desc: &OnecatKvClipNormWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_kv_clip_norm_write(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn rel_paged_attention(
    sess: &Session,
    desc: &OnecatRelPagedAttnDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_rel_paged_attention(sess.raw(), desc, stream) })?;
    Ok(())
}

// ============================================================================
// Decode Context Parallelism (DCP): Sharded KV Slot Map, Paged LSE & Combine
// ============================================================================

#[inline]
pub fn attn_dcp_map_slots(desc: &OnecatDcpSlotMapDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_map_slots(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_dcp_paged_lse(
    sess: &Session,
    desc: &OnecatDcpPagedLseDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_paged_lse(sess.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_dcp_lse_combine(desc: &OnecatDcpLseCombineDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_lse_combine(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn attn_dcp_token_sparse_mqa(
    desc: &OnecatDcpTokenSparseMqaDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_attn_dcp_token_sparse_mqa(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_pack_blocks(desc: &OnecatTieredKvPackDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_pack_blocks(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_pack_segments(desc: &OnecatSegmentedPackDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_pack_segments(desc, stream) })?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn tiered_kv_pack_segments_gather(
    seg_ptrs: DevicePtr,
    seg_bytes: DevicePtr,
    seg_offsets: DevicePtr,
    item_ids: DevicePtr,
    dst_staging: DeviceMutPtr,
    num_items: i32,
    num_segments: i32,
    item_stride: i32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatSegmentedPackDesc {
        seg_ptrs: seg_ptrs.as_u64() as *const *mut std::ffi::c_void,
        seg_bytes: seg_bytes.as_u64() as *const i32,
        seg_offsets: seg_offsets.as_u64() as *const i32,
        item_ids: item_ids.as_u64() as *const i32,
        packed_staging: dst_staging.as_u64() as *mut std::ffi::c_void,
        num_items,
        num_segments,
        item_stride,
        pack_to_staging: 1,
    };
    tiered_kv_pack_segments(&desc, stream)
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub fn tiered_kv_pack_segments_scatter(
    seg_ptrs: DevicePtr,
    seg_bytes: DevicePtr,
    seg_offsets: DevicePtr,
    item_ids: DevicePtr,
    src_staging: DevicePtr,
    num_items: i32,
    num_segments: i32,
    item_stride: i32,
    stream: OnecatStream,
) -> Result<()> {
    let desc = OnecatSegmentedPackDesc {
        seg_ptrs: seg_ptrs.as_u64() as *const *mut std::ffi::c_void,
        seg_bytes: seg_bytes.as_u64() as *const i32,
        seg_offsets: seg_offsets.as_u64() as *const i32,
        item_ids: item_ids.as_u64() as *const i32,
        packed_staging: src_staging.as_u64() as *mut std::ffi::c_void,
        num_items,
        num_segments,
        item_stride,
        pack_to_staging: 0,
    };
    tiered_kv_pack_segments(&desc, stream)
}

#[inline]
pub fn tiered_kv_init_directory(
    layer: &OnecatTieredKvLayerDesc,
    identity_seed_pages: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_init_directory(layer, identity_seed_pages, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_prepare_writes(
    layer: &OnecatTieredKvLayerDesc,
    write_desc: &OnecatTieredKvWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_prepare_writes(layer, write_desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_flush_writes(
    layer: &OnecatTieredKvLayerDesc,
    write_desc: &OnecatTieredKvWriteDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_flush_writes(layer, write_desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_resolve_read(
    layer: &OnecatTieredKvLayerDesc,
    resolve_desc: &OnecatTieredKvResolveDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_tiered_kv_resolve_read(layer, resolve_desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tiered_kv_invalidate_pages(
    layer: &OnecatTieredKvLayerDesc,
    virtual_block_ids: DevicePtr,
    num_blocks: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_tiered_kv_invalidate_pages(
            layer,
            virtual_block_ids.as_typed_ptr::<i32>(),
            num_blocks,
            stream,
        )
    })?;
    Ok(())
}

#[cfg(test)]
mod segmented_pack_tests {
    use super::*;
    use crate::mem::{memcpy_d2h_slice_async, memcpy_h2d_slice_async};
    use crate::{Session, Stream};

    #[test]
    fn tiered_kv_pack_segments_gpu_roundtrip() {
        let Ok(sess) = Session::new(0) else {
            return;
        };
        let stream = Stream::new(&sess, false).expect("stream");
        let raw_stream = stream.raw();

        // Three heterogeneous arenas (simulating MLA latent KV, FP32 scales, and Indexer K).
        let num_pool_items = 16usize;
        let seg_bytes = [512usize, 64usize, 272usize];
        let seg_offs = [0usize, 512usize, 576usize];
        let item_stride = 4096i32; // 4 KiB NVMe-aligned stride > sum(seg_bytes) = 848

        let mut src_host: Vec<Vec<u8>> = Vec::new();
        let mut src_bufs = Vec::new();
        let mut dst_bufs = Vec::new();
        for (s_idx, &bytes) in seg_bytes.iter().enumerate() {
            let total = num_pool_items * bytes;
            let host: Vec<u8> = (0..total)
                .map(|i| ((i * 37 + s_idx * 97 + 13) & 0xff) as u8)
                .collect();
            let d_src = sess.alloc_buffer(total).expect("d_src");
            let d_dst = sess.alloc_zeroed(total, raw_stream).expect("d_dst");
            memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_src), &host, raw_stream)
                .expect("h2d src");
            src_host.push(host);
            src_bufs.push(d_src);
            dst_bufs.push(d_dst);
        }

        let pack_ids: [i32; 6] = [15, 2, 9, 0, 11, 5];
        let unpack_ids: [i32; 6] = [3, 14, 1, 7, 12, 4];

        let d_pack_ids = sess
            .alloc_buffer(std::mem::size_of_val(&pack_ids))
            .expect("d_pack_ids");
        let d_unpack_ids = sess
            .alloc_buffer(std::mem::size_of_val(&unpack_ids))
            .expect("d_unpack_ids");
        memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_pack_ids), &pack_ids, raw_stream)
            .expect("h2d pack_ids");
        memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf(&d_unpack_ids),
            &unpack_ids,
            raw_stream,
        )
        .expect("h2d unpack_ids");

        let src_ptrs: Vec<u64> = src_bufs
            .iter()
            .map(|b| DevicePtr::from_buf(b).as_u64())
            .collect();
        let dst_ptrs: Vec<u64> = dst_bufs
            .iter()
            .map(|b| DevicePtr::from_buf(b).as_u64())
            .collect();
        let bytes_i32: Vec<i32> = seg_bytes.iter().map(|&x| x as i32).collect();
        let offs_i32: Vec<i32> = seg_offs.iter().map(|&x| x as i32).collect();

        let d_src_ptrs = sess.alloc_buffer(src_ptrs.len() * 8).expect("d_src_ptrs");
        let d_dst_ptrs = sess.alloc_buffer(dst_ptrs.len() * 8).expect("d_dst_ptrs");
        let d_bytes = sess.alloc_buffer(bytes_i32.len() * 4).expect("d_bytes");
        let d_offs = sess.alloc_buffer(offs_i32.len() * 4).expect("d_offs");
        memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_src_ptrs), &src_ptrs, raw_stream)
            .expect("h2d src_ptrs");
        memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_dst_ptrs), &dst_ptrs, raw_stream)
            .expect("h2d dst_ptrs");
        memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_bytes), &bytes_i32, raw_stream)
            .expect("h2d bytes");
        memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_offs), &offs_i32, raw_stream)
            .expect("h2d offs");

        let d_stage = sess
            .alloc_zeroed(pack_ids.len() * (item_stride as usize), raw_stream)
            .expect("d_stage");

        tiered_kv_pack_segments_gather(
            DevicePtr::from_buf(&d_src_ptrs),
            DevicePtr::from_buf(&d_bytes),
            DevicePtr::from_buf(&d_offs),
            DevicePtr::from_buf(&d_pack_ids),
            DeviceMutPtr::from_buf(&d_stage),
            pack_ids.len() as i32,
            seg_bytes.len() as i32,
            item_stride,
            raw_stream,
        )
        .expect("gather");

        tiered_kv_pack_segments_scatter(
            DevicePtr::from_buf(&d_dst_ptrs),
            DevicePtr::from_buf(&d_bytes),
            DevicePtr::from_buf(&d_offs),
            DevicePtr::from_buf(&d_unpack_ids),
            DevicePtr::from_buf(&d_stage),
            unpack_ids.len() as i32,
            seg_bytes.len() as i32,
            item_stride,
            raw_stream,
        )
        .expect("scatter");
        stream.sync().expect("sync");

        for (s_idx, &bytes) in seg_bytes.iter().enumerate() {
            let mut got = vec![0u8; num_pool_items * bytes];
            memcpy_d2h_slice_async(&mut got, DevicePtr::from_buf(&dst_bufs[s_idx]), raw_stream)
                .expect("d2h dst");
            stream.sync().expect("sync d2h");
            for (k, (&src_id, &dst_id)) in pack_ids.iter().zip(unpack_ids.iter()).enumerate() {
                let s0 = (src_id as usize) * bytes;
                let d0 = (dst_id as usize) * bytes;
                assert_eq!(
                    &got[d0..d0 + bytes],
                    &src_host[s_idx][s0..s0 + bytes],
                    "segment {s_idx} item {k} (src={src_id} -> dst={dst_id}) mismatch"
                );
            }
        }
    }
}
