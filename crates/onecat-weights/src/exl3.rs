// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Pure-Rust EXL3 (mul1 codebook, Block-H128) dequantizer, FP8 block-32
// re-quantizer, H128-aligned TP sharding, packed slab builder, and 3-tier hits/byte knapsack.
//
// EXL3 trellis bit extraction & mul1 codebook decoding follow the MIT-licensed
// ExLlamaV3 specification (turboderp-org/exllamav3).

use anyhow::{Result, bail};

use crate::gguf::{bf16_to_f32, f16_to_f32, f32_to_f16};
use crate::pack_ops::f32_to_fp8_e4m3;
use crate::st_reader::{RawSafetensorsStore, RawStDtype};

pub const EXL3_INV_SQRT128: f32 = 0.088_388_35;
pub const EXL3_MUL1_SCALE: f32 = 0.006_767_273; // exact FP16 0x1eee
pub const EXL3_MUL1_BIAS: f32 = -3.453_125; // exact 1024 * 0x1eee + 0xc931

#[inline]
const fn funnelshift_r_u32(lo: u32, hi: u32, s: u32) -> u32 {
    let comb = ((hi as u64) << 32) | (lo as u64);
    (comb >> (s & 31)) as u32
}

#[inline]
const fn wrap_idx(i: i32, words: i32) -> usize {
    (if i >= words { i - words } else { i }) as usize
}

/// Decodes one 16-bit EXL3 `mul1` trellis index into FP32 (bit-exact match to SM70/AVX-512).
#[inline]
pub fn decode_mul1_f32(w: u32) -> f32 {
    let x = (w & 0xFFFF).wrapping_mul(0x83DC_D12D);
    let bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF);
    (bsum as f32) * EXL3_MUL1_SCALE + EXL3_MUL1_BIAS
}

/// Extracts 8 trellis 16-bit indices for warp lane `lane_id` (0..32) from one 16x16 EXL3 tile.
pub fn decode_lane_8_exl3(ptr: &[u32], lane_id: usize, k2: usize) -> Result<[u32; 8]> {
    let mut out = [0u32; 8];
    let t_offset = (lane_id << 3) as i32;
    let lane = lane_id as i32;
    match k2 {
        2 => {
            let i1 = (t_offset >> 5) as usize;
            let i0 = (i1 + 7) & 7;
            let b = funnelshift_r_u32(ptr[i1], ptr[i0], ((!t_offset) & 24) as u32);
            for j in 0..8 {
                out[7 - j] = (b >> j) & 0xFFFF;
            }
        }
        3 => {
            let e7 = ((t_offset >> 1) + 4) * 3 + 128 * 3;
            let hi7 = wrap_idx((e7 - 1) >> 5, 12);
            let lo7 = if hi7 > 0 { hi7 - 1 } else { 11 };
            let s0 = ((-e7) & 31) as u32;
            let a = ptr[lo7];
            let b = ptr[hi7];
            let hi = a >> s0;
            let t7 = funnelshift_r_u32(b, a, s0);
            let t3 = funnelshift_r_u32(t7, hi, 6);
            out = [
                (t3 >> 5) & 0xFFFF,
                (t3 >> 3) & 0xFFFF,
                (t3 >> 2) & 0xFFFF,
                t3 & 0xFFFF,
                (t7 >> 5) & 0xFFFF,
                (t7 >> 3) & 0xFFFF,
                (t7 >> 2) & 0xFFFF,
                t7 & 0xFFFF,
            ];
        }
        4 => {
            let i1 = (t_offset >> 4) as usize;
            let i0 = (i1 + 15) & 15;
            let b = funnelshift_r_u32(ptr[i1], ptr[i0], (((!t_offset) & 8) << 1) as u32);
            for j in 0..8 {
                out[7 - j] = (b >> (2 * j)) & 0xFFFF;
            }
        }
        5 => {
            let e7 = ((t_offset >> 1) + 4) * 5 + 128 * 5;
            let hi7 = wrap_idx((e7 - 1) >> 5, 20);
            let lo7 = if hi7 > 0 { hi7 - 1 } else { 19 };
            let s0 = ((-e7) & 31) as u32;
            let a = ptr[lo7];
            let b = ptr[hi7];
            let hi = a >> s0;
            let t7 = funnelshift_r_u32(b, a, s0);
            let t3 = funnelshift_r_u32(t7, hi, 10);
            out = [
                (t3 >> 8) & 0xFFFF,
                (t3 >> 5) & 0xFFFF,
                (t3 >> 3) & 0xFFFF,
                t3 & 0xFFFF,
                (t7 >> 8) & 0xFFFF,
                (t7 >> 5) & 0xFFFF,
                (t7 >> 3) & 0xFFFF,
                t7 & 0xFFFF,
            ];
        }
        6 => {
            let b1 = (t_offset + 257) * 3;
            let i0 = wrap_idx((b1 - 16) >> 5, 24);
            let i1 = wrap_idx((b1 + 20) >> 5, 24);
            let s0 = ((-(b1 + 21)) & 31) as u32;
            let a = ptr[i0];
            let b = ptr[i1];
            let hi = a >> s0;
            let t7 = funnelshift_r_u32(b, a, s0);
            let t3 = funnelshift_r_u32(t7, hi, 12);
            out = [
                (t3 >> 9) & 0xFFFF,
                (t3 >> 6) & 0xFFFF,
                (t3 >> 3) & 0xFFFF,
                t3 & 0xFFFF,
                (t7 >> 9) & 0xFFFF,
                (t7 >> 6) & 0xFFFF,
                (t7 >> 3) & 0xFFFF,
                t7 & 0xFFFF,
            ];
        }
        7 => {
            let e7 = ((t_offset >> 1) + 4) * 7 + 128 * 7;
            let e3 = e7 - 14;
            let lo7 = wrap_idx((e7 - 27) >> 5, 28);
            let hi7 = wrap_idx((e7 - 1) >> 5, 28);
            let s7 = ((-e7) & 31) as u32;
            let lo3 = wrap_idx((e3 - 27) >> 5, 28);
            let hi3 = wrap_idx((e3 - 1) >> 5, 28);
            let s3 = ((-e3) & 31) as u32;
            let t7 = funnelshift_r_u32(ptr[hi7], ptr[lo7], s7);
            let t3 = funnelshift_r_u32(ptr[hi3], ptr[lo3], s3);
            out = [
                (t3 >> 11) & 0xFFFF,
                (t3 >> 7) & 0xFFFF,
                (t3 >> 4) & 0xFFFF,
                t3 & 0xFFFF,
                (t7 >> 11) & 0xFFFF,
                (t7 >> 7) & 0xFFFF,
                (t7 >> 4) & 0xFFFF,
                t7 & 0xFFFF,
            ];
        }
        8 => {
            let i1 = lane_id;
            let i0 = (lane_id + 31) & 31;
            let b = ptr[i1];
            let s = funnelshift_r_u32(b, ptr[i0], 20);
            out = [
                (s >> 8) & 0xFFFF,
                (s >> 4) & 0xFFFF,
                s & 0xFFFF,
                (b >> 16) & 0xFFFF,
                (b >> 12) & 0xFFFF,
                (b >> 8) & 0xFFFF,
                (b >> 4) & 0xFFFF,
                b & 0xFFFF,
            ];
        }
        10 => {
            let idx2 = (((40 * lane + 1319) >> 5) - 40) as usize;
            let idx1 = idx2 - 1;
            let idx0 = if idx1 > 0 { idx1 - 1 } else { 39 };
            let sh = ((24 - (lane << 3)) & 31) as u32;
            let lo = funnelshift_r_u32(ptr[idx2], ptr[idx1], sh);
            let mid = funnelshift_r_u32(ptr[idx1], ptr[idx0], sh);
            let m0 = funnelshift_r_u32(lo, mid, 20);
            out = [
                (m0 >> 15) & 0xFFFF,
                (m0 >> 10) & 0xFFFF,
                (m0 >> 5) & 0xFFFF,
                m0 & 0xFFFF,
                (lo >> 15) & 0xFFFF,
                (lo >> 10) & 0xFFFF,
                (lo >> 5) & 0xFFFF,
                lo & 0xFFFF,
            ];
        }
        12 => {
            let idx2 = (((48 * lane + 1583) >> 5) - 48) as usize;
            let idx1 = idx2 - 1;
            let idx0 = if idx1 > 0 { idx1 - 1 } else { 47 };
            let sh = if (lane & 1) != 0 { 0u32 } else { 16u32 };
            let lo = funnelshift_r_u32(ptr[idx2], ptr[idx1], sh);
            let mid = funnelshift_r_u32(ptr[idx1], ptr[idx0], sh);
            let m0 = funnelshift_r_u32(lo, mid, 18);
            out = [
                (mid >> 10) & 0xFFFF,
                (mid >> 4) & 0xFFFF,
                (m0 >> 12) & 0xFFFF,
                (m0 >> 6) & 0xFFFF,
                m0 & 0xFFFF,
                (lo >> 12) & 0xFFFF,
                (lo >> 6) & 0xFFFF,
                lo & 0xFFFF,
            ];
        }
        _ => bail!("unsupported EXL3 K2={k2} (expected one of 2,3,4,5,6,7,8,10,12)"),
    }
    Ok(out)
}

/// Exact normalized 128-point Walsh-Hadamard transform in-place (`H_128 / sqrt(128)`).
#[inline]
pub fn fwht128_in_place(p: &mut [f32]) {
    debug_assert_eq!(p.len(), 128);
    let mut len = 1usize;
    while len < 128 {
        let step = len << 1;
        let mut i = 0usize;
        while i < 128 {
            for j in 0..len {
                let u = p[i + j];
                let v = p[i + j + len];
                p[i + j] = u + v;
                p[i + j + len] = u - v;
            }
            i += step;
        }
        len = step;
    }
    for v in p.iter_mut() {
        *v *= EXL3_INV_SQRT128;
    }
}

/// Converts raw safetensors scalar bytes (`F16`/`BF16`/`F32`) to `Vec<f32>`.
pub fn raw_to_f32_vec(dtype: RawStDtype, raw: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        RawStDtype::F32 => Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()),
        RawStDtype::F16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(|c| f16_to_f32(u16::from_le_bytes(c)))
            .collect()),
        RawStDtype::Bf16 => Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(|c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect()),
        other => bail!("unsupported EXL3 scale dtype {other:?}"),
    }
}

/// Converts raw safetensors scalar bytes (`F16`/`BF16`/`F32`) to packed little-endian FP16 bytes.
pub fn raw_to_fp16_bytes(dtype: RawStDtype, raw: &[u8]) -> Result<Vec<u8>> {
    match dtype {
        RawStDtype::F16 => Ok(raw.to_vec()),
        RawStDtype::Bf16 | RawStDtype::F32 => {
            let f32s = raw_to_f32_vec(dtype, raw)?;
            Ok(f32_slice_to_fp16_bytes(&f32s))
        }
        other => bail!("unsupported EXL3 FP16 conversion dtype {other:?}"),
    }
}

pub fn f32_slice_to_fp16_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

/// Reconstructs an EXL3 `mul1` linear weight `(trellis, suh, svh)` into row-major `[N, K]` FP32.
///
/// Matches `exl3_dequant_linear_fp16` byte-for-byte:
/// 1. Inner `w_inner[K, N]` from `16x16` trellis tiles (`mul1` codebook)
/// 2. Along N (blocks of 128): `w_tmp[k, :] = svh * H_128(w_inner[k, :])`
/// 3. Transpose `[K, N] -> [N, K]`
/// 4. Along K (blocks of 128): `w_lin[n, :] = suh * H_128(w_t[n, :])`
pub fn dequant_exl3_linear_f32(
    trellis_bytes: &[u8],
    trellis_shape: &[usize],
    suh: &[f32],
    svh: &[f32],
) -> Result<(Vec<f32>, usize, usize)> {
    if trellis_shape.len() != 3 {
        bail!("EXL3 trellis must be 3D [kb, nb, 8*K2], got {trellis_shape:?}");
    }
    let (kb, nb, w_u16) = (trellis_shape[0], trellis_shape[1], trellis_shape[2]);
    if w_u16 == 0 || !w_u16.is_multiple_of(8) {
        bail!("EXL3 trellis width {w_u16} is not a positive multiple of 8");
    }
    let k2 = w_u16 / 8;
    let k_dim = kb * 16;
    let n_dim = nb * 16;
    if !k_dim.is_multiple_of(128) || !n_dim.is_multiple_of(128) {
        bail!("EXL3 linear dims ({k_dim}, {n_dim}) must be multiples of 128");
    }
    if suh.len() != k_dim || svh.len() != n_dim {
        bail!(
            "EXL3 suh/svh len ({}, {}) != ({k_dim}, {n_dim})",
            suh.len(),
            svh.len()
        );
    }
    let expected_bytes = kb * nb * w_u16 * 2;
    if trellis_bytes.len() != expected_bytes {
        bail!(
            "EXL3 trellis byte len {} != expected {expected_bytes}",
            trellis_bytes.len()
        );
    }

    let words_per_tile = 4 * k2;
    let trellis_u32: Vec<u32> = trellis_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();

    // Pass 1: Reconstruct inner [K, N] + apply H_128 + svh along N row-by-row.
    let mut w_kn = vec![0.0f32; k_dim * n_dim];
    for bk in 0..kb {
        for bn in 0..nb {
            let tile_off = (bk * nb + bn) * words_per_tile;
            let tile = &trellis_u32[tile_off..tile_off + words_per_tile];
            for lane in 0..32 {
                let w = decode_lane_8_exl3(tile, lane, k2)?;
                let col0 = bn * 16 + (lane >> 2);
                let col1 = col0 + 8;
                let rb = bk * 16 + ((lane & 3) << 1);
                w_kn[rb * n_dim + col0] = decode_mul1_f32(w[0]);
                w_kn[(rb + 1) * n_dim + col0] = decode_mul1_f32(w[1]);
                w_kn[(rb + 8) * n_dim + col0] = decode_mul1_f32(w[2]);
                w_kn[(rb + 9) * n_dim + col0] = decode_mul1_f32(w[3]);
                w_kn[rb * n_dim + col1] = decode_mul1_f32(w[4]);
                w_kn[(rb + 1) * n_dim + col1] = decode_mul1_f32(w[5]);
                w_kn[(rb + 8) * n_dim + col1] = decode_mul1_f32(w[6]);
                w_kn[(rb + 9) * n_dim + col1] = decode_mul1_f32(w[7]);
            }
        }
        for r in 0..16 {
            let row = &mut w_kn[(bk * 16 + r) * n_dim..(bk * 16 + r + 1) * n_dim];
            for blk in (0..n_dim).step_by(128) {
                fwht128_in_place(&mut row[blk..blk + 128]);
                for j in 0..128 {
                    row[blk + j] *= svh[blk + j];
                }
            }
        }
    }

    // Pass 2: Transpose [K, N] -> [N, K] and apply H_128 + suh along K.
    let mut w_nk = vec![0.0f32; n_dim * k_dim];
    for k in 0..k_dim {
        let src_row = &w_kn[k * n_dim..(k + 1) * n_dim];
        for (n, &val) in src_row.iter().enumerate() {
            w_nk[n * k_dim + k] = val;
        }
    }
    for n in 0..n_dim {
        let row = &mut w_nk[n * k_dim..(n + 1) * k_dim];
        for blk in (0..k_dim).step_by(128) {
            fwht128_in_place(&mut row[blk..blk + 128]);
            for j in 0..128 {
                row[blk + j] *= suh[blk + j];
            }
        }
    }
    Ok((w_nk, n_dim, k_dim))
}

/// Reads an EXL3 linear module `{prefix}.{trellis,suh,svh}` from `store` and dequantizes to `[N, K]` FP32.
pub fn load_dequant_exl3_linear_f32(
    store: &RawSafetensorsStore,
    prefix: &str,
) -> Result<(Vec<f32>, usize, usize)> {
    let tr_k = format!("{prefix}.trellis");
    let suh_k = format!("{prefix}.suh");
    let svh_k = format!("{prefix}.svh");
    let tr_m = store
        .meta(&tr_k)
        .ok_or_else(|| anyhow::anyhow!("missing EXL3 tensor '{tr_k}'"))?;
    let suh_m = store
        .meta(&suh_k)
        .ok_or_else(|| anyhow::anyhow!("missing EXL3 tensor '{suh_k}'"))?;
    let svh_m = store
        .meta(&svh_k)
        .ok_or_else(|| anyhow::anyhow!("missing EXL3 tensor '{svh_k}'"))?;
    let tr_raw = store.read_tensor(&tr_k)?;
    let suh = raw_to_f32_vec(suh_m.dtype, &store.read_tensor(&suh_k)?)?;
    let svh = raw_to_f32_vec(svh_m.dtype, &store.read_tensor(&svh_k)?)?;
    dequant_exl3_linear_f32(&tr_raw, &tr_m.shape, &suh, &svh)
}

/// Quantizes a row-major `[N, K]` FP32 matrix into OCP FP8 E4M3FN with `32x32` block `weight_scale_inv`.
pub fn quantize_f32_to_fp8_block32(
    w: &[f32],
    n: usize,
    k: usize,
) -> Result<(Vec<u8>, Vec<u8>, usize, usize)> {
    if !n.is_multiple_of(32) || !k.is_multiple_of(32) {
        bail!("FP8 block32 quantization requires (n={n}, k={k}) divisible by 32");
    }
    if w.len() != n * k {
        bail!("FP8 block32 input len {} != {n}*{k}", w.len());
    }
    let sn = n / 32;
    let sk = k / 32;
    let mut codes = vec![0u8; n * k];
    let mut scales_f32 = vec![1.0f32; sn * sk];
    for bn in 0..sn {
        let r0 = bn * 32;
        for bk in 0..sk {
            let c0 = bk * 32;
            let mut amax = 0.0f32;
            for r in r0..r0 + 32 {
                let row = &w[r * k + c0..r * k + c0 + 32];
                for &v in row {
                    amax = amax.max(v.abs());
                }
            }
            let (scale_inv, inv_scale) = if amax > 0.0 {
                (amax / 448.0, 448.0 / amax)
            } else {
                (1.0, 0.0)
            };
            scales_f32[bn * sk + bk] = scale_inv;
            for r in r0..r0 + 32 {
                let src = &w[r * k + c0..r * k + c0 + 32];
                let dst = &mut codes[r * k + c0..r * k + c0 + 32];
                for j in 0..32 {
                    dst[j] = f32_to_fp8_e4m3(src[j] * inv_scale);
                }
            }
        }
    }
    let mut scales_bytes = Vec::with_capacity(scales_f32.len() * 4);
    for s in scales_f32 {
        scales_bytes.extend_from_slice(&s.to_le_bytes());
    }
    Ok((codes, scales_bytes, sn, sk))
}

#[inline]
fn f32_to_e2m1_nibble(v: f32) -> u8 {
    let a = v.abs();
    let mag: u8 = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.50 {
        4
    } else if a < 3.50 {
        5
    } else if a < 5.00 {
        6
    } else {
        7
    };
    if v.is_sign_negative() && mag > 0 {
        mag | 8
    } else {
        mag
    }
}

/// Quantizes a row-major `[N, K]` FP32 matrix into DeepSeek-V4.1 MXFP4 (`mxfp4_v41`):
/// - `codes`: `[N, K/2]` packed E2M1 nibbles (`lo = even col`, `hi = odd col`)
/// - `scales`: `[N, K/32]` UE8M0 power-of-two exponents (`scale = 2^(e - 127)`)
pub fn quantize_f32_to_mxfp4_v41(w: &[f32], n: usize, k: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if !k.is_multiple_of(32) {
        bail!("MXFP4 quantization requires k={k} divisible by 32");
    }
    if w.len() != n * k {
        bail!("MXFP4 input len {} != {n}*{k}", w.len());
    }
    let k_half = k / 2;
    let k_groups = k / 32;
    let mut codes = vec![0u8; n * k_half];
    let mut scales = vec![0u8; n * k_groups];

    for r in 0..n {
        let src_row = &w[r * k..(r + 1) * k];
        let dst_c = &mut codes[r * k_half..(r + 1) * k_half];
        let dst_s = &mut scales[r * k_groups..(r + 1) * k_groups];
        for g in 0..k_groups {
            let blk = &src_row[g * 32..g * 32 + 32];
            let mut amax = 0.0f32;
            for &v in blk {
                if v.is_finite() {
                    amax = amax.max(v.abs());
                }
            }
            if amax <= 0.0 {
                dst_s[g] = 0;
                continue;
            }
            let target = amax / 6.0;
            let bits = target.to_bits();
            let raw_exp = (((bits >> 23) & 0xFF) as i32) - 127;
            let exp = if (bits & 0x007F_FFFF) != 0 {
                raw_exp + 1
            } else {
                raw_exp
            };
            let u8_e = (exp + 127).clamp(1, 254) as u8;
            dst_s[g] = u8_e;
            let inv_scale = 2.0f32.powi(127 - (u8_e as i32));
            let c_off = g * 16;
            for j in 0..16 {
                let lo = f32_to_e2m1_nibble(blk[j * 2] * inv_scale);
                let hi = f32_to_e2m1_nibble(blk[j * 2 + 1] * inv_scale);
                dst_c[c_off + j] = (hi << 4) | lo;
            }
        }
    }
    Ok((codes, scales))
}

#[cfg(test)]
mod mxfp4_tests {
    use super::quantize_f32_to_mxfp4_v41;

    const E2M1_LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    #[test]
    fn mxfp4_v41_roundtrip_matches_e2m1_ue8m0() {
        let mut src = vec![0.0f32; 64];
        for (i, v) in src.iter_mut().enumerate() {
            *v = ((i as f32) - 31.5) * 0.125;
        }
        let (codes, scales) = quantize_f32_to_mxfp4_v41(&src, 2, 32).unwrap();
        assert_eq!(codes.len(), 32);
        assert_eq!(scales.len(), 2);
        for r in 0..2 {
            let sc = 2.0f32.powi((scales[r] as i32) - 127);
            for j in 0..32 {
                let byte = codes[r * 16 + (j / 2)];
                let nib = if j % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let dec = E2M1_LUT[nib as usize] * sc;
                let orig = src[r * 32 + j];
                assert!(
                    (dec - orig).abs() <= sc * 1.01,
                    "row={r} col={j}: orig={orig}, dec={dec}, sc={sc}"
                );
            }
        }
    }
}
