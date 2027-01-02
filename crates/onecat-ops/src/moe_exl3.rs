// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Safe RAII & Typed Wrappers for EXL3 (mul1 codebook, Block-H128)
// Tiered Hybrid MoE GPU Kernels, Zero-Sync GPU-Doorbell, and Host AVX-512 CPU Pool.

use anyhow::{Result, bail};
use onecat_sys::ffi::{
    ONECAT_EXL3_DOORBELL_SHARE_FIXED, ONECAT_EXL3_DOORBELL_SHARE_LEARN,
    ONECAT_EXL3_DOORBELL_SHARE_OFF, OnecatMoeExl3CpuJobDesc, OnecatMoeExl3CpuLayerDesc,
    OnecatMoeExl3CpuPool, OnecatMoeExl3CpuPoolConfigDesc, OnecatMoeExl3DecodeGroupedDesc,
    OnecatMoeExl3Doorbell, OnecatMoeExl3DoorbellBeginDesc, OnecatMoeExl3DoorbellColdLayerDesc,
    OnecatMoeExl3DoorbellExecDesc, OnecatMoeExl3Had128Desc, OnecatMoeExl3PrefillEpilogueDesc,
    OnecatMoeExl3PrefillGatherDesc, OnecatMoeExl3PrefillScatterDesc, OnecatMoeExl3ReconstructDesc,
    OnecatMoeExl3ReconstructExpertDesc, OnecatMoeExl3SlabTransferDesc, OnecatStream,
};
use onecat_sys::{Session, check, ffi};

use crate::host::{HostMutPtr, HostPtr};
use crate::mem::{DeviceMutPtr, DevicePtr};

/// GPU-side UVA cold-expert sharing policy for `Exl3Doorbell`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum Exl3DoorbellGpuShare {
    /// Disable GPU-side cold-expert sharing (100% CPU cold pool).
    Off,
    /// Online hysteresis auto-balancer (`RAM_SHARE=learn` equivalent on H128 blocks).
    Learn,
    /// Fixed percentage (`0..=100`) of cold H128 blocks executed on GPU over UVA/PCIe.
    Fixed(i32),
}

impl Exl3DoorbellGpuShare {
    #[inline]
    pub fn is_active(self) -> bool {
        !matches!(self, Self::Off | Self::Fixed(0))
    }

    #[inline]
    pub fn as_display(self) -> String {
        match self {
            Self::Off => "off".to_string(),
            Self::Learn => "learn".to_string(),
            Self::Fixed(pct) => format!("fixed({pct}%)"),
        }
    }
}

/// Snapshot of GPU-Doorbell fault & Strata seen-ring sequence counters.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct Exl3DoorbellStatus {
    pub fault: u32,
    pub fault_layer: u32,
    pub fault_turn: u32,
    pub seen_round_seq: u32,
}

/// Safe RAII wrapper around a per-rank GPU-Doorbell mailbox + HBM scratch desk.
pub struct Exl3Doorbell {
    raw: OnecatMoeExl3Doorbell,
}

// SAFETY: The underlying mailbox + HBM desk is bound to one rank's CUDA device
// and synchronized via acquire/release atomics + CUDA stream ordering.
unsafe impl Send for Exl3Doorbell {}
unsafe impl Sync for Exl3Doorbell {}

impl Exl3Doorbell {
    /// Allocate a pinned host-mapped mailbox and GPU scratch desk on `sess`'s device.
    pub fn new(sess: &Session) -> Result<Self> {
        let mut raw: OnecatMoeExl3Doorbell = std::ptr::null_mut();
        check(unsafe { ffi::onecat_moe_exl3_doorbell_create(sess.raw(), &mut raw) })?;
        if raw.is_null() {
            bail!("onecat_moe_exl3_doorbell_create returned null handle");
        }
        Ok(Self { raw })
    }

    #[inline]
    pub fn raw(&self) -> OnecatMoeExl3Doorbell {
        self.raw
    }

    /// Enqueue the CUDA-Graph-capturable Doorbell Begin kernel (rings CPU mailbox + builds hot tiles).
    #[inline]
    pub fn begin(&self, desc: &OnecatMoeExl3DoorbellBeginDesc, stream: OnecatStream) -> Result<()> {
        check(unsafe { ffi::onecat_moe_exl3_doorbell_begin(self.raw, desc, stream) })?;
        Ok(())
    }

    /// Execute GPU hot-expert routes, spin-wait for CPU cold completion, and add cold output into `out_fp32`.
    #[inline]
    pub fn hot_wait_add(
        &self,
        desc: &OnecatMoeExl3DoorbellExecDesc,
        stream: OnecatStream,
    ) -> Result<()> {
        check(unsafe { ffi::onecat_moe_exl3_doorbell_hot_wait_add(self.raw, desc, stream) })?;
        Ok(())
    }

    /// Lock-free host poll of fault registers and Strata seen-ring sequence number.
    #[inline]
    pub fn poll_status(&self) -> Result<Exl3DoorbellStatus> {
        let mut status = Exl3DoorbellStatus::default();
        check(unsafe {
            ffi::onecat_moe_exl3_doorbell_poll_status(
                self.raw,
                &mut status.fault,
                &mut status.fault_layer,
                &mut status.fault_turn,
                &mut status.seen_round_seq,
            )
        })?;
        Ok(status)
    }

    /// Copy the seen expert IDs for `(round_seq, layer_id)` into `out_eids`.
    /// Returns `(n_copied, n_hot)`.
    #[inline]
    pub fn copy_seen(
        &self,
        round_seq: u32,
        layer_id: i32,
        out_eids: &mut [i32],
    ) -> Result<(usize, usize)> {
        let cap = i32::try_from(out_eids.len()).unwrap_or(i32::MAX);
        let mut n_seen: i32 = 0;
        let mut n_hot: i32 = 0;
        check(unsafe {
            ffi::onecat_moe_exl3_doorbell_copy_seen(
                self.raw,
                round_seq,
                layer_id,
                out_eids.as_mut_ptr(),
                cap,
                &mut n_seen,
                &mut n_hot,
            )
        })?;
        Ok((n_seen.max(0) as usize, n_hot.max(0) as usize))
    }

    /// Registers a pinned+mapped cold-expert host slab for UVA GPU-side cold sharing.
    /// Returns `Ok(true)` if the host slab has a valid GPU UVA device pointer, or `Ok(false)`
    /// if the buffer is not device-mapped (gracefully leaving that layer CPU-only).
    #[inline]
    pub fn register_cold_layer(&self, desc: &OnecatMoeExl3DoorbellColdLayerDesc) -> Result<bool> {
        let mut mapped = false;
        check(unsafe {
            ffi::onecat_moe_exl3_doorbell_register_cold_layer(self.raw, desc, &mut mapped)
        })?;
        Ok(mapped)
    }

    /// Configures GPU-side UVA cold-expert sharing mode (`Off`, `Learn`, or `Fixed(pct)`).
    #[inline]
    pub fn set_gpu_share(&self, policy: Exl3DoorbellGpuShare) -> Result<()> {
        let (mode, pct) = match policy {
            Exl3DoorbellGpuShare::Off => (ONECAT_EXL3_DOORBELL_SHARE_OFF, 0),
            Exl3DoorbellGpuShare::Learn => (ONECAT_EXL3_DOORBELL_SHARE_LEARN, 0),
            Exl3DoorbellGpuShare::Fixed(p) => (ONECAT_EXL3_DOORBELL_SHARE_FIXED, p.clamp(0, 100)),
        };
        check(unsafe { ffi::onecat_moe_exl3_doorbell_set_gpu_share(self.raw, mode, pct) })?;
        Ok(())
    }
}

impl Drop for Exl3Doorbell {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_moe_exl3_doorbell_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Host CPU kernel ISA mode for `Exl3CpuPool`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(i32)]
pub enum Exl3CpuIsa {
    Auto = 0,
    Avx512Bf16 = 1,
    Avx2Fma = 2,
    Scalar = 3,
}

impl Exl3CpuIsa {
    pub fn from_raw(raw: i32) -> Self {
        match raw {
            1 => Self::Avx512Bf16,
            2 => Self::Avx2Fma,
            3 => Self::Scalar,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Avx512Bf16 => "avx512_bf16",
            Self::Avx2Fma => "avx2_fma",
            Self::Scalar => "scalar",
        }
    }
}

/// Safe RAII wrapper around a per-rank host AVX-512 / AVX2 / scalar EXL3 cold-expert worker pool.
pub struct Exl3CpuPool {
    raw: OnecatMoeExl3CpuPool,
}

// SAFETY: The C++ worker pool protects configuration and lifecycle with an internal mutex
// and lock-free acquire/release atomics.
unsafe impl Send for Exl3CpuPool {}
unsafe impl Sync for Exl3CpuPool {}

impl Exl3CpuPool {
    /// Create a per-rank CPU worker pool pinned to `cpu_ids` (if non-empty) using auto ISA dispatch.
    pub fn new(num_threads: usize, decode_threads: usize, cpu_ids: &[i32]) -> Result<Self> {
        Self::new_with_isa(num_threads, decode_threads, cpu_ids, Exl3CpuIsa::Auto)
    }

    /// Create a per-rank CPU worker pool with an explicit ISA preference (`auto`, `avx512`, `avx2`, `scalar`).
    pub fn new_with_isa(
        num_threads: usize,
        decode_threads: usize,
        cpu_ids: &[i32],
        isa: Exl3CpuIsa,
    ) -> Result<Self> {
        let cfg = OnecatMoeExl3CpuPoolConfigDesc {
            num_threads: i32::try_from(num_threads).unwrap_or(1),
            decode_threads: i32::try_from(decode_threads).unwrap_or(0),
            cpu_ids: if cpu_ids.is_empty() {
                std::ptr::null()
            } else {
                cpu_ids.as_ptr()
            },
            num_cpu_ids: i32::try_from(cpu_ids.len()).unwrap_or(0),
        };
        let mut raw: OnecatMoeExl3CpuPool = std::ptr::null_mut();
        check(unsafe {
            ffi::onecat_moe_exl3_cpu_pool_create_with_isa(&cfg, isa as i32, &mut raw)
        })?;
        if raw.is_null() {
            bail!("onecat_moe_exl3_cpu_pool_create_with_isa returned null handle");
        }
        Ok(Self { raw })
    }

    /// Returns the actual active ISA selected for this worker pool.
    #[inline]
    pub fn active_isa(&self) -> Exl3CpuIsa {
        Exl3CpuIsa::from_raw(unsafe { ffi::onecat_moe_exl3_cpu_pool_isa(self.raw) })
    }

    /// Register a layer's contiguous cold slab memory for GPU-Doorbell background execution.
    #[inline]
    pub fn register_layer(&self, desc: &OnecatMoeExl3CpuLayerDesc) -> Result<()> {
        check(unsafe { ffi::onecat_moe_exl3_cpu_pool_register_layer(self.raw, desc) })?;
        Ok(())
    }

    /// Asynchronously submit a cold-expert MoE job (dual-lane decode or prefill).
    #[inline]
    pub fn submit(&self, desc: &OnecatMoeExl3CpuJobDesc) -> Result<()> {
        check(unsafe { ffi::onecat_moe_exl3_cpu_pool_submit(self.raw, desc) })?;
        Ok(())
    }

    /// Wait for the in-flight cold-expert job to finish and return its wall-clock time in ms.
    #[inline]
    pub fn wait(&self) -> Result<f64> {
        let mut last_ms: f64 = 0.0;
        check(unsafe { ffi::onecat_moe_exl3_cpu_pool_wait(self.raw, &mut last_ms) })?;
        Ok(last_ms)
    }

    /// Attach a GPU-Doorbell mailbox to this pool (or pass `None` to detach cleanly).
    #[inline]
    pub fn attach_doorbell(&self, db: Option<&Exl3Doorbell>, spin_us: i64) -> Result<()> {
        let raw_db = db.map_or(std::ptr::null_mut(), Exl3Doorbell::raw);
        check(unsafe { ffi::onecat_moe_exl3_cpu_pool_attach_doorbell(self.raw, raw_db, spin_us) })?;
        Ok(())
    }

    /// Arm/disarm active doorbell polling strictly around GPU-doorbell decode rounds.
    #[inline]
    pub fn set_doorbell_armed(&self, armed: bool) -> Result<()> {
        check(unsafe { ffi::onecat_moe_exl3_cpu_pool_set_doorbell_armed(self.raw, armed) })?;
        Ok(())
    }
}

impl Drop for Exl3CpuPool {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = unsafe {
                ffi::onecat_moe_exl3_cpu_pool_attach_doorbell(self.raw, std::ptr::null_mut(), 0)
            };
            unsafe { ffi::onecat_moe_exl3_cpu_pool_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

/// Returns `true` if the host CPU supports Zen 4 AVX-512F+VNNI+VBMI2+BF16 (`vdpbf16ps`).
#[inline]
pub fn cpu_has_avx512_bf16() -> bool {
    unsafe { ffi::onecat_moe_exl3_cpu_has_avx512_bf16() }
}

#[inline]
pub fn had128_scale(desc: &OnecatMoeExl3Had128Desc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_exl3_had128_scale(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn reconstruct_fp16(desc: &OnecatMoeExl3ReconstructDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_exl3_reconstruct_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn reconstruct_expert_fp16(
    desc: &OnecatMoeExl3ReconstructExpertDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_exl3_reconstruct_expert_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn prefill_gather_had128(
    desc: &OnecatMoeExl3PrefillGatherDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_exl3_prefill_gather_had128(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn prefill_w13_epilogue(
    desc: &OnecatMoeExl3PrefillEpilogueDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_exl3_prefill_w13_epilogue(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn prefill_w2_scatter_add(
    desc: &OnecatMoeExl3PrefillScatterDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_exl3_prefill_w2_scatter_add(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn decode_grouped_forward(
    desc: &OnecatMoeExl3DecodeGroupedDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_moe_exl3_decode_grouped_forward(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn stage_slab_h2d(desc: &OnecatMoeExl3SlabTransferDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_exl3_stage_slab_h2d(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn pack_slab_d2h(desc: &OnecatMoeExl3SlabTransferDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_moe_exl3_pack_slab_d2h(desc, stream) })?;
    Ok(())
}

/// Elementwise FP32 in-place accumulation (`dst[i] += src[i]`) for Dual-Lane CPU+GPU merge.
#[inline]
pub fn add_fp32_inplace(
    dst_fp32: DeviceMutPtr,
    src_fp32: DevicePtr,
    num_elems: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_exl3_add_fp32_inplace(
            dst_fp32.as_typed_mut_ptr::<f32>(),
            src_fp32.as_typed_ptr::<f32>(),
            num_elems,
            stream,
        )
    })?;
    Ok(())
}

/// Unique-row FP32 scatter-add (`out[row_ids[r], :] += compact[r, :]`) for compact CPU offload.
#[inline]
pub fn scatter_add_rows_fp32(
    out_fp32: DeviceMutPtr,
    compact_fp32: DevicePtr,
    row_ids: DevicePtr,
    num_rows: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_moe_exl3_scatter_add_rows_fp32(
            out_fp32.as_typed_mut_ptr::<f32>(),
            compact_fp32.as_typed_ptr::<f32>(),
            row_ids.as_typed_ptr::<i32>(),
            num_rows,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

/// Six-tensor device bank pointers for an EXL3 GPU expert slot array.
#[derive(Copy, Clone, Debug)]
pub struct Exl3BankPtrs {
    pub w13_trellis: DevicePtr,
    pub w13_suh_fp16: DevicePtr,
    pub w13_svh_fp16: DevicePtr,
    pub w2_trellis: DevicePtr,
    pub w2_suh_fp16: DevicePtr,
    pub w2_svh_fp16: DevicePtr,
}

/// Six-tensor mutable device bank pointers for H2D/D2H slab staging.
#[derive(Copy, Clone, Debug)]
pub struct Exl3BankMutPtrs {
    pub w13_trellis: DeviceMutPtr,
    pub w2_trellis: DeviceMutPtr,
    pub w13_suh: DeviceMutPtr,
    pub w13_svh: DeviceMutPtr,
    pub w2_suh: DeviceMutPtr,
    pub w2_svh: DeviceMutPtr,
}

/// Geometry shared across EXL3 layer execution descriptors.
#[derive(Copy, Clone, Debug)]
pub struct Exl3LayerGeometry {
    pub num_suh_projs: i32,
    pub hidden_size: i32,
    pub inter_size: i32,
    pub k2: i32,
    pub swiglu_limit: f32,
}

/// Typed arguments to build `OnecatMoeExl3SlabTransferDesc` without `unsafe` in upper crates.
#[derive(Copy, Clone, Debug)]
pub struct Exl3SlabTransferArgs {
    pub host_slab: HostMutPtr,
    pub host_pin_bounce: Option<HostMutPtr>,
    pub gpu_bounce: DeviceMutPtr,
    pub bank: Exl3BankMutPtrs,
    pub sizes: [usize; 6],
    pub slot: i32,
}

impl Exl3SlabTransferArgs {
    #[inline]
    pub fn to_desc(self) -> OnecatMoeExl3SlabTransferDesc {
        OnecatMoeExl3SlabTransferDesc {
            host_slab: self.host_slab.as_mut_ptr(),
            host_pin_bounce: self
                .host_pin_bounce
                .map_or(std::ptr::null_mut(), HostMutPtr::as_mut_ptr),
            gpu_bounce: self.gpu_bounce.as_mut_ptr(),
            w13_trellis: self.bank.w13_trellis.as_mut_ptr(),
            w2_trellis: self.bank.w2_trellis.as_mut_ptr(),
            w13_suh: self.bank.w13_suh.as_mut_ptr(),
            w13_svh: self.bank.w13_svh.as_mut_ptr(),
            w2_suh: self.bank.w2_suh.as_mut_ptr(),
            w2_svh: self.bank.w2_svh.as_mut_ptr(),
            b0_w13_tr: self.sizes[0],
            b1_w2_tr: self.sizes[1],
            b2_w13_suh: self.sizes[2],
            b3_w13_svh: self.sizes[3],
            b4_w2_suh: self.sizes[4],
            b5_w2_svh: self.sizes[5],
            slot: self.slot,
        }
    }
}

/// Typed arguments to register a layer with `Exl3CpuPool`.
#[derive(Copy, Clone, Debug)]
pub struct Exl3CpuLayerArgs {
    pub layer_id: i32,
    pub cold_packed: HostPtr,
    pub slab_bytes: usize,
    pub num_cold: i32,
    pub geom: Exl3LayerGeometry,
    pub offsets: [usize; 6],
}

impl Exl3CpuLayerArgs {
    #[inline]
    pub fn to_desc(self) -> OnecatMoeExl3CpuLayerDesc {
        OnecatMoeExl3CpuLayerDesc {
            layer_id: self.layer_id,
            cold_packed: self.cold_packed.as_ptr().cast(),
            slab_bytes: self.slab_bytes,
            num_cold: self.num_cold,
            k2: self.geom.k2,
            num_suh_projs: self.geom.num_suh_projs,
            hidden_size: self.geom.hidden_size,
            inter_size: self.geom.inter_size,
            off0_w13_tr: self.offsets[0],
            off1_w2_tr: self.offsets[1],
            off2_w13_suh: self.offsets[2],
            off3_w13_svh: self.offsets[3],
            off4_w2_suh: self.offsets[4],
            off5_w2_svh: self.offsets[5],
            swiglu_limit: self.geom.swiglu_limit,
        }
    }
}

/// Typed arguments to submit a cold-expert job to `Exl3CpuPool`.
#[derive(Copy, Clone, Debug)]
pub struct Exl3CpuJobArgs<'a> {
    pub out_fp32: HostMutPtr,
    pub x_fp16: HostPtr,
    pub route_tok_idx: &'a [i32],
    pub route_cold_idx: &'a [i32],
    pub route_weights: &'a [f32],
    pub cold_packed: HostPtr,
    pub slab_bytes: usize,
    pub num_tokens: i32,
    pub num_cold: i32,
    pub geom: Exl3LayerGeometry,
    pub offsets: [usize; 6],
}

impl Exl3CpuJobArgs<'_> {
    #[inline]
    pub fn to_desc(&self) -> Result<OnecatMoeExl3CpuJobDesc> {
        if self.route_tok_idx.len() != self.route_cold_idx.len()
            || self.route_tok_idx.len() != self.route_weights.len()
        {
            bail!(
                "Exl3CpuJobArgs::to_desc: route slice length mismatch ({}, {}, {})",
                self.route_tok_idx.len(),
                self.route_cold_idx.len(),
                self.route_weights.len()
            );
        }
        let num_routes = i32::try_from(self.route_tok_idx.len()).unwrap_or(0);
        Ok(OnecatMoeExl3CpuJobDesc {
            out_fp32: self.out_fp32.as_mut_ptr().cast(),
            x_fp16: self.x_fp16.as_ptr(),
            route_tok_idx: if num_routes == 0 {
                std::ptr::null()
            } else {
                self.route_tok_idx.as_ptr()
            },
            route_cold_idx: if num_routes == 0 {
                std::ptr::null()
            } else {
                self.route_cold_idx.as_ptr()
            },
            route_weights: if num_routes == 0 {
                std::ptr::null()
            } else {
                self.route_weights.as_ptr()
            },
            cold_packed: self.cold_packed.as_ptr().cast(),
            slab_bytes: self.slab_bytes,
            num_tokens: self.num_tokens,
            num_routes,
            num_cold: self.num_cold,
            k2: self.geom.k2,
            num_suh_projs: self.geom.num_suh_projs,
            hidden_size: self.geom.hidden_size,
            inter_size: self.geom.inter_size,
            off0_w13_tr: self.offsets[0],
            off1_w2_tr: self.offsets[1],
            off2_w13_suh: self.offsets[2],
            off3_w13_svh: self.offsets[3],
            off4_w2_suh: self.offsets[4],
            off5_w2_svh: self.offsets[5],
            swiglu_limit: self.geom.swiglu_limit,
        })
    }
}

/// Typed arguments to register a pinned host cold slab for UVA GPU cold-sharing.
#[derive(Copy, Clone, Debug)]
pub struct Exl3DoorbellColdLayerArgs {
    pub layer_id: i32,
    pub cold_packed: HostPtr,
    pub slab_bytes: usize,
    pub num_cold: i32,
    pub inter_size: i32,
    pub offsets: [usize; 6],
}

impl Exl3DoorbellColdLayerArgs {
    #[inline]
    pub fn to_desc(self) -> OnecatMoeExl3DoorbellColdLayerDesc {
        OnecatMoeExl3DoorbellColdLayerDesc {
            layer_id: self.layer_id,
            cold_packed: self.cold_packed.as_ptr().cast(),
            slab_bytes: self.slab_bytes,
            num_cold: self.num_cold,
            inter_size: self.inter_size,
            off0_w13_tr: self.offsets[0],
            off1_w2_tr: self.offsets[1],
            off2_w13_suh: self.offsets[2],
            off3_w13_svh: self.offsets[3],
            off4_w2_suh: self.offsets[4],
            off5_w2_svh: self.offsets[5],
        }
    }
}

/// Typed arguments for `Exl3Doorbell::begin`.
#[derive(Copy, Clone, Debug)]
pub struct Exl3DoorbellBeginArgs {
    pub x_fp16: DevicePtr,
    pub topk_ids: DevicePtr,
    pub topk_weights: DevicePtr,
    pub slot_map: DevicePtr,
    pub dead_mask: Option<DevicePtr>,
    pub n_pad: i32,
    pub layer_id: i32,
}

impl Exl3DoorbellBeginArgs {
    #[inline]
    pub fn to_desc(self) -> OnecatMoeExl3DoorbellBeginDesc {
        OnecatMoeExl3DoorbellBeginDesc {
            x_fp16: self.x_fp16.as_ptr(),
            topk_ids: self.topk_ids.as_ptr().cast(),
            topk_weights: self.topk_weights.as_ptr().cast(),
            slot_map: self.slot_map.as_ptr().cast(),
            dead_mask: self
                .dead_mask
                .map_or(std::ptr::null(), |p| p.as_ptr().cast()),
            n_pad: self.n_pad,
            layer_id: self.layer_id,
        }
    }
}

/// Typed arguments for `Exl3Doorbell::hot_wait_add`.
#[derive(Copy, Clone, Debug)]
pub struct Exl3DoorbellExecArgs {
    pub out_fp32: DeviceMutPtr,
    pub x_fp16: DevicePtr,
    pub bank: Exl3BankPtrs,
    pub ws_x_rot_fp16: DeviceMutPtr,
    pub ws_partial_fp32: DeviceMutPtr,
    pub ws_inter_rot_fp16: DeviceMutPtr,
    pub n_pad: i32,
    pub geom: Exl3LayerGeometry,
    pub split_k: i32,
    pub layer_id: i32,
    pub timeout_ms: i32,
}

impl Exl3DoorbellExecArgs {
    #[inline]
    pub fn to_desc(self) -> OnecatMoeExl3DoorbellExecDesc {
        OnecatMoeExl3DoorbellExecDesc {
            out_fp32: self.out_fp32.as_mut_ptr().cast(),
            x_fp16: self.x_fp16.as_ptr(),
            w13_trellis: self.bank.w13_trellis.as_ptr().cast(),
            w13_suh_fp16: self.bank.w13_suh_fp16.as_ptr(),
            w13_svh_fp16: self.bank.w13_svh_fp16.as_ptr(),
            w2_trellis: self.bank.w2_trellis.as_ptr().cast(),
            w2_suh_fp16: self.bank.w2_suh_fp16.as_ptr(),
            w2_svh_fp16: self.bank.w2_svh_fp16.as_ptr(),
            ws_x_rot_fp16: self.ws_x_rot_fp16.as_mut_ptr(),
            ws_partial_fp32: self.ws_partial_fp32.as_mut_ptr().cast(),
            ws_inter_rot_fp16: self.ws_inter_rot_fp16.as_mut_ptr(),
            n_pad: self.n_pad,
            num_suh_projs: self.geom.num_suh_projs,
            hidden_size: self.geom.hidden_size,
            inter_size: self.geom.inter_size,
            k2: self.geom.k2,
            split_k: self.split_k,
            swiglu_limit: self.geom.swiglu_limit,
            layer_id: self.layer_id,
            timeout_ms: self.timeout_ms,
        }
    }
}

/// Typed arguments for `decode_grouped_forward`.
#[derive(Copy, Clone, Debug)]
pub struct Exl3DecodeGroupedArgs {
    pub out_fp32: DeviceMutPtr,
    pub x_fp16: DevicePtr,
    pub bank: Exl3BankPtrs,
    pub ovf_bank: Option<Exl3BankPtrs>,
    pub route_slots: DevicePtr,
    pub route_tokens: DevicePtr,
    pub route_weights: DevicePtr,
    pub tile_slot: DevicePtr,
    pub tile_m: DevicePtr,
    pub tile_routes: DevicePtr,
    pub ws_x_rot_fp16: DeviceMutPtr,
    pub ws_partial_fp32: DeviceMutPtr,
    pub ws_inter_rot_fp16: DeviceMutPtr,
    pub num_routes: i32,
    pub num_tiles: i32,
    pub max_m: i32,
    pub geom: Exl3LayerGeometry,
    pub split_k: i32,
}

impl Exl3DecodeGroupedArgs {
    #[inline]
    pub fn to_desc(self) -> OnecatMoeExl3DecodeGroupedDesc {
        let (ovf_w13_tr, ovf_w13_suh, ovf_w13_svh, ovf_w2_tr, ovf_w2_suh, ovf_w2_svh) =
            match self.ovf_bank {
                Some(b) => (
                    b.w13_trellis.as_ptr().cast(),
                    b.w13_suh_fp16.as_ptr(),
                    b.w13_svh_fp16.as_ptr(),
                    b.w2_trellis.as_ptr().cast(),
                    b.w2_suh_fp16.as_ptr(),
                    b.w2_svh_fp16.as_ptr(),
                ),
                None => (
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                ),
            };
        OnecatMoeExl3DecodeGroupedDesc {
            out_fp32: self.out_fp32.as_mut_ptr().cast(),
            x_fp16: self.x_fp16.as_ptr(),
            w13_trellis: self.bank.w13_trellis.as_ptr().cast(),
            w13_suh_fp16: self.bank.w13_suh_fp16.as_ptr(),
            w13_svh_fp16: self.bank.w13_svh_fp16.as_ptr(),
            w2_trellis: self.bank.w2_trellis.as_ptr().cast(),
            w2_suh_fp16: self.bank.w2_suh_fp16.as_ptr(),
            w2_svh_fp16: self.bank.w2_svh_fp16.as_ptr(),
            ovf_w13_trellis: ovf_w13_tr,
            ovf_w13_suh_fp16: ovf_w13_suh,
            ovf_w13_svh_fp16: ovf_w13_svh,
            ovf_w2_trellis: ovf_w2_tr,
            ovf_w2_suh_fp16: ovf_w2_suh,
            ovf_w2_svh_fp16: ovf_w2_svh,
            route_slots: self.route_slots.as_ptr().cast(),
            route_tokens: self.route_tokens.as_ptr().cast(),
            route_weights: self.route_weights.as_ptr().cast(),
            tile_slot: self.tile_slot.as_ptr().cast(),
            tile_m: self.tile_m.as_ptr().cast(),
            tile_routes: self.tile_routes.as_ptr().cast(),
            ws_x_rot_fp16: self.ws_x_rot_fp16.as_mut_ptr(),
            ws_partial_fp32: self.ws_partial_fp32.as_mut_ptr().cast(),
            ws_inter_rot_fp16: self.ws_inter_rot_fp16.as_mut_ptr(),
            num_routes: self.num_routes,
            num_tiles: self.num_tiles,
            max_m: self.max_m,
            num_suh_projs: self.geom.num_suh_projs,
            hidden_size: self.geom.hidden_size,
            inter_size: self.geom.inter_size,
            k2: self.geom.k2,
            split_k: self.split_k,
            swiglu_limit: self.geom.swiglu_limit,
        }
    }
}

/// Typed arguments for `prefill_w13_epilogue`.
#[derive(Copy, Clone, Debug)]
pub struct Exl3PrefillEpilogueArgs {
    pub inter_rot_fp16: DeviceMutPtr,
    pub g_rot_fp16: DevicePtr,
    pub u_rot_fp16: DevicePtr,
    pub route_weights: DevicePtr,
    pub w13_svh_fp16: DevicePtr,
    pub w2_suh_fp16: DevicePtr,
    pub swiglu_limit: f32,
    pub num_tokens: i32,
    pub inter_size: i32,
    pub stride_gu: i32,
}

impl Exl3PrefillEpilogueArgs {
    #[inline]
    pub fn to_desc(self) -> OnecatMoeExl3PrefillEpilogueDesc {
        OnecatMoeExl3PrefillEpilogueDesc {
            inter_rot_fp16: self.inter_rot_fp16.as_mut_ptr(),
            g_rot_fp16: self.g_rot_fp16.as_ptr(),
            u_rot_fp16: self.u_rot_fp16.as_ptr(),
            route_weights: self.route_weights.as_ptr().cast(),
            w13_svh_fp16: self.w13_svh_fp16.as_ptr(),
            w2_suh_fp16: self.w2_suh_fp16.as_ptr(),
            swiglu_limit: self.swiglu_limit,
            num_tokens: self.num_tokens,
            inter_size: self.inter_size,
            stride_gu: self.stride_gu,
        }
    }
}

/// Helper to build `OnecatMoeExl3ReconstructDesc` from typed device pointers.
#[inline]
pub fn make_reconstruct_desc(
    out_fp16: DeviceMutPtr,
    trellis: DevicePtr,
    kb: i32,
    nb_out: i32,
    nb_full: i32,
    nb_offset: i32,
    k2: i32,
) -> OnecatMoeExl3ReconstructDesc {
    let (out_fp16, trellis) = (out_fp16.as_mut_ptr(), trellis.as_ptr().cast());
    OnecatMoeExl3ReconstructDesc {
        out_fp16,
        trellis,
        kb,
        nb_out,
        nb_full,
        nb_offset,
        k2,
    }
}

/// Helper to build `OnecatMoeExl3ReconstructExpertDesc` from typed device pointers (`[w1, w3, w2]`).
#[inline]
pub fn make_reconstruct_expert_desc(
    outs: [DeviceMutPtr; 3],
    trellises: [DevicePtr; 3],
    kb_w13: i32,
    nb_w13: i32,
    k2: i32,
) -> OnecatMoeExl3ReconstructExpertDesc {
    OnecatMoeExl3ReconstructExpertDesc {
        w1_out_fp16: outs[0].as_mut_ptr(),
        w3_out_fp16: outs[1].as_mut_ptr(),
        w2_out_fp16: outs[2].as_mut_ptr(),
        w1_trellis: trellises[0].as_ptr().cast(),
        w3_trellis: trellises[1].as_ptr().cast(),
        w2_trellis: trellises[2].as_ptr().cast(),
        kb_w13,
        nb_w13,
        k2,
    }
}

/// Helper to build `OnecatMoeExl3PrefillGatherDesc` from typed device pointers.
#[inline]
pub fn make_prefill_gather_desc(
    x_rot_fp16: DeviceMutPtr,
    x_full_fp16: DevicePtr,
    token_indices: DevicePtr,
    w13_suh_fp16: DevicePtr,
    num_tokens: i32,
    num_projs: i32,
    hidden_size: i32,
) -> OnecatMoeExl3PrefillGatherDesc {
    OnecatMoeExl3PrefillGatherDesc {
        x_rot_fp16: x_rot_fp16.as_mut_ptr(),
        x_full_fp16: x_full_fp16.as_ptr(),
        token_indices: token_indices.as_ptr().cast(),
        w13_suh_fp16: w13_suh_fp16.as_ptr(),
        num_tokens,
        num_projs,
        hidden_size,
    }
}

/// Helper to build `OnecatMoeExl3PrefillScatterDesc` from typed device pointers.
#[inline]
pub fn make_prefill_scatter_desc(
    out_acc_fp32: DeviceMutPtr,
    y_rot_fp16: DevicePtr,
    token_indices: DevicePtr,
    w2_svh_fp16: DevicePtr,
    num_tokens: i32,
    hidden_size: i32,
) -> OnecatMoeExl3PrefillScatterDesc {
    OnecatMoeExl3PrefillScatterDesc {
        out_acc_fp32: out_acc_fp32.as_mut_ptr().cast(),
        y_rot_fp16: y_rot_fp16.as_ptr(),
        token_indices: token_indices.as_ptr().cast(),
        w2_svh_fp16: w2_svh_fp16.as_ptr(),
        num_tokens,
        hidden_size,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_job_args_rejects_mismatched_route_lengths() {
        let (mut out, x, cold) = ([0.0f32; 128], [0u16; 128], [0u8; 256]);
        let geom = Exl3LayerGeometry {
            num_suh_projs: 1,
            hidden_size: 128,
            inter_size: 128,
            k2: 6,
            swiglu_limit: 10.0,
        };
        let args = Exl3CpuJobArgs {
            out_fp32: HostMutPtr::from_mut_slice(&mut out),
            x_fp16: HostPtr::from_slice(&x),
            route_tok_idx: &[0, 1],
            route_cold_idx: &[0],
            route_weights: &[1.0, 0.5],
            cold_packed: HostPtr::from_slice(&cold),
            slab_bytes: 256,
            num_tokens: 1,
            num_cold: 1,
            geom,
            offsets: [0; 6],
        };
        assert!(args.to_desc().is_err());
    }
}
