// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1CatRT V2 — Optional Runtime dlopen Plugin Loader for MFlashKV Raw NVMe Bridge
// (`libmflashkv_bridge.so`, GPU-Direct 4 KiB LBA slabs & Engram row gather).
//
// Confined strictly to `onecat-sys` so all upper crates (`onecat-kv`, `onecat-models`,
// `onecat-engine`) remain 100% safe Rust with zero `unsafe` and zero hard link dependency
// when `libmflashkv_bridge.so` is not installed on the host.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const MFLASHKV_LBA_BYTES: usize = 4096;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MFlashKvStats {
    pub blocks_read: u64,
    pub blocks_written: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub batches_submitted: u64,
    pub total_read_ns: u64,
    pub total_write_ns: u64,
    pub block_count: u64,
    pub depth: u32,
    pub chunk_blocks: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MFlashKvGatherStats {
    pub calls: u64,
    pub rows_requested: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub nvme_blocks_read: u64,
    pub total_gather_ns: u64,
    pub total_nvme_ns: u64,
    pub cache_slots: u64,
    pub cache_filled: u64,
}

type OpenFn = unsafe extern "C" fn(c_int, u32, u32, *const c_char, u32) -> *mut c_void;
type CloseFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type ReadSlabsGpuFn = unsafe extern "C" fn(
    *mut c_void,
    *const u64,
    *const u32,
    *const u64,
    u32,
    *mut c_void,
    c_int,
) -> c_int;
type WriteSlabsGpuFn = unsafe extern "C" fn(
    *mut c_void,
    *const u64,
    *const u32,
    *const u64,
    u32,
    *mut c_void,
    c_int,
    c_int,
) -> c_int;
type SyncStreamFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type ReadHostFn = unsafe extern "C" fn(*mut c_void, u64, u32, *mut c_void) -> c_int;
type WriteHostFn = unsafe extern "C" fn(*mut c_void, u64, u32, *const c_void, c_int) -> c_int;
type GetStatsFn = unsafe extern "C" fn(*mut c_void, *mut MFlashKvStats) -> c_int;
type ResetStatsFn = unsafe extern "C" fn(*mut c_void);
type ConfigureBlockCacheFn = unsafe extern "C" fn(*mut c_void, u64) -> c_int;
type GatherRowsFn =
    unsafe extern "C" fn(*mut c_void, *const i64, u32, u32, u32, u64, *mut u8) -> c_int;
type GetGatherStatsFn = unsafe extern "C" fn(*mut c_void, *mut MFlashKvGatherStats) -> c_int;
type ResetGatherStatsFn = unsafe extern "C" fn(*mut c_void);

struct BridgeVtable {
    _dl_handle: *mut c_void,
    lib_path: String,
    open: OpenFn,
    close: CloseFn,
    read_slabs_gpu: ReadSlabsGpuFn,
    write_slabs_gpu: WriteSlabsGpuFn,
    sync_stream: SyncStreamFn,
    read_host: ReadHostFn,
    write_host: WriteHostFn,
    get_stats: GetStatsFn,
    reset_stats: ResetStatsFn,
    configure_block_cache: Option<ConfigureBlockCacheFn>,
    gather_rows: Option<GatherRowsFn>,
    get_gather_stats: Option<GetGatherStatsFn>,
    reset_gather_stats: Option<ResetGatherStatsFn>,
}

// SAFETY: `BridgeVtable` holds immutable process-global dlopen/dlsym function pointers.
unsafe impl Send for BridgeVtable {}
unsafe impl Sync for BridgeVtable {}

static BRIDGE: OnceLock<std::result::Result<BridgeVtable, String>> = OnceLock::new();

fn push_unique(out: &mut Vec<PathBuf>, p: PathBuf) {
    if !out.iter().any(|x| x == &p) {
        out.push(p);
    }
}

fn candidate_bridge_paths(explicit_path: Option<&Path>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(p) = explicit_path
        && !p.as_os_str().is_empty()
    {
        push_unique(&mut out, p.to_path_buf());
    }
    if let Some(env_lib) = std::env::var_os("ONECAT_MFLASHKV_LIB").filter(|v| !v.is_empty()) {
        push_unique(&mut out, PathBuf::from(env_lib));
    }
    if let Some(env_dir) = std::env::var_os("ONECAT_MFLASHKV_LIB_DIR").filter(|v| !v.is_empty()) {
        push_unique(
            &mut out,
            PathBuf::from(env_dir).join("libmflashkv_bridge.so"),
        );
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        push_unique(&mut out, parent.join("libmflashkv_bridge.so"));
        push_unique(&mut out, parent.join("../lib/libmflashkv_bridge.so"));
    }
    push_unique(
        &mut out,
        PathBuf::from("/usr/local/lib/libmflashkv_bridge.so"),
    );
    push_unique(&mut out, PathBuf::from("libmflashkv_bridge.so"));
    out
}

#[cfg(target_os = "linux")]
unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &CStr) -> Option<T> {
    let p = unsafe { libc::dlsym(handle, name.as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }
}

#[cfg(target_os = "linux")]
fn load_bridge_vtable(explicit_path: Option<&Path>) -> std::result::Result<BridgeVtable, String> {
    let candidates = candidate_bridge_paths(explicit_path);
    let mut last_err = String::from("no candidate paths tried");

    for cand in &candidates {
        let Ok(c_path) = CString::new(cand.to_string_lossy().as_bytes()) else {
            continue;
        };
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            let err_ptr = unsafe { libc::dlerror() };
            if !err_ptr.is_null() {
                last_err = unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned();
            }
            continue;
        }

        let open: Option<OpenFn> = unsafe { load_sym(handle, c"mflashkv_bridge_open") };
        let close: Option<CloseFn> = unsafe { load_sym(handle, c"mflashkv_bridge_close") };
        let read_slabs_gpu: Option<ReadSlabsGpuFn> =
            unsafe { load_sym(handle, c"mflashkv_bridge_read_slabs_gpu") };
        let write_slabs_gpu: Option<WriteSlabsGpuFn> =
            unsafe { load_sym(handle, c"mflashkv_bridge_write_slabs_gpu") };
        let sync_stream: Option<SyncStreamFn> =
            unsafe { load_sym(handle, c"mflashkv_bridge_sync_stream") };
        let read_host: Option<ReadHostFn> =
            unsafe { load_sym(handle, c"mflashkv_bridge_read_host") };
        let write_host: Option<WriteHostFn> =
            unsafe { load_sym(handle, c"mflashkv_bridge_write_host") };
        let get_stats: Option<GetStatsFn> =
            unsafe { load_sym(handle, c"mflashkv_bridge_get_stats") };
        let reset_stats: Option<ResetStatsFn> =
            unsafe { load_sym(handle, c"mflashkv_bridge_reset_stats") };

        let (
            Some(open),
            Some(close),
            Some(read_slabs_gpu),
            Some(write_slabs_gpu),
            Some(sync_stream),
            Some(read_host),
            Some(write_host),
            Some(get_stats),
            Some(reset_stats),
        ) = (
            open,
            close,
            read_slabs_gpu,
            write_slabs_gpu,
            sync_stream,
            read_host,
            write_host,
            get_stats,
            reset_stats,
        )
        else {
            unsafe {
                libc::dlclose(handle);
            }
            return Err(format!(
                "{} is missing required mflashkv_bridge_* symbols",
                cand.display()
            ));
        };

        let configure_block_cache =
            unsafe { load_sym(handle, c"mflashkv_bridge_configure_block_cache") };
        let gather_rows = unsafe { load_sym(handle, c"mflashkv_bridge_gather_rows") };
        let get_gather_stats = unsafe { load_sym(handle, c"mflashkv_bridge_get_gather_stats") };
        let reset_gather_stats = unsafe { load_sym(handle, c"mflashkv_bridge_reset_gather_stats") };

        return Ok(BridgeVtable {
            _dl_handle: handle,
            lib_path: cand.display().to_string(),
            open,
            close,
            read_slabs_gpu,
            write_slabs_gpu,
            sync_stream,
            read_host,
            write_host,
            get_stats,
            reset_stats,
            configure_block_cache,
            gather_rows,
            get_gather_stats,
            reset_gather_stats,
        });
    }

    Err(format!(
        "libmflashkv_bridge.so not available (set ONECAT_MFLASHKV_LIB): {last_err}"
    ))
}

#[cfg(not(target_os = "linux"))]
fn load_bridge_vtable(_explicit_path: Option<&Path>) -> std::result::Result<BridgeVtable, String> {
    Err("MFlashKV plugin is only supported on Linux".to_string())
}

fn bridge(explicit_path: Option<&Path>) -> std::result::Result<&'static BridgeVtable, String> {
    BRIDGE
        .get_or_init(|| load_bridge_vtable(explicit_path))
        .as_ref()
        .map_err(Clone::clone)
}

/// Returns `true` if `libmflashkv_bridge.so` can be dynamically loaded on this host.
pub fn is_available(explicit_path: Option<&Path>) -> bool {
    bridge(explicit_path).is_ok()
}

/// RAII wrapper around an opened `libmflashkv_bridge.so` NVMe target queue handle.
pub struct MFlashKvHandle {
    vt: &'static BridgeVtable,
    raw: *mut c_void,
}

// SAFETY: Access to `MFlashKvHandle` is synchronized externally (e.g. wrapped in a `Mutex` in
// `onecat-ops`) or owned by a single queue worker thread.
unsafe impl Send for MFlashKvHandle {}

impl MFlashKvHandle {
    pub fn open(
        gpu: i32,
        target_index: u32,
        qid: u32,
        device_path: &str,
        chunk_blocks: u32,
        explicit_lib_path: Option<&Path>,
    ) -> std::result::Result<Self, String> {
        let vt = bridge(explicit_lib_path)?;
        let c_dev = CString::new(device_path)
            .map_err(|_| format!("invalid NUL byte in MFlashKV device path '{device_path}'"))?;
        let raw = unsafe { (vt.open)(gpu, target_index, qid, c_dev.as_ptr(), chunk_blocks) };
        if raw.is_null() {
            return Err(format!(
                "mflashkv_bridge_open failed (gpu={gpu}, target={target_index}, qid={qid}, dev={device_path}, lib={})",
                vt.lib_path
            ));
        }
        Ok(Self { vt, raw })
    }

    #[inline]
    pub fn library_path(&self) -> &str {
        &self.vt.lib_path
    }

    pub fn configure_block_cache(&mut self, cache_mib: u64) -> std::result::Result<(), String> {
        let Some(func) = self.vt.configure_block_cache else {
            return Err(format!(
                "{} does not export mflashkv_bridge_configure_block_cache",
                self.vt.lib_path
            ));
        };
        let rc = unsafe { func(self.raw, cache_mib) };
        if rc != 0 {
            return Err(format!(
                "mflashkv_bridge_configure_block_cache({cache_mib} MiB) failed: rc={rc}"
            ));
        }
        Ok(())
    }

    pub fn gather_rows(
        &mut self,
        row_ids: &[i64],
        row_bytes: u32,
        rows_per_block: u32,
        base_lba: u64,
        out_rows: &mut [u8],
    ) -> std::result::Result<(), String> {
        let Some(func) = self.vt.gather_rows else {
            return Err(format!(
                "{} does not export mflashkv_bridge_gather_rows",
                self.vt.lib_path
            ));
        };
        let expected = row_ids
            .len()
            .checked_mul(row_bytes as usize)
            .ok_or_else(|| "gather_rows byte length overflow".to_string())?;
        if out_rows.len() < expected {
            return Err(format!(
                "gather_rows output buffer too small: {} < {expected}",
                out_rows.len()
            ));
        }
        if row_ids.is_empty() {
            return Ok(());
        }
        let n_rows = u32::try_from(row_ids.len())
            .map_err(|_| format!("gather_rows count {} exceeds u32::MAX", row_ids.len()))?;
        let rc = unsafe {
            func(
                self.raw,
                row_ids.as_ptr(),
                n_rows,
                row_bytes,
                rows_per_block,
                base_lba,
                out_rows.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("mflashkv_bridge_gather_rows failed: rc={rc}"));
        }
        Ok(())
    }

    /// # Safety
    /// Each address in `gpu_ptrs[i]` must point to a valid CUDA device buffer of at least
    /// `block_counts[i] * 4096` bytes on the device bound to this handle. `raw_cuda_stream`
    /// must be either null (default stream) or a valid raw `cudaStream_t`.
    pub unsafe fn read_slabs_gpu(
        &mut self,
        first_blocks: &[u64],
        block_counts: &[u32],
        gpu_ptrs: &[u64],
        raw_cuda_stream: *mut c_void,
        sync: bool,
    ) -> std::result::Result<(), String> {
        let n = first_blocks.len();
        if n != block_counts.len() || n != gpu_ptrs.len() {
            return Err("read_slabs_gpu slice length mismatch".to_string());
        }
        if n == 0 {
            return Ok(());
        }
        let n_u32 = u32::try_from(n).map_err(|_| format!("slab count {n} exceeds u32::MAX"))?;
        let rc = unsafe {
            (self.vt.read_slabs_gpu)(
                self.raw,
                first_blocks.as_ptr(),
                block_counts.as_ptr(),
                gpu_ptrs.as_ptr(),
                n_u32,
                raw_cuda_stream,
                c_int::from(sync),
            )
        };
        if rc != 0 {
            return Err(format!("mflashkv_bridge_read_slabs_gpu failed: rc={rc}"));
        }
        Ok(())
    }

    /// # Safety
    /// Each address in `gpu_ptrs[i]` must point to a valid CUDA device buffer of at least
    /// `block_counts[i] * 4096` bytes on the device bound to this handle. `raw_cuda_stream`
    /// must be either null (default stream) or a valid raw `cudaStream_t`.
    pub unsafe fn write_slabs_gpu(
        &mut self,
        first_blocks: &[u64],
        block_counts: &[u32],
        gpu_ptrs: &[u64],
        raw_cuda_stream: *mut c_void,
        fua: bool,
        sync: bool,
    ) -> std::result::Result<(), String> {
        let n = first_blocks.len();
        if n != block_counts.len() || n != gpu_ptrs.len() {
            return Err("write_slabs_gpu slice length mismatch".to_string());
        }
        if n == 0 {
            return Ok(());
        }
        let n_u32 = u32::try_from(n).map_err(|_| format!("slab count {n} exceeds u32::MAX"))?;
        let rc = unsafe {
            (self.vt.write_slabs_gpu)(
                self.raw,
                first_blocks.as_ptr(),
                block_counts.as_ptr(),
                gpu_ptrs.as_ptr(),
                n_u32,
                raw_cuda_stream,
                c_int::from(fua),
                c_int::from(sync),
            )
        };
        if rc != 0 {
            return Err(format!("mflashkv_bridge_write_slabs_gpu failed: rc={rc}"));
        }
        Ok(())
    }

    /// # Safety
    /// `raw_cuda_stream` must be null (default stream) or a valid raw `cudaStream_t`.
    pub unsafe fn sync_stream(
        &mut self,
        raw_cuda_stream: *mut c_void,
    ) -> std::result::Result<(), String> {
        let rc = unsafe { (self.vt.sync_stream)(self.raw, raw_cuda_stream) };
        if rc != 0 {
            return Err(format!("mflashkv_bridge_sync_stream failed: rc={rc}"));
        }
        Ok(())
    }

    pub fn read_host(
        &mut self,
        first_block: u64,
        block_count: u32,
        host_dst: &mut [u8],
    ) -> std::result::Result<(), String> {
        let need = (block_count as usize) * MFLASHKV_LBA_BYTES;
        if host_dst.len() < need {
            return Err(format!(
                "read_host buffer too small: {} < {need}",
                host_dst.len()
            ));
        }
        if block_count == 0 {
            return Ok(());
        }
        let rc = unsafe {
            (self.vt.read_host)(
                self.raw,
                first_block,
                block_count,
                host_dst.as_mut_ptr() as *mut c_void,
            )
        };
        if rc != 0 {
            return Err(format!("mflashkv_bridge_read_host failed: rc={rc}"));
        }
        Ok(())
    }

    pub fn write_host(
        &mut self,
        first_block: u64,
        block_count: u32,
        host_src: &[u8],
        fua: bool,
    ) -> std::result::Result<(), String> {
        let need = (block_count as usize) * MFLASHKV_LBA_BYTES;
        if host_src.len() < need {
            return Err(format!(
                "write_host buffer too small: {} < {need}",
                host_src.len()
            ));
        }
        if block_count == 0 {
            return Ok(());
        }
        let rc = unsafe {
            (self.vt.write_host)(
                self.raw,
                first_block,
                block_count,
                host_src.as_ptr() as *const c_void,
                c_int::from(fua),
            )
        };
        if rc != 0 {
            return Err(format!("mflashkv_bridge_write_host failed: rc={rc}"));
        }
        Ok(())
    }

    pub fn stats(&self) -> std::result::Result<MFlashKvStats, String> {
        let mut out = MFlashKvStats::default();
        let rc = unsafe { (self.vt.get_stats)(self.raw, &mut out) };
        if rc != 0 {
            return Err(format!("mflashkv_bridge_get_stats failed: rc={rc}"));
        }
        Ok(out)
    }

    pub fn reset_stats(&mut self) {
        unsafe { (self.vt.reset_stats)(self.raw) };
    }

    pub fn gather_stats(&self) -> std::result::Result<MFlashKvGatherStats, String> {
        let Some(func) = self.vt.get_gather_stats else {
            return Err(format!(
                "{} does not export mflashkv_bridge_get_gather_stats",
                self.vt.lib_path
            ));
        };
        let mut out = MFlashKvGatherStats::default();
        let rc = unsafe { func(self.raw, &mut out) };
        if rc != 0 {
            return Err(format!("mflashkv_bridge_get_gather_stats failed: rc={rc}"));
        }
        Ok(out)
    }

    pub fn reset_gather_stats(&mut self) {
        if let Some(func) = self.vt.reset_gather_stats {
            unsafe { func(self.raw) };
        }
    }
}

impl Drop for MFlashKvHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.vt.close)(self.raw);
            }
            self.raw = std::ptr::null_mut();
        }
    }
}
