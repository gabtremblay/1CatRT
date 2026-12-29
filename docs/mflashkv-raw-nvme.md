# Raw NVMe Engram & Cold KV Setup (MFlashKV)

This guide explains how to dedicate a spare NVMe SSD to **MFlashKV** (`/dev/mflashkv_target`) for **DeepSeek-V4.1** on 1CatRT:

- **Partition B (`195.32 GiB`, read-only):** DeepSeek-V4.1 Engram tables (Layers 1 & 14) stored directly on raw 4 KiB NVMe LBAs (`15 × 264 B` rows per LBA) with zero filesystem overhead and an optional host-RAM block cache.
- **Partition C (remaining SSD capacity, writable):** GPU-Direct L3 Cold KV prefix store (`ONECAT_COLD_KV_MFLASHKV=1`), which automatically sizes itself to the drive's capacity (~217 GiB on a 500 GB SSD, ~694 GiB on a 1 TB SSD).

> **WARNING — Dedicated Spare SSD Only**
> `mflashkv_target.ko` unbinds the target NVMe controller from Linux's `nvme` driver and issues raw LBA I/O directly to namespace 1. **Never target your OS or data drive.** Always match the spare SSD by **serial number** and verify it has zero active mounts or swap partitions.

---

## 1. Prerequisites

- Linux x86-64 host with kernel headers matching `uname -r` and `getconf PAGESIZE` returning `4096`.
- A **dedicated, unmounted spare NVMe SSD** (at least **500 GB** for Engram + ~217 GiB Cold KV; **1 TB+** recommended for ~694 GiB+ Cold KV). DRAM-less SSDs with **HMB** (Host Memory Buffer) are supported via `enable_hmb=1`.
- CUDA 12.8+ toolkit (host or container) for building `libmflashkv_cuda.a` and `libmflashkv_bridge.so` (`sm_70` for Tesla V100).

Identify your spare SSD's serial number and confirm it has no mounted partitions:

```bash
lsblk -o NAME,SIZE,MODEL,SERIAL,MOUNTPOINTS
for c in /sys/class/nvme/nvme*; do
  echo "$(basename "$c"): bdf=$(cat "$c/address") serial=$(tr -d '[:space:]' < "$c/serial") model=$(tr -d '[:space:]' < "$c/model")"
done
```

---

## 2. Build & Load `mflashkv_target.ko`

Clone and build the SM70-compatible MFlashKV fork (`MFlashKV-PLE-sm70-plus`):

```bash
git clone https://github.com/inscora-oss/MFlashKV-PLE-sm70-plus.git /path/to/MFlashKV-PLE-sm70
cd /path/to/MFlashKV-PLE-sm70
make target TRANSPORT=local
modinfo -F vermagic target/mflashkv_target.ko   # must match `uname -r`
```

Create a safe loader script (e.g., `/usr/local/sbin/mflashkv-target-load.sh`) that matches by **serial number**, refuses mounted/swap devices, unbinds from `nvme`, and loads `mflashkv_target.ko`:

```bash
#!/usr/bin/env bash
set -euo pipefail

SERIAL=${MFLASHKV_SERIAL:?set MFLASHKV_SERIAL to your spare SSD serial}
KO=${MFLASHKV_KO:-/path/to/MFlashKV-PLE-sm70/target/mflashkv_target.ko}
DEV=/dev/mflashkv_target
NVME_CLASS=0x010802

die() { echo "mflashkv-target: $*" >&2; exit 1; }

[ -e "$DEV" ] && { echo "mflashkv-target: $DEV already present"; exit 0; }
grep -q "^mflashkv_target " /proc/modules && die "module loaded but $DEV missing; check dmesg"
[ -f "$KO" ] || die "module not found: $KO"
[ "$(modinfo -F vermagic "$KO" | cut -d' ' -f1)" = "$(uname -r)" ] \
  || die "rebuild $KO for kernel $(uname -r)"

bdf=
for ctrl in /sys/class/nvme/nvme*; do
  [ -r "$ctrl/serial" ] || continue
  [ "$(tr -d '[:space:]' < "$ctrl/serial")" = "$SERIAL" ] || continue
  name=$(basename "$ctrl")
  if grep -q "^/dev/${name}n" /proc/mounts /proc/swaps; then
    die "$name (serial $SERIAL) is mounted or swap; refusing to unbind"
  fi
  bdf=$(cat "$ctrl/address")
  echo "$bdf" > /sys/bus/pci/drivers/nvme/unbind
  break
done

if [ -z "$bdf" ]; then
  free=()
  for dev in /sys/bus/pci/devices/*; do
    [ "$(cat "$dev/class")" = "$NVME_CLASS" ] && [ ! -e "$dev/driver" ] && free+=("$(basename "$dev")")
  done
  [ "${#free[@]}" -eq 1 ] || die "no NVMe controller with serial $SERIAL"
  bdf=${free[0]}
fi

insmod "$KO" bdfs="$bdf" serials="$SERIAL" enable_hmb=1 shadow_db=1 queue_count=8 queue_depth=256 hbm=0

for _ in $(seq 1 50); do
  [ -e "$DEV" ] && { echo "mflashkv-target: $DEV ready ($bdf)"; exit 0; }
  sleep 0.2
done
die "$DEV did not appear; check dmesg | grep -i mflashkv"
```

Load it and verify HMB + queues in `dmesg`:

```bash
sudo MFLASHKV_SERIAL=<YOUR_SPARE_SSD_SERIAL> /usr/local/sbin/mflashkv-target-load.sh
sudo dmesg | grep -i mflashkv | tail -n 10
ls -l /dev/mflashkv_target
```

Key module parameters for 4×V100 PCIe hosts:
- `enable_hmb=1`: allocates NVMe Host Memory Buffer (up to 64 MiB) for DRAM-less SSDs.
- `shadow_db=1`: exposes host-DRAM shadow doorbells for kernels/drivers without `cudaHostRegisterIoMemory`.
- `queue_count=8 queue_depth=256 hbm=0`: creates 8 DRAM-staged NVMe queue pairs matching `DEPTH=256` in the CUDA library.

---

## 3. Build `libmflashkv_bridge.so` (ABI Lockstep)

`mflashkv_target.ko` and `libmflashkv_bridge.so` **must be built from the same MFlashKV revision** (ABI version must match; e.g., ABI 7 on `MFlashKV-PLE-sm70-plus` after the unified `mflashkv/io.hpp` refactor).

1. Build the static CUDA local NVMe library (`ARCH=sm_70`, `DEPTH=256`):

```bash
cd /path/to/MFlashKV-PLE-sm70
make cuda-local ARCH=sm_70 DEPTH=256 CUDA=/usr/local/cuda -j"$(nproc)"
```

2. Build `libmflashkv_bridge.so` against the same tree (ensure `-DMFLASHKV_BACKEND_CUDA` is passed when compiling against `include/mflashkv/io.hpp`):

```bash
cd /path/to/mflashkv-bridge
make MFLASHKV_ROOT=/path/to/MFlashKV-PLE-sm70 MFLASHKV_ARCH=sm_70 MFLASHKV_DEPTH=256 CUDA=/usr/local/cuda
```

> **Container glibc note:** If you serve `onecat` inside a Docker container (e.g., Ubuntu 22.04 or 24.04), build `libmflashkv_cuda.a` and `libmflashkv_bridge.so` inside the same base image (or an older glibc base) so `dlopen` resolves cleanly at runtime.

3. Optional raw NVMe sanity check (**writes to LBA 0 — run only on an empty drive before packing Partition A**):

```bash
/path/to/MFlashKV-PLE-sm70/build/cuda-local/sm_70/d256/bench_local 0 0 4 64
```

> **PCIe throughput note:** A single-GPU `bench_local` run is bounded by that GPU's PCIe link (for example, ~6.5–6.7 GB/s on a V100 PCIe Gen3 x8 lane even on a Gen5 x4 SSD). Aggregate multi-GPU Cold KV + Engram traffic across a Gen4 x16 switch uplink can still utilize the full Gen5 x4 SSD bandwidth.

---

## 4. Raw NVMe 4 KiB LBA Partition Layout

1CatRT enforces a strict non-overlapping LBA layout on `/dev/mflashkv_target`:

| Partition | LBA Range (4 KiB blocks) | Size | Mode | Contents |
|---|---:|---:|---|---|
| **A** | `0 .. 16,777,215` | `64.00 GiB` | Reserved / RO | Optional external PLE partition (protected from Engram & Cold KV writes) |
| **B** | `16,777,216 .. 67,978,741` | `195.32 GiB` | Read-only | DeepSeek-V4.1 Engram Layer 1 (`25,600,412` LBAs) + Layer 14 (`25,601,113` LBAs) |
| **C** | `68,157,440 .. end` | Drive remainder | Read/Write | GPU-Direct Cold KV prefix store (`ONECAT_COLD_KV_MFLASHKV=1`) |

Inside Partition B, each 4 KiB LBA packs **15 consecutive Engram rows** (`15 × 264 B = 3,960 B` + `136 B` zero pad), where each row is `256 B` FP8 E4M3 codes followed by `8 B` F8_E8M0 scales. Runtime lookup is O(1) with zero index table:

- `lba = layer_base_lba + (row_id / 15)`
- `byte_offset = (row_id % 15) * 264`

---

## 5. Pack DeepSeek-V4.1 Engram onto Raw NVMe

1CatRT provides a pure-Rust raw-NVMe packer built directly into `onecat engram`. It accepts **either** a HuggingFace DeepSeek-V4.1 checkpoint directory **or** a directory of already-extracted POSIX `engram-01.rows` / `engram-14.rows` sidecars.

### Option A: Pack Directly from a Local HuggingFace Checkpoint

```bash
LD_LIBRARY_PATH=/path/to/1CatRT/build/cpp:/path/to/mflashkv \
ONECAT_MFLASHKV_LIB=/path/to/mflashkv/libmflashkv_bridge.so \
onecat engram \
  --model /path/to/DeepSeek-V4.1-Flash \
  --out /path/to/engram_nvme \
  --mflashkv-device /dev/mflashkv_target \
  --mflashkv-base-lba 16777216 \
  --mflashkv-gpu 0 \
  --mflashkv-qid 1
```

This streams Layers 1 & 14 in 64 MiB batches directly onto `/dev/mflashkv_target`, writes:

- `/path/to/engram_nvme/engram_hash.safetensors`
- `/path/to/engram_nvme/engram_small.safetensors`
- `/path/to/engram_nvme/engram_nvme_manifest.json`

and automatically verifies the `first`, `mid`, and `last` LBA CRC32 spot-checks plus byte-exact `mflashkv_bridge_gather_rows` readback.

### Option B: Repack from Existing POSIX Sidecars (`engram-XX.rows`)

If you previously ran `onecat engram --model ... --out /path/to/engram_posix` and already have `engram-01.rows`, `engram-14.rows`, `engram_hash.safetensors`, and `engram_small.safetensors`:

```bash
LD_LIBRARY_PATH=/path/to/1CatRT/build/cpp:/path/to/mflashkv \
ONECAT_MFLASHKV_LIB=/path/to/mflashkv/libmflashkv_bridge.so \
onecat engram \
  --model /path/to/engram_posix \
  --out /path/to/engram_nvme \
  --mflashkv-device /dev/mflashkv_target
```

### Option C: Dry-Run / File-Backed Test (No Raw NVMe Needed)

To test the exact 4 KiB LBA format and manifest without root or `/dev/mflashkv_target`:

```bash
onecat engram \
  --model /path/to/DeepSeek-V4.1-Flash \
  --out /path/to/engram_test \
  --mflashkv-lba-file /path/to/engram_test/engram.lba
```

### Low-Disk-Space Tip

Each DeepSeek-V4.1 Engram safetensors shard (`model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors`) is `94.56 GiB`. If your OS drive has limited free space (< 200 GiB):

- Pack one layer at a time (or stream-download shard 47, pack Layer 1, delete shard 47, then download shard 48 and pack Layer 14).
- If downloading with `hf_xet`, point `HF_XET_CACHE` to a RAM `tmpfs` (e.g., `/tmp/hf_xet` with `HF_XET_CHUNK_CACHE_SIZE_BYTES=8589934592`) so Xet chunk cache does not double disk usage alongside the active shard.

---

## 6. Serve DeepSeek-V4.1 with MFlashKV Engram + Cold KV

When running inside Docker, pass `/dev/mflashkv_target`, `SYS_RAWIO`, and unlimited `memlock`:

```bash
docker run -d --name onecat-dsv41 \
  --gpus all --ipc=host --network=host \
  --device /dev/mflashkv_target:/dev/mflashkv_target \
  --cap-add SYS_RAWIO --cap-add IPC_LOCK \
  --ulimit memlock=-1:-1 \
  -v /path/to/1CatRT:/src \
  -v /path/to/mflashkv:/mflashkv:ro \
  -v /path/to/engram_nvme:/engram:ro \
  -e LD_LIBRARY_PATH=/src/build/cpp:/mflashkv \
  -e ONECAT_MFLASHKV_LIB=/mflashkv/libmflashkv_bridge.so \
  -e ONECAT_ENGRAM_DIR=/engram \
  -e ONECAT_COLD_KV_MFLASHKV=1 \
  -e RUST_LOG=info \
  nvidia/cuda:12.9.1-devel-ubuntu24.04 \
  /src/crates/target/release/onecat serve \
    --model /src/packs/dsv41_exl3_25bpw_tp4 \
    --served-name deepseek-v41 \
    --host 0.0.0.0 --port 8080 \
    --mtp-steps 2 --prefill-chunk 12288 --max-concurrency 16 \
    --l3-nvme-gb 0 --hicache-gb 0
```

### Runtime Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `ONECAT_MFLASHKV_LIB` | auto-discovered | Explicit path to `libmflashkv_bridge.so` |
| `ONECAT_ENGRAM_DIR` | model/pack dir | Directory containing `engram_nvme_manifest.json`, `engram_small.safetensors` (or `engram_vram_heads.safetensors`), and `engram_hash.safetensors` |
| `ONECAT_ENGRAM_HASH_PATH` | `<ONECAT_ENGRAM_DIR>/engram_hash.safetensors` | Override path to `engram_hash.safetensors` |
| `ONECAT_ENGRAM_MFLASHKV_CACHE_MIB` | `4096` | Optional 2-way host-RAM 4 KiB block cache in MiB (`0` disables caching) |
| `ONECAT_ENGRAM_MFLASHKV_QID` | `1` | NVMe queue ID for read-only Engram gathers |
| `ONECAT_COLD_KV_MFLASHKV` | `0` | Set `1` to enable GPU-Direct Partition C Cold KV on `/dev/mflashkv_target` |
| `ONECAT_COLD_KV_MFLASHKV_QID` | `2` | NVMe queue ID for Partition C Cold KV |
| `ONECAT_COLD_KV_MFLASHKV_BASE_LBA` | `68157440` | Partition C base LBA (strictly clamped `>= 68,157,440` to protect Partitions A & B) |
| `ONECAT_COLD_KV_MFLASHKV_MAX_GIB` | `0` (full drive) | Optional cap in GiB on Partition C Cold KV capacity |

At startup, confirm both backends mounted cleanly in the server logs:

- `mounted DeepSeek-V4.1 MFlashKV raw NVMe Engram backend (row_bias=0, 0 GiB mandatory RAM)` (for layers `1` and `14`)
- Partition C Cold KV reporting usable capacity matching `(block_count - 68,157,440) × 4 KiB`

<!-- Modified by 1CatAI for the 1CatRT distribution. See LICENSE and NOTICE. -->
