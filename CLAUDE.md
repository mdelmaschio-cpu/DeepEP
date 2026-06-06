# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repository Is

DeepEP is a CUDA/C++ communication library for Mixture-of-Experts (MoE) expert parallelism. It implements high-throughput all-to-all GPU kernels for dispatching tokens to experts and combining results, targeting NVLink (intranode) and RDMA (internode) networks with optional FP8 support. The Python API wraps a PyTorch `CUDAExtension` via pybind11.

**Hardware targets**: Ampere (SM80, A100) and Hopper (SM90, H800).

**Performance benchmarks** (H800, CX7 IB 400 Gb/s RDMA, DeepSeek-V3/R1 settings):

| Mode | Direction | EP Size | Bottleneck bandwidth |
|---|---|---|---|
| Intranode (NVLink) | Dispatch | 8 | 153 GB/s |
| Intranode (NVLink) | Combine | 8 | 158 GB/s |
| Internode (RDMA) | Dispatch | 16–64 | 43–58 GB/s |
| Low-latency (RDMA) | Dispatch | 8–256 | ~40–98 GB/s, 77–194 µs |
| Low-latency (RDMA) | Combine | 8–256 | ~39–127 GB/s, 114–369 µs |

## Build

```bash
# Build in-place (requires NVSHMEM for internode/low-latency features)
NVSHMEM_DIR=/path/to/nvshmem python setup.py build

# After build, symlink the compiled .so into the package directory
ln -s build/lib.*/deep_ep_cpp.*.so .

# Install as a wheel
bash install.sh
```

NVSHMEM can also be provided via the `nvidia.nvshmem` pip package; if `NVSHMEM_DIR` is unset, `setup.py` will auto-detect it. If neither is available, a warning is printed and only intranode kernels are compiled.

Key environment variables that affect what gets compiled:

| Variable | Effect |
|---|---|
| `NVSHMEM_DIR` | Path to NVSHMEM; required for internode and low-latency kernels |
| `TORCH_CUDA_ARCH_LIST` | GPU architectures (default `'9.0'` for H800; use `'8.0'` for A100) |
| `DISABLE_SM90_FEATURES` | Set to `1` for A100 builds (disables SM90+ PTX instructions, FP8, TMA, cluster launch) |
| `DISABLE_AGGRESSIVE_PTX_INSTRS` | Set to `1` to disable `.L1::no_allocate` PTX load/store tricks; auto-set to `1` for non-SM90 builds |
| `TOPK_IDX_BITS` | `32` or `64` for expert index width (default `64`) |

**Important**: `DISABLE_SM90_FEATURES=1` implies `DISABLE_NVSHMEM` (no RDMA). Internode and low-latency kernels require SM90. `DISABLE_AGGRESSIVE_PTX_INSTRS` is automatically forced to `1` when `TORCH_CUDA_ARCH_LIST` is not exactly `9.0`.

Without `NVSHMEM_DIR`, only intranode kernels (`intranode.cu`) are compiled; `internode.cu` and `internode_ll.cu` are excluded.

The `csrc/CMakeLists.txt` is for debugging only and is not the standard build path.

**Package version**: `1.2.1` + git short hash suffix, defined in `setup.py`.

## Lint and Format

```bash
# Install linting tools
pip install -r requirements-lint.txt

# Format files changed relative to origin/main
bash format.sh

# Check formatting only (used in CI)
bash format.sh --check
```

Three tools are enforced: `yapf` (Python), `ruff` (Python linting), `clang-format` (C++/CUDA). CI runs on every push and PR via `.github/workflows/format.yml`. Column limit is 140 for both Python and C++.

`pyproject.toml` configures `yapf` (PEP8 style, 140 col) and `ruff` (pycodestyle + Pyflakes + bugbear + simplify rules). `deep_ep/__init__.py` is excluded from ruff linting.

## Tests

Tests require a configured distributed environment. Edit `tests/utils.py` `init_dist()` to match your cluster before running:

```bash
python tests/test_intranode.py    # NVLink-only, single node
python tests/test_internode.py    # Multi-node RDMA + NVLink
python tests/test_low_latency.py  # Inference low-latency kernels
```

Tests use PyTorch distributed (NCCL backend) and are driven by `MASTER_ADDR`, `MASTER_PORT`, `WORLD_SIZE`, and `RANK` environment variables.

`tests/utils.py` provides shared helpers:
- `bench(fn, warmup, iters)` — microbenchmark with L2 flush between iterations
- `bench_kineto(fn, ...)` — CUDA profiling via Kineto
- `calc_diff(a, b)` — tensor comparison metric (max relative difference)
- `per_token_cast_to_fp8()` / `per_token_cast_back()` — FP8 cast utilities
- `inplace_unique()` — deduplicate expert selections in-place
- `create_grouped_scores()` — simulate group-limited gating
- `hash_tensor()` — deterministic result validation hash
- `init_dist()` — distributed init (edit `MASTER_ADDR`/`MASTER_PORT` for your cluster)

## Architecture

### Three Kernel Families

The library exposes three distinct communication paths, each in its own `.cu` file:

1. **`csrc/kernels/intranode.cu`** — NVLink only, single node. Highest throughput (~153–158 GB/s on H800). Used for training/prefill when all ranks are on one node. Supports up to `NUM_MAX_NVL_PEERS=8` peers.

2. **`csrc/kernels/internode.cu`** — Hybrid NVLink + RDMA across nodes. Implements the asymmetric-bandwidth forwarding algorithm from DeepSeek-V3: tokens travel over NVLink within the RDMA sender's local group, then cross nodes via RDMA. Used for training/prefill with EP across multiple nodes. Supports up to `NUM_MAX_RDMA_PEERS=20` RDMA peers.

3. **`csrc/kernels/internode_ll.cu`** — Low-latency pure-RDMA path. Targets inference decoding (<200 µs). Supports hook-based communication–computation overlap (SM-free recv) and double-batch overlapping, and is CUDA graph compatible. Also uses NVLink for intranode transfers within this path.

### File Tree

```
deep_ep/                         ← Python package
  __init__.py      (8 lines)     ← Re-exports Buffer, EventOverlap, Config, topk_idx_t
  buffer.py       (704 lines)    ← Buffer class: dispatch/combine API, config maps
  utils.py        (103 lines)    ← EventOverlap wrapper, NVLink topology validation
      ↓ pybind11
csrc/
  deep_ep.cpp    (1893 lines)    ← Python bindings & Buffer C++ implementation
  deep_ep.hpp     (300 lines)    ← Buffer class declaration, SharedMemoryAllocator
  config.hpp      (195 lines)    ← Config struct, LowLatencyBuffer/Layout structs
  event.hpp        (42 lines)    ← EventHandle (shared CUDA event wrapper)
      ↓ CUDA kernels
csrc/kernels/
  api.cuh         (350 lines)    ← All kernel function declarations (namespaced)
  configs.cuh      (90 lines)    ← Compile-time constants, NVSHMEM/FP8 includes, topk_idx_t
  exception.cuh    (63 lines)    ← EPException, CUDA_CHECK, EP_HOST_ASSERT, EP_DEVICE_ASSERT
  launch.cuh      (135 lines)    ← SETUP_LAUNCH_CONFIG, LAUNCH_KERNEL, SWITCH_* macros
  utils.cuh       (640 lines)    ← Device utilities: fencing, PTX loads/stores, VecInt<>
  buffer.cuh      (131 lines)    ← Device-side Buffer<>, AsymBuffer<>, SymBuffer<> templates
  ibgda_device.cuh(506 lines)    ← InfiniBand GPUDirect Async NVSHMEM primitives
  runtime.cu       (98 lines)    ← Device init and barrier synchronization
  layout.cu       (153 lines)    ← Dispatch layout computation (token → rank/expert mapping)
  intranode.cu   (1103 lines)    ← NVLink all-to-all kernels
  internode.cu   (2377 lines)    ← Hybrid RDMA+NVLink kernels
  internode_ll.cu(1292 lines)    ← Low-latency RDMA kernels
tests/
  utils.py                       ← Test helpers (bench, calc_diff, FP8, init_dist)
  test_intranode.py              ← Single-node NVLink tests and benchmarks
  test_internode.py              ← Multi-node RDMA+NVLink tests
  test_low_latency.py            ← Low-latency inference path tests
```

### Python Buffer Class (`deep_ep/buffer.py`)

`Buffer` is the sole user-facing class. It owns the GPU communication buffers and selects the appropriate kernel family based on topology.

**Constructor parameters**:

| Parameter | Default | Purpose |
|---|---|---|
| `group` | — | `dist.ProcessGroup` for the EP ranks |
| `num_nvl_bytes` | `0` | NVLink buffer size per rank |
| `num_rdma_bytes` | `0` | RDMA buffer size (use `get_low_latency_rdma_size_hint()` to compute) |
| `low_latency_mode` | `False` | Enable low-latency RDMA path |
| `num_qps_per_rank` | `24` | RDMA QP count; must equal number of local experts in low-latency mode |
| `allow_nvlink_for_low_latency_mode` | `True` | Enable NVLink traffic in low-latency path (incompatible with hook-based overlap on PCIe) |
| `allow_mnnvl` | `False` | Allow multi-node NVLink |
| `use_fabric` | `False` | Use Fabric API instead of CUDA IPC for shared memory |
| `enable_shrink` | `False` | Allocate mask buffer to support dynamic rank masking (shrink mode) |
| `explicitly_destroy` | `False` | If `True`, caller must call `buffer.destroy()` instead of relying on destructor |
| `comm` | `None` | `mpi4py.MPI.Comm` as an alternative to `group` |

**Key API methods**:

- `Buffer.set_num_sms(n)` — class-level static; sets SM count for high-throughput kernels. Must be even. Default is 20.
- `Buffer.get_low_latency_rdma_size_hint(tokens, hidden, num_ranks, num_experts)` — compute minimum RDMA buffer size.
- `get_dispatch_layout(topk_idx, num_experts, ...)` — must be called before `dispatch()`; returns `(num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, event)`.
- `dispatch(x, handle, ...)` — auto-routes to intranode or internode based on topology. Accepts BF16 tensor or `(FP8_tensor, scale_tensor)` tuple.
- `combine(x, handle, ...)` — auto-routes to intranode or internode.
- `internode_dispatch()` / `internode_combine()` — explicit internode path.
- `low_latency_dispatch()` / `low_latency_combine()` — explicit low-latency RDMA path.
- `clean_low_latency_buffer()` — zero-init buffers; must be called once before the first iteration.
- `low_latency_update_mask_buffer()` / `low_latency_query_mask_buffer()` / `low_latency_clean_mask_buffer()` — dynamic rank masking (requires `enable_shrink=True`).
- `capture()` — static; captures a `torch.cuda.current_stream()` event, returns `EventOverlap`.
- `get_comm_stream()` — returns the internal communication `torch.cuda.Stream`.
- `get_local_buffer_tensor(dtype, size, offset, use_rdma_buffer)` — expose raw buffer as a tensor.
- `destroy()` — explicit resource release (requires `explicitly_destroy=True`).

**Config maps** (`get_dispatch_config` / `get_combine_config`): pre-tuned `Config` objects keyed by EP rank count. Supported sizes: `{2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 144, 160}`. These methods `assert` that `num_ranks` is in the map — if you add a new EP size, add entries to **both** maps.

`Config` struct signature: `Config(num_sms, num_stages, num_tokens_per_tile, num_channels, num_scale_tokens)`.

### Memory Model

- **Intranode**: IPC-shared GPU memory accessed peer-to-peer via NVLink. `SharedMemoryAllocator` in `deep_ep.hpp` abstracts CUDA IPC vs. Fabric API (`use_fabric=True`) allocation.
- **Internode**: NVSHMEM symmetric heap for RDMA; IPC shared buffers for local NVLink forwarding.
- **Low-latency**: Dual-buffered symmetric NVSHMEM allocation (`LowLatencyLayout` in `config.hpp`) with separate odd/even send and receive buffers for overlap. The `LowLatencyBuffer` struct in `config.hpp` holds pointers and sizes for each half.

### Compile-time Constants (`csrc/kernels/configs.cuh`)

| Constant | Value | Meaning |
|---|---|---|
| `NUM_MAX_NVL_PEERS` | 8 | Max NVLink peers |
| `NUM_MAX_RDMA_PEERS` | 20 | Max RDMA peers |
| `NUM_WORKSPACE_BYTES` | 32 MB | Per-rank scratch space |
| `NUM_MAX_LOCAL_EXPERTS` | 1024 | Max local experts per rank |
| `NUM_BUFFER_ALIGNMENT_BYTES` | 128 | Buffer alignment |
| `NUM_CPU_TIMEOUT_SECS` | 100 | Spin-wait timeout (10 in fast-debug) |
| `NUM_TIMEOUT_CYCLES` | 200G | GPU timeout cycles |

### NVSHMEM Environment Variables (set in `Buffer.__init__`)

When RDMA is used, the Python constructor sets these before NVSHMEM initializes:

| Env var | Value | Purpose |
|---|---|---|
| `NVSHMEM_DISABLE_P2P` | `0` or `1` | NVLink in low-latency mode |
| `NVSHMEM_IB_ENABLE_IBGDA` | `1` | Enable InfiniBand GPUDirect Async |
| `NVSHMEM_IBGDA_NUM_RC_PER_PE` | `num_qps_per_rank` | RC QPs per rank |
| `NVSHMEM_QP_DEPTH` | `1024` (default) | QP depth (must exceed in-flight WRs) |
| `NVSHMEM_MAX_TEAMS` | `7` | Reduce GPU memory use |
| `NVSHMEM_DISABLE_NVLS` | `1` | Disable NVLink SHArP |
| `NVSHMEM_CUMEM_GRANULARITY` | `2^29` (512 MB) | Memory granularity |
| `NVSHMEM_DISABLE_MNNVL` | `1` | Disable multi-node NVLink (unless `allow_mnnvl=True`) |

### Key Conventions

- All C++ assertions use `EP_HOST_ASSERT` / `EP_DEVICE_ASSERT` macros from `exception.cuh`. Do not use raw `assert`.
- `topk_idx_t` (`deep_ep.topk_idx_t`) is the expert-index dtype; it resolves to `torch.int64` by default but can be `torch.int32` if compiled with `TOPK_IDX_BITS=32`. Always use `deep_ep.topk_idx_t` for `topk_idx` tensors, not a hardcoded dtype.
- CUDA event-based synchronization is wrapped in `EventHandle` (C++) and `EventOverlap` (Python). Do not use raw `torch.cuda.Event` in new code — use these wrappers to stay compatible with CUDA graph capture.
- When adding new kernel configurations, add entries to **both** `get_dispatch_config` and `get_combine_config` maps in `buffer.py`, keyed by EP rank count.
- `Buffer.num_sms` must be even (`set_num_sms` asserts this). It is a class-level global — changing it affects all `Buffer` instances.
- If `explicitly_destroy=False` (default), resources are freed in the C++ destructor. Set `explicitly_destroy=True` and call `buffer.destroy()` explicitly if Python exception handling hangs on teardown.
- `enable_shrink=True` allocates a mask buffer that allows dynamically masking out ranks (failure recovery). Use with `low_latency_update/query/clean_mask_buffer()`.
- Kernel namespaces in `api.cuh`: `intranode::`, `internode::`, `internode_ll::`, `layout::`.
- Kernel launch for SM90 uses `cudaLaunchKernelEx` with cluster config (`SETUP_LAUNCH_CONFIG` / `LAUNCH_KERNEL` macros in `launch.cuh`). SM80 falls back to `<<<>>>` syntax. Do not bypass these macros.
- `SWITCH_RANKS`, `SWITCH_RDMA_RANKS`, `SWITCH_TYPES`, `SWITCH_HIDDEN` macros in `launch.cuh` expand template specializations for supported configurations. When adding support for a new rank count or hidden dimension, add a case to the relevant `SWITCH_*` macro.
- FP8 dispatch uses `torch.float8_e4m3fn` data with `torch.float` scale tensors of shape `[num_tokens, hidden // 128]`. This requires SM90 and `hidden` divisible by 128.
