# Mapping Neural Networks to Optimized Hardware Kernels Using Apache TVM

Hardware-aware kernel optimization experiments using **Apache TVM Unity (`0.24.dev0`)** targeting an x86-64 CPU with AVX2/FMA (`core-avx2`). Starting from TVM's unscheduled 512×512×512 `float32` GEMM baseline (~2.02 GFLOPs), manual TensorIR (`s_tir`) scheduling, a lightweight grid-search tile tuner, and `Dense + Bias + ReLU` operator fusion bring throughput up to **144.26 GFLOPs (71.50x speedup)**.

## What's Inside
- `scripts/01_basic_tvm_intro.py` — Default vs. 32×32 tiled + vectorized + parallel GEMM schedule with NumPy accuracy check (`rtol=1e-4`)
- `scripts/02_operator_scheduling.py` — Step-by-step `s_tir` schedule: 32×32 L1 tiling, loop reordering (`yo -> xo -> ko -> yi -> ki -> xi`), inner reduction unrolling (`ki`), AVX2 vectorization (`xi`), and OpenMP threading (`yo`)
- `scripts/03_autotuning.py` — Custom grid-search harness evaluating `{16x16, 32x32, 64x64}` tile sizes directly on hardware
- `scripts/04_benchmark.py` — Standalone benchmark comparing default vs. optimal `32x32` schedule
- `scripts/05_end_to_end.py` — `Dense + Bias + ReLU` layer in Tensor Expression with `sch.compute_inline()` folding `Dense_Bias` into the `ReLU` loop to avoid writing an intermediate BiasAdd buffer to DRAM

## Environment & Testbed
- **TVM:** `0.24.dev0` (Unity, minimal LLVM source build)
- **Python / OS:** Python `3.12.3` on Ubuntu 24.04 LTS
- **CPU / Target:** Intel Core i5-1235U (10 cores / 12 threads, AVX2 + FMA, `{"kind": "llvm", "mcpu": "core-avx2"}`)

## Measured Results (`512x512x512` FP32)

| Script | Configuration | Latency (ms) | Throughput (GFLOPs) | Speedup vs. Default |
| :--- | :--- | :---: | :---: | :---: |
| `01_basic_tvm_intro.py` | Default | 122.45 | 2.19 | 1.00x |
| `01_basic_tvm_intro.py` | 32×32 Tiled + AVX2 + OpenMP | 1.88 | 142.45 | ~65.0x |
| `02_operator_scheduling.py` | Default | 133.18 | 2.02 | 1.00x |
| `02_operator_scheduling.py` | 32×32 + Unroll + AVX2 + OpenMP | 2.09 | 128.60 | 63.81x |
| `04_benchmark.py` | Default | 133.05 | 2.02 | 1.00x |
| `04_benchmark.py` | **32×32 Tiled + AVX2 + OpenMP** | **1.86** | **144.26** | **71.50x** |

### Tile Size Grid Search (`03_autotuning.py`)

| Tile Size | Working Set | Latency (ms) | Throughput (GFLOPs) | Notes |
| :---: | :---: | :---: | :---: | :--- |
| `16x16` | ~3 KB | 2.42 | 111.08 | Underutilizes vector/cache bandwidth |
| **`32x32`** | **~12 KB** | **2.04** | **131.51** | **Fits cleanly inside L1 data cache** |
| `64x64` | ~49 KB | 2.30 | 116.47 | Exceeds L1 cache capacity |

### Fused `Dense + Bias + ReLU` (`05_end_to_end.py`)
- **Schedule:** `sch.compute_inline(sch.get_sblock("Dense_Bias"))` + 32×32 tiling, AVX2 vectorization, and OpenMP parallelization on `Dense`
- **Measured Throughput:** **118.59 GFLOPs** (verified against NumPy)

## Notes on TVM Unity `0.24.dev0` Build
A few workarounds were needed for our minimal source build of TVM Unity:
1. **Export/reload linking:** Compiled modules are exported to a shared library via `export_library(...)` and reloaded with `tvm.runtime.load_module()` to avoid JIT symbol-resolution issues in the Unity FFI runtime.
2. **Schedulable TIR API:** Uses `tvm.s_tir.Schedule` and `sch.get_sblock(...)` instead of the older `get_block(...)` API.
3. **Custom grid search & TE construction:** `auto_scheduler` / `meta_schedule` were absent in the minimal build, and a `BlockBuilder` attribute bug in the `0.24.dev0` Relax PyTorch importer blocked `torch.fx` import, so the grid-search tuner and `Dense + Bias + ReLU` layer were built directly in `te` and `s_tir`.

## Running the Scripts
Requires Apache TVM (`0.24.dev0` / Unity) built with LLVM in your Python environment, plus NumPy (`pip install -r requirements.txt`).

```bash
chmod +x run_all.sh
./run_all.sh
```

## Authors
- **K. Nithin Rohit** (`B23EE1030`) — Electrical Engineering, IIT Jodhpur
- **Vasu Kodati** (`B23EE1079`) — Electrical Engineering, IIT Jodhpur

Licensed under the [MIT License](LICENSE).
