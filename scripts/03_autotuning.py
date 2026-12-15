"""03_autotuning.py
Custom Grid-Search Auto-Tuner for minimal TVM Unity (0.24.dev0) builds
where auto_scheduler / meta_schedule are omitted.
Evaluates tile sizes {16x16, 32x32, 64x64} directly on target hardware.
"""

import os
import sys
import tempfile
import time
import numpy as np
import tvm
from tvm import te
import tvm.s_tir as s_tir

print(f"TVM Version: {tvm.__version__}")
M, N, K = 512, 512, 512
target = tvm.target.Target({"kind": "llvm", "mcpu": "core-avx2"})

A = te.placeholder((M, K), name="A", dtype="float32")
B = te.placeholder((K, N), name="B", dtype="float32")
k = te.reduce_axis((0, K), name="k")


def create_workload():
    C = te.compute((M, N), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="C")
    return te.create_prim_func([A, B, C]).with_attr("global_symbol", "main")


a_np = np.random.rand(M, K).astype("float32")
b_np = np.random.rand(K, N).astype("float32")


def tune_and_benchmark(tile_size):
    print(f"\n[Testing Tile Size: {tile_size}x{tile_size}]")
    prim_func = create_workload()
    sch = s_tir.Schedule(prim_func)
    block = sch.get_sblock("C")
    i, j, k_loop = sch.get_loops(block)

    yo, yi = sch.split(i, factors=[None, tile_size])
    xo, xi = sch.split(j, factors=[None, tile_size])
    ko, ki = sch.split(k_loop, factors=[None, 4])

    sch.reorder(yo, xo, ko, yi, ki, xi)
    sch.vectorize(xi)
    sch.parallel(yo)

    compiled_mod = tvm.build(sch.mod, target=target)
    ext = ".dll" if sys.platform == "win32" else ".so"
    lib_path = os.path.join(tempfile.gettempdir(), f"tune_tile_{tile_size}{ext}")
    compiled_mod.export_library(lib_path)

    reloaded_mod = tvm.runtime.load_module(lib_path)
    try:
        func = reloaded_mod["main"]
    except Exception:
        func = reloaded_mod.get_function(f"tune_tile_{tile_size}")

    dev = tvm.runtime.cpu(0)
    a_tvm = tvm.runtime.empty((M, K), "float32", dev).copyfrom(a_np)
    b_tvm = tvm.runtime.empty((K, N), "float32", dev).copyfrom(b_np)
    c_tvm = tvm.runtime.empty((M, N), "float32", dev)

    for _ in range(5):
        func(a_tvm, b_tvm, c_tvm)

    start = time.perf_counter()
    num_runs = 30
    for _ in range(num_runs):
        func(a_tvm, b_tvm, c_tvm)
    elapsed = (time.perf_counter() - start) / num_runs

    gflops = (2 * M * N * K) / elapsed / 1e9
    np.testing.assert_allclose(c_tvm.numpy(), a_np @ b_np, rtol=1e-4)
    print(f"Latency: {elapsed * 1000:7.2f} ms | {gflops:6.2f} GFLOPs")
    return gflops, func


tile_sizes_to_test = [16, 32, 64]
best_gflops = 0.0
best_tile = 0

print("Starting Custom Grid Search Tuner...")
for tile in tile_sizes_to_test:
    gflops, _ = tune_and_benchmark(tile)
    if gflops > best_gflops:
        best_gflops = gflops
        best_tile = tile

print("\n" + "=" * 40)
print("Tuning Complete!")
print(f"Optimal Tile Size : {best_tile}x{best_tile}")
print(f"Peak Performance  : {best_gflops:.2f} GFLOPs")
print("=" * 40)
