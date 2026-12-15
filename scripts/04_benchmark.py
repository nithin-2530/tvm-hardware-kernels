"""04_benchmark.py
Standalone benchmark suite comparing TVM's default schedule against the
optimal 32x32 tiled, AVX2-vectorized, OpenMP-parallelized schedule.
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


def build_and_link(ir_mod, lib_name):
    compiled_mod = tvm.build(ir_mod, target=target)
    ext = ".dll" if sys.platform == "win32" else ".so"
    lib_path = os.path.join(tempfile.gettempdir(), f"{lib_name}{ext}")
    compiled_mod.export_library(lib_path)

    reloaded_mod = tvm.runtime.load_module(lib_path)
    try:
        return reloaded_mod["main"]
    except Exception:
        return reloaded_mod.get_function(lib_name)


A = te.placeholder((M, K), name="A", dtype="float32")
B = te.placeholder((K, N), name="B", dtype="float32")
k = te.reduce_axis((0, K), name="k")
C = te.compute((M, N), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="C")
prim_func = te.create_prim_func([A, B, C]).with_attr("global_symbol", "main")

func_default = build_and_link(tvm.IRModule({"main": prim_func}), "bench_default")

sch = s_tir.Schedule(prim_func)
block = sch.get_sblock("C")
i, j, k_loop = sch.get_loops(block)

yo, yi = sch.split(i, factors=[None, 32])
xo, xi = sch.split(j, factors=[None, 32])
ko, ki = sch.split(k_loop, factors=[None, 4])

sch.reorder(yo, xo, ko, yi, ki, xi)
sch.vectorize(xi)
sch.parallel(yo)

func_opt = build_and_link(sch.mod, "bench_optimized")

dev = tvm.runtime.cpu(0)
a_np = np.random.rand(M, K).astype("float32")
b_np = np.random.rand(K, N).astype("float32")

a_tvm = tvm.runtime.empty((M, K), "float32", dev).copyfrom(a_np)
b_tvm = tvm.runtime.empty((K, N), "float32", dev).copyfrom(b_np)
c_tvm = tvm.runtime.empty((M, N), "float32", dev)


def run_benchmark(func, warmup=10, num_runs=100):
    for _ in range(warmup):
        func(a_tvm, b_tvm, c_tvm)

    start = time.perf_counter()
    for _ in range(num_runs):
        func(a_tvm, b_tvm, c_tvm)
    elapsed_ms = (time.perf_counter() - start) * 1000 / num_runs

    gflops = (2 * M * N * K) / (elapsed_ms / 1000) / 1e9
    return elapsed_ms, gflops


print("\nRunning Benchmark Suite...")
ms_def, gf_def = run_benchmark(func_default, warmup=3, num_runs=10)
ms_opt, gf_opt = run_benchmark(func_opt, warmup=10, num_runs=100)

print("\n" + "=" * 50)
print("FINAL BENCHMARK REPORT")
print("=" * 50)
print(f"Algorithm : Matrix Multiplication ({M}x{N}x{K})")
print(f"Target    : {target.kind.name} (AVX2 Vectorization)")
print("-" * 50)
print(f"Default   : {ms_def:7.2f} ms | {gf_def:6.2f} GFLOPs")
print(f"Optimized : {ms_opt:7.2f} ms | {gf_opt:6.2f} GFLOPs")
print("-" * 50)
print(f"Speedup   : {ms_def / ms_opt:.2f}x")
print("=" * 50)
