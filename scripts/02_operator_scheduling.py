"""02_operator_scheduling.py
Detailed manual TensorIR (s_tir) operator scheduling:
- 32x32 loop tiling (L1 cache locality)
- Loop reordering (yo -> xo -> ko -> yi -> ki -> xi)
- Inner reduction unrolling (ki)
- SIMD vectorization (AVX2 ymm registers on xi)
- Multi-core OpenMP parallelization (yo)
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
    reloaded = tvm.runtime.load_module(lib_path)
    try:
        return reloaded["main"]
    except Exception:
        return reloaded.get_function(lib_name)


A = te.placeholder((M, K), name="A", dtype="float32")
B = te.placeholder((K, N), name="B", dtype="float32")
k = te.reduce_axis((0, K), name="k")
C = te.compute((M, N), lambda i, j: te.sum(A[i, k] * B[k, j], axis=k), name="C")
prim_func = te.create_prim_func([A, B, C]).with_attr("global_symbol", "main")

func_default = build_and_link(tvm.IRModule({"main": prim_func}), "sched_default")

sch = s_tir.Schedule(prim_func)
block = sch.get_sblock("C")
i, j, k_loop = sch.get_loops(block)

yo, yi = sch.split(i, factors=[None, 32])
xo, xi = sch.split(j, factors=[None, 32])
ko, ki = sch.split(k_loop, factors=[None, 4])

sch.reorder(yo, xo, ko, yi, ki, xi)
sch.unroll(ki)
sch.vectorize(xi)
sch.parallel(yo)

func_opt = build_and_link(sch.mod, "sched_optimized")

dev = tvm.runtime.cpu(0)
a_np = np.random.rand(M, K).astype("float32")
b_np = np.random.rand(K, N).astype("float32")

a_tvm = tvm.runtime.empty((M, K), "float32", dev).copyfrom(a_np)
b_tvm = tvm.runtime.empty((K, N), "float32", dev).copyfrom(b_np)
c_tvm = tvm.runtime.empty((M, N), "float32", dev)


def benchmark(func, warmup=10, runs=100):
    for _ in range(warmup):
        func(a_tvm, b_tvm, c_tvm)
    start = time.perf_counter()
    for _ in range(runs):
        func(a_tvm, b_tvm, c_tvm)
    elapsed_ms = ((time.perf_counter() - start) / runs) * 1000
    gflops = (2 * M * N * K) / (elapsed_ms / 1000) / 1e9
    return elapsed_ms, gflops


ms_def, gf_def = benchmark(func_default, warmup=3, runs=10)
ms_opt, gf_opt = benchmark(func_opt, warmup=10, runs=100)

print("\nPerformance Results")
print(f"Default   : {ms_def:7.2f} ms | {gf_def:6.2f} GFLOPs")
print(f"Optimized : {ms_opt:7.2f} ms | {gf_opt:6.2f} GFLOPs")
print(f"Speedup   : {ms_def / ms_opt:.2f}x")

np.testing.assert_allclose(c_tvm.numpy(), a_np @ b_np, rtol=1e-4)
print("Correctness verified")
