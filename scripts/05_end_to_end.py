"""05_end_to_end.py
Bare-metal operator fusion (Dense + Bias + ReLU) in Tensor Expression (TE).
Uses sch.compute_inline() to fuse BiasAdd into ReLU and applies the optimal
32x32 tiling + AVX2 vectorization + OpenMP parallelization schedule.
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

# 1. Define Neural Network Layer (Dense + Bias + ReLU)
print("Constructing Fused Neural Network Layer...")
Data = te.placeholder((M, K), name="Data", dtype="float32")
Weights = te.placeholder((K, N), name="Weights", dtype="float32")
Bias = te.placeholder((N,), name="Bias", dtype="float32")
k = te.reduce_axis((0, K), name="k")

Dense = te.compute((M, N), lambda i, j: te.sum(Data[i, k] * Weights[k, j], axis=k), name="Dense")
Dense_Bias = te.compute((M, N), lambda i, j: Dense[i, j] + Bias[j], name="Dense_Bias")
ReLU = te.compute(
    (M, N),
    lambda i, j: tvm.tir.max(Dense_Bias[i, j], tvm.tir.const(0.0, "float32")),
    name="ReLU",
)

prim_func = te.create_prim_func([Data, Weights, Bias, ReLU]).with_attr("global_symbol", "main")
ir_mod = tvm.IRModule({"main": prim_func})

# 2. Hardware Scheduling & Operator Fusion
sch = s_tir.Schedule(ir_mod)
sch.compute_inline(sch.get_sblock("Dense_Bias"))

block_dense = sch.get_sblock("Dense")
i, j, k_loop = sch.get_loops(block_dense)

yo, yi = sch.split(i, factors=[None, 32])
xo, xi = sch.split(j, factors=[None, 32])
ko, ki = sch.split(k_loop, factors=[None, 4])

sch.reorder(yo, xo, ko, yi, ki, xi)
sch.vectorize(xi)
sch.parallel(yo)

# 3. Compile via .so Linker
target = tvm.target.Target({"kind": "llvm", "mcpu": "core-avx2"})
compiled_mod = tvm.build(sch.mod, target=target)

ext = ".dll" if sys.platform == "win32" else ".so"
lib_path = os.path.join(tempfile.gettempdir(), f"fused_layer{ext}")
compiled_mod.export_library(lib_path)
loaded_lib = tvm.runtime.load_module(lib_path)
func_opt = loaded_lib["main"]
print("Fused model compiled and linked!")

# 4. Inference Benchmark & Verification
dev = tvm.runtime.cpu(0)
d_np = np.random.rand(M, K).astype("float32")
w_np = np.random.rand(K, N).astype("float32")
b_np = np.random.rand(N).astype("float32")

d_tvm = tvm.runtime.empty((M, K), "float32", dev).copyfrom(d_np)
w_tvm = tvm.runtime.empty((K, N), "float32", dev).copyfrom(w_np)
b_tvm = tvm.runtime.empty((N,), "float32", dev).copyfrom(b_np)
out_tvm = tvm.runtime.empty((M, N), "float32", dev)

print("\nRunning Inference Benchmark...")
for _ in range(10):
    func_opt(d_tvm, w_tvm, b_tvm, out_tvm)

num_runs = 100
start = time.perf_counter()
for _ in range(num_runs):
    func_opt(d_tvm, w_tvm, b_tvm, out_tvm)
elapsed_ms = ((time.perf_counter() - start) / num_runs) * 1000

gflops = (2 * M * N * K) / (elapsed_ms / 1000) / 1e9

expected = np.maximum((d_np @ w_np) + b_np, 0)
np.testing.assert_allclose(out_tvm.numpy(), expected, rtol=1e-4)

print("\n" + "=" * 50)
print("FUSED LAYER PIPELINE COMPLETE")
print("=" * 50)
print("Architecture : MatMul -> Bias -> ReLU")
print(f"Latency      : {elapsed_ms:.2f} ms")
print(f"Throughput   : {gflops:.2f} GFLOPs")
print("=" * 50)
