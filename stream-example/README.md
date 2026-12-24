# Blood kernels on an MLX stream

This optional Apple Silicon example builds `blood_ops`, a Python extension for
inference. It uses the active Python environment's MLX 0.32.5 and nanobind 3.1.0.
It does not link the standalone `libblood_mlx` or open a second command queue.

From the `blood-mlx` root, with Blood 0.0.22, CMake 3.25+, Clang and Python
3.11–3.13 on PATH:

```sh
python -m pip install mlx==0.32.5 nanobind==3.1.0
cmake -S stream-example -B build/stream -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(python -c 'import sys; print(sys.executable)')"
cmake --build build/stream --parallel 4
MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 PYTHONPATH=build/stream python stream-example/check.py
```

`primitive.cpp` owns the MLX primitive, allocation and array bindings. It calls
`kernels.blood` at evaluation time for the Metal source and dispatch geometry.
The callback borrows its context only for that call. MLX records dependencies,
retains the allocations and submits the work. There is no CPU readback or fence
wait inside the primitive. Like other lazy MLX operations, evaluate the result
with `mx.eval` before stopping a timer. The first evaluation compiles the shader.

The three operations accept aligned, row-contiguous tensors with nonempty rows
and a last dimension divisible by four. The application must supply valid route
indices. Invalid indices produce NaNs for the affected row. All operations run
on the current GPU stream and return a lazy array.

| Operation | Inputs | Output |
| --- | --- | --- |
| `combine(x, order, scores)` | FP16 or BF16 `[8*T,1,D]`, U32 `[8*T]`, FP32 `[...,8]` with `T` rows | Eight weighted expert rows per token, shape `scores.shape[:-1] + (D,)` |
| `reduce9(residual, contrib, order)` | FP16 or BF16 `[T,D]`, preweighted BF16 `[9*T,D]`, U32 `[9*T]` | Residual plus eight routed and one shared contribution, `[T,D]` |
| `gate(gate, up)` | Same shape and dtype, FP16 or BF16 | `silu(gate) * up` with intermediate rounding in the input dtype |

These are experimental forward primitives. CPU evaluation, automatic differentiation,
distributed execution and batching transforms are outside the example. Rebuild
and test after changing MLX or nanobind: the adapter uses MLX C++ backend headers.
