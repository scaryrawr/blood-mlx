# blood-mlx

An opt-in Blood package for [MLX](https://github.com/ml-explore/mlx), using
[MLX C at c7fb744](https://github.com/ml-explore/mlx-c/tree/c7fb7448013aa46ca8bc7b229426728433255377) with MLX v0.32.5.
It supports owned, two-dimensional `f32`, `f16`, `bf16` and `u32` arrays,
lazy operations on CPU or Metal, and row-major bulk transfers.

## Run on Apple silicon

Requires Blood 0.0.22, CMake 3.25+, and Xcode with the Metal toolchain available
(`xcrun -find metal`). CMake fetches the native sources on the first build. The
native build defaults to Blood's macOS 15.0 deployment target; set
`CMAKE_OSX_DEPLOYMENT_TARGET` explicitly in CMake if you need a different target.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --target blood_mlx --parallel 8
blood test --engine native
blood run mlx_demo.main
```

The demo multiplies a 2×3 matrix by a 3×2 matrix on the GPU, evaluates the graph,
and checks all four output values. It prints `MLX GPU result: [58, 64; 139, 154]`
on success. The native dylib and its Metal kernels live in `mlx/.native/`.
Executables built this way load the dylib from the checkout's absolute path;
reconfigure and rebuild after moving the checkout.

## CI and hardware validation

Pushes and pull requests use Linux for Blood checks and the dispatch geometry
test. Run **Check bindings** manually for a single Apple silicon macOS job.
It builds both examples and runs hardware tests when Metal is available.
Select **Require a Metal device** to fail if the runner has no GPU.
For hardware validation on a local Mac, build both examples and run:

```sh
export MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1
blood test --engine native --release
blood run mlx_demo.main
PYTHONPATH=build/stream python stream-example/check.py
```

### Blood upgrades and the pre-commit hook

Configure the staged release-pin check once per clone (Git 2.54 or later):

```sh
git config --local hook.blood-pin.event pre-commit
git config --local hook.blood-pin.command 'python3 scripts/check_blood_pin.py'
```

When upgrading Blood, update `toolchain` in both `workspace.blood` and
`stream-example/workspace.blood`, the version and all three archive checksums in
`.github/blood-compiler.env` (from the release's `SHA256SUMS.txt`), and the Blood
requirements in both READMEs. Stage these files together: the hook reads the Git
index, not unstaged edits. CI runs the same check even without the hook installed.
To check unstaged edits, run `python3 scripts/check_blood_pin.py --worktree`.
Run the guard's regression tests with `python3 -m unittest discover -s tests -v`.

## Use in a local Blood workspace

Vendor the **full checkout** in your workspace and build the native library
there. For example, with the checkout at `vendor/blood-mlx`, run:

```sh
cmake -S vendor/blood-mlx -B build/blood-mlx -DCMAKE_BUILD_TYPE=Release
cmake --build build/blood-mlx --target blood_mlx --parallel 8
```

Add `vendor/blood-mlx/mlx` to `Workspace.members` and
`Dep { name: "mlx", allow_ffi: true }` to the consuming package. Fetching the
`mlx` directory as a Blood `.Git` dependency is unsupported: Blood doesn't run
the native build, and the generated dylib and Metal kernels aren't checked in.

[`example/package.blood`](example/package.blood) shows how a workspace member
opts in with `allow_ffi: true`. Its entry point provides `mlx.Runtime`; helpers
that operate on arrays declare `needs { mlx.Runtime }`.

```blood
priv fn multiply() -> f32 needs { mlx.Runtime } fails { mlx.Error } {
    let a = mlx.Array.from_f32([1.0, 2.0], 1, 2)?
    defer mlx.Array.release(move a)
    let b = mlx.Array.from_f32([3.0, 4.0], 2, 1)?
    defer mlx.Array.release(move b)
    let result = a.matmul(b, .Gpu)?
    defer mlx.Array.release(move result)
    let output: [f32; 1] = [0.0]
    result.copy_to(mut output)?
    output[0]
}
```

`from_f32` copies its input. Operations borrow their operands; the resulting
graph keeps its own references, so input handles may be released before
evaluation. Use `eval()` to wait explicitly or `copy_to()` to evaluate and copy
into an exactly sized buffer. Keep lazy graphs on the OS thread that built
them; MLX's default streams are thread-affine.

## Dtypes and bulk transfers

`mlx.Buffer.new(rows, cols, dtype)` allocates exclusive, zeroed MLX storage.
`mlx.Buffer.into_array(move buffer)` transfers it without copying. Call
`mlx.Buffer.release(move buffer)` on abandonment or failure. `array.share()`
evaluates and returns an independent read-only `mlx.SharedBuffer`; release it
with `mlx.SharedBuffer.release(move values)` after its last use. These owners
and `Array` expose `len()` in elements and `dtype()`; `dtype.itemsize()` is
the byte width. Array dimensions are positive `i32` values.

| `mlx.DType` | Blood slice | `Array` constructor | `Buffer` write | `SharedBuffer` read | `Array` readback |
| --- | --- | --- | --- | --- | --- |
| `.F32` | `[f32]` | `from_f32` | `write_f32` | `read_f32` | `copy_to` |
| `.F16` | `[f16]` | `from_f16` | `write_f16` | `read_f16` | `copy_to_f16` |
| `.BF16` | `[u16]` | `from_bf16_bits` | `write_bf16_bits` | `read_bf16_bits` | `copy_to_bf16_bits` |
| `.U32` | `[u32]` | `from_u32` | `write_u32` | `read_u32` | `copy_to_u32` |

Each slice transfer makes one native call. Constructors take `(values, rows,
cols)` and copy the input. `copy_to*` takes `(mut output)` and evaluates as
needed. Both require exactly `rows * cols` elements (`LengthMismatch`).
`write_*` takes `(offset, values)` and `read_*` takes `(offset, mut output)`.
Their `u64` offsets count **elements** from the start of the matrix, in row-major
order. An empty range at the end is valid. Invalid ranges fail with `OutOfBounds`
before copying. Slices are borrowed only for the call. No host pointer is exposed.

The `bf16` methods preserve native-endian bfloat16 bits, including NaN payloads.
For numeric conversion, use `array.astype(dtype, device)`; for example, convert
to `.F32` before `copy_to`. `add` supports all four dtypes. `matmul` supports
the three floating types; `.U32` fails with `UnsupportedDType`. Both operations
require equal operand dtypes and preserve that dtype. Mixed operands and
incorrectly typed accessors fail with `DTypeMismatch { expected, actual }`.
`share_f32()` and `copy_to()` accept only `.F32`.

```blood
priv fn half_input() -> mlx.Array needs { mlx.Runtime } fails { mlx.Error } {
    let b = mlx.Buffer.new(2, 2, .F16)?
    errdefer mlx.Buffer.release(move b)
    b.write_f16(1, [1.0, 2.0, 3.0])?
    mlx.Buffer.into_array(move b)
}

priv fn last_row() -> f32 needs { mlx.Runtime } fails { mlx.Error } {
    let a = half_input()?
    defer mlx.Array.release(move a)
    let product = a.matmul(a, .Gpu)?
    defer mlx.Array.release(move product)
    let values = product.share()?
    defer mlx.SharedBuffer.release(move values)
    let row: [f16; 2] = [0.0; 2]
    values.read_f16(2, mut row)?
    row[1].to_f32()
}
```

### Existing f32 API

`F32Buffer.new` allocates a zeroed, row-major matrix directly in MLX's shared
Metal storage. Write elements by flat index, then consume the buffer to make an
`Array`. This transfers exclusive access without copying or borrowing a Blood
allocation. To abandon construction, call `mlx.F32Buffer.release(move buffer)`.

```blood
priv fn doubled() -> f32 needs { mlx.Runtime } fails { mlx.Error } {
    let buffer = mlx.F32Buffer.new(1, 2)?
    buffer.set(1, 7.0)
    let input = mlx.F32Buffer.into_array(move buffer)
    defer mlx.Array.release(move input)
    let sum = input.add(input, .Gpu)?
    defer mlx.Array.release(move sum)
    let values = sum.share_f32()?
    defer mlx.SharedF32.release(move values)
    values.get(1)
}
```

`share_f32()` waits for evaluation and retains an independent MLX reference.
The original array may be released immediately. `get` and `set` trap on indices
outside `0..rows*cols` and make one native call per element. For bulk transfers
use `F32Buffer.write(offset, values)` and `SharedF32.read(offset, mut output)`.
Sharing fails with
`Backend` if storage is not row-contiguous. The zero-copy guarantee covers
construction and shared access; MLX operations may allocate their own outputs.

### External Metal writers

While constructing a new `Buffer` or `F32Buffer`, call `buffer.metal_buffer()` on the
mutable owner to borrow an opaque `id<MTLBuffer>` (`std.ffi.Ptr<u8>`). Bind it
at `buffer.byte_offset()` on the buffer's own device. Write only the logical
`rows * cols * dtype.itemsize()` bytes (four bytes per `F32Buffer` element),
even if the allocation is larger. The handle does
not transfer ownership. Never release it or use it after consuming `buffer`.

MLX uses untracked resources. The caller must enforce exclusive access and
synchronize external commands; the raw handle can escape Blood's borrow checks.
Keep `buffer` alive and avoid `set`, `into_array`, `release` and other accesses
while the writer is active. Order dependent GPU passes with the appropriate
Metal barriers, fences or events. Before handing storage to MLX, commit and
wait for all external work to complete successfully (for example,
`waitUntilCompleted` followed by a `Completed` status check). `into_array`
does not wait on other queues. If encoding or execution fails, wait for any
submitted commands to finish, then release the buffer using its owning type.

The native roundtrip test reads an evaluated MLX GPU product, blits it into
a fresh `F32Buffer` on a separate Metal queue, waits for completion, then
passes the buffer to `into_array` for a second MLX GPU operation.

### External Metal readers

For native Metal readers, `values.metal_buffer()` borrows an `id<MTLBuffer>`
as `std.ffi.Ptr<u8>`. Bind at `values.byte_offset()` and read only
`values.len() * values.dtype().itemsize()` bytes (`values.len() * 4` for
`SharedF32`). Use the matching shader element type. Never write through or
release that pointer. Keep
`values` alive until all external command buffers finish; retaining only the
Metal object does not prevent MLX from reusing its allocation. The native
bridge relies on the pinned MLX C private array helpers and MLX's Metal
allocator. Recheck pointer identity and lifetime tests when updating them.

### Run on an existing Python MLX stream

The [stream example](stream-example/) shows how to put Blood-dispatched Metal
kernels inside a lazy Python MLX graph. It uses the Python installation's MLX
library and command encoder directly. Build it independently of the standalone
MLX C library.
