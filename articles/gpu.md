# GPU Acceleration: Zero to First Matmul

``` r

library(amatrix)
```

The core package works on the CPU. With an accelerator installed, you
can allow single precision for an expression, an object or the whole
session. The planner chooses where to run each eligible operation.

The hardware examples below are for interactive use. Output depends on
your devices, installed add-ons, driver versions and calibration.

## How do I install a backend?

The backends ship from the `bbuchsbaum` R-universe. Install the core
package on its own for CPU work. On Apple Silicon, install MLX for dense
operations and add Metal for sparse products.

``` r

# Core package (CPU-only, no accelerator dependencies)
install.packages("amatrix", repos = c("https://bbuchsbaum.r-universe.dev", "https://cloud.r-project.org"))

# Apple Silicon
install.packages(c("amatrix.mlx", "amatrix.metal"),
                 repos = c("https://bbuchsbaum.r-universe.dev", "https://cloud.r-project.org"))
```

Pick the backend package that matches your machine:

| Backend package | Platform | You also need |
|:---|:---|:---|
| `amatrix.mlx` | macOS 14 or later, Apple Silicon | Nothing. The package contains MLX (a download of about 40 MB) |
| `amatrix.metal` | macOS | Nothing. Building from source needs the Xcode Command Line Tools |
| `amatrix.arrayfire` | any OS with ArrayFire \>= 3.8 | ArrayFire, installed before the package (see below) |
| `amatrix.opencl` | macOS, Linux and Windows | An OpenCL driver and CLBlast. Enable with `amatrix_use_gpu("opencl")` |

`amatrix.opencl` looks for CLBlast when it runs. If you don’t have it,
`amatrix.opencl::amatrix_install_clblast()` downloads the official build
on Windows, and on Linux and Macs with an Intel or AMD processor. On
other systems it tells you how to install it. On Apple Silicon, use
`brew install clblast`. Without CLBlast, dense products and linear
algebra stay on the CPU.

`amatrix.arrayfire` looks for ArrayFire when the package is built.
Install ArrayFire first, then install the package with
`type = "source"`. If ArrayFire is in an unusual place, set the
environment variable `ARRAYFIRE_PREFIX` to it. Enable the backend with
`amatrix_use_gpu("arrayfire")`. On Apple Silicon it uses ArrayFire’s CPU
runtime by default.

Update `amatrix` and its backends together. `amatrix` won’t use a
backend that doesn’t match it. The message, and the `reason` column of
[`amatrix_gpu_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md),
give the command that updates it.

The backends are at different stages:

- **Provisional** (`amatrix.mlx`, `amatrix.arrayfire`): these still need
  a longer run of clean nightly tests.
- **Experimental** (`amatrix.metal`, `amatrix.opencl`): these cover
  fewer operations or have been tested on less hardware.

So far, GPU speed and accuracy have been measured only on Apple
hardware.

## How can I accelerate existing Matrix code?

By default, computations use double precision on the CPU. On Apple
Silicon, you can allow float32 for one block. With the native MLX and
Metal packages installed, the first eligible operation can trigger a
device check in a separate process. The block below uses ordinary Matrix
inputs. No backend name or session-wide change is needed.

``` r

library(amatrix)
set.seed(752336)
S <- rsparsematrix(4096, 4096, nnz = 1000000L)
X <- Matrix(matrix(rnorm(4096 * 128), 4096), sparse = FALSE)
A <- Matrix(matrix(rnorm(1536^2), 1536), sparse = FALSE)
out <- with_amatrix(keep_classes = TRUE, precision = "fast", code = {
  list(sparse = S %*% X, dense = A %*% A)
})
stopifnot(identical(class(out$sparse), class(X)),
          identical(class(out$dense), class(A)))
```

When amatrix chooses MLX automatically, it can also select Metal for
large sparse products with a wide dense operand. On the test M3 Max the
sparse product used Metal and the dense product used MLX. A smaller
matrix or an unavailable device can lead to CPU execution. To check both
drivers in a fresh process from the source directory, run
`Rscript --vanilla -e 'source("tools/benchmark-matrix-routing.R")' --check-auto`
with the MLX and Metal probe variables unset.

Metal is considered once the sparse matrix has at least 500,000 stored
entries. The dense matrix also needs at least 64 columns (after any
transpose), or 512 rows if it is on the left. The final choice depends
on the dimensions, the transfer costs and any calibration on your
machine. If you choose a backend yourself, or a matrix is already on a
device, that takes priority.

You can define a function once in the block and reuse it with ordinary
inputs. Its operators retain the chosen precision after the block ends.

``` r

multiply <- with_amatrix(keep_classes = TRUE, precision = "fast",
                         code = function(x, y) x %*% y)
P <- multiply(S, X)
```

The result is readable as a Matrix object. A subsequent operation can
reuse an unread product on the device. Reading its values on the host,
editing a slot or changing its shape can end that reuse. Set
`options(amatrix.defer_host = FALSE)` for eager transfers.

## How do I enable a backend for the session?

Call
[`amatrix_use_gpu()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md)
to try the installed backends in order. It returns the first healthy GPU
backend name invisibly, or `FALSE` if none can be enabled. It leaves
precision unchanged, and strict work stays on the CPU. Use
`amatrix_use_gpu(precision = "fast")` to allow single precision for the
session. This affects
[`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md)
blocks that set no precision of their own and matrices you wrap
afterwards, but not plain Matrix code. Call
`amatrix_set_default_precision("strict")` to undo it. You can request a
particular backend, for example `amatrix_use_gpu("opencl")`. An explicit
backend choice prevents automatic switching between MLX and Metal.

Naming a backend sets a preference. It does not force every operation
onto the device. MLX still leaves sparse products and solves with few
right-hand sides to the CPU, because the transfer costs more than the
GPU saves.
[`amatrix_explain()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_explain.md)
shows the choice for a given operation.

``` r

enabled <- amatrix_use_gpu(precision = "fast")
amatrix_gpu_status()
```

Attaching the package does not probe the GPU. Suppress the startup
message with `suppressPackageStartupMessages(library(amatrix))`. To turn
it off for good, set `options(amatrix.quiet_startup = TRUE)` in your
`.Rprofile` or the environment variable `AMATRIX_QUIET=1`.

These options limit what `amatrix` looks for. Set them before you load
it:

- `options(amatrix.auto_probe = FALSE)` stops the automatic MLX check.
- `options(amatrix.disable_mlx = TRUE)` leaves out one backend. The
  others are `amatrix.disable_metal`, `amatrix.disable_opencl` and
  `amatrix.disable_arrayfire`.
- `options(amatrix.optional_backends = FALSE)` ignores every GPU
  backend.

## Am I actually on the GPU?

Use
[`amatrix_gpu_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)
to check whether each backend is installed, registered and available.
Read the `reason` column if a device is missing. It also reports a
backend that was built without its GPU library or for another version of
amatrix, with the command to update it. Availability alone does not tell
you where a specific operation ran. Check the `gpu` column for a
confirmed GPU. The ArrayFire driver currently confirms CUDA. An
unverified runtime cannot satisfy `"gpu-required"`.

Use
[`amatrix_trace()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md)
to inspect completed dispatches. Its `events` table distinguishes a
planned CPU step from a failed attempt and records `"unknown"` when the
driver cannot identify the execution device.

``` r

run <- amatrix_trace(with_amatrix(policy = "gpu", precision = "fast",
                                  wrap = "A", code = crossprod(A)))
run$events
```

[`amatrix_explain()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_explain.md)
prints a plan for wrapped inputs. Supply both operands so the planner
can account for shape and reuse.
[`amatrix_backend_plan()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_plan.md)
returns that information as a list. To see which device holds the
result, check residency before reading it on the host.

``` r

dense_input <- as_adgeMatrix(A, mode = "fast")
amatrix_explain(dense_input, "matmul", dense_input)
```

``` r

route <- with_amatrix(wrap = c("S", "X"), precision = "fast", code = {
  plan <- amatrix_backend_plan(S, "matmul", X)
  product <- S %*% X
  list(planned = plan$chosen, resident = amatrix_residency_info(product))
})
route$planned
route$resident$pinned_backend
```

## What does “fast” precision mean?

Fast precision allows float32 on a GPU. A CPU fallback uses double
precision. Use `mode = "exact"` on a wrapped object or
`precision = "strict"` in a block for double precision throughout.
Algorithms and BLAS libraries can differ in the order of operations,
even in double precision.

The GPU conformance tests generally use a tolerance of `1e-4`. Check the
error on representative data, especially for ill-conditioned problems.

``` r

A <- matrix(rnorm(2048 * 2048), 2048)
fast <- adgeMatrix(A, mode = "fast")
observed <- as.matrix(fast %*% fast)
reference <- A %*% A
sqrt(sum((observed - reference)^2) / sum(reference^2))
isTRUE(all.equal(observed, reference, tolerance = 1e-4))
```

## Why did my small matrix stay on the CPU?

Uploading inputs and downloading results can take longer than computing
a small product on the CPU. The decision depends on the shape of both
operands and whether the inputs are already on the GPU. Inspect the plan
for your machine.

``` r

small <- adgeMatrix(matrix(rnorm(64 * 64), 64), mode = "fast")
amatrix_explain(small, "crossprod")
```

The performance vignette covers crossover points and local calibration.
See
[`vignette("performance", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/performance.md).

## What happens when the GPU fails?

If a GPU operation falls back to the CPU after a device failure, check
the fallback log. A planned CPU operation on a small input does not
count as a fallback. Use
[`amatrix_fallback_log_reset()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_fallback_log_reset.md)
before a fresh run to make its results easier to identify.

``` r

amatrix_fallback_log()
amatrix_gpu_status()[, c("backend", "available", "health", "reason")]
```

For backends with an isolated first-use probe, a crash in the child
process disables that backend for the session. Inspect the reported
reason before retrying.

## When do objects share a device buffer?

Ordinary R assignment followed by replacement preserves the original.

``` r

before <- X[1, 1]
Y <- X
Y[1, 1] <- 999
stopifnot(identical(X[1, 1], before))
```

A
[`resident_handle()`](https://bbuchsbaum.github.io/amatrix/reference/resident_handle.md)
is mutable. When its source is already resident on the chosen backend,
the handle reuses the same buffer. An in-place write then changes the
values seen through that source and its aliases. This example requires
MLX.

``` r

X <- adgeMatrix(A, mode = "fast")
X <- amatrix_bind_resident(X, "mlx")

h <- resident_handle(X, backend = "mlx")
am_ewise_inplace(h, 2, "*")            # doubles the buffer in place

isTRUE(all.equal(as.matrix(X)[1, 1], 2 * A[1, 1], tolerance = 1e-4))
#> [1] TRUE
```

After a write like this, read the matrix with
[`as.matrix()`](https://rdrr.io/r/base/matrix.html) or
[`amatrix_materialize_host()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_materialize_host.md).
The slot `X@x` can still hold the old values.

For an independent copy, create a handle from a plain matrix with
`resident_handle(A, backend = "mlx")`. That call uploads a fresh buffer
owned by the handle.

## Where next?

- [`vignette("amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/amatrix.md)
  – the getting-started workflow
  ([`adgeMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/adgeMatrix.md),
  [`am_many_lm()`](https://bbuchsbaum.github.io/amatrix/reference/am_many_lm.md))
- [`vignette("matrix-code")`](https://bbuchsbaum.github.io/amatrix/articles/matrix-code.md)
  – blocks, loops and classes in existing Matrix code
- [`vignette("performance")`](https://bbuchsbaum.github.io/amatrix/articles/performance.md)
  – when the GPU actually wins, and how to calibrate
- [`?amatrix_use_gpu`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md)
  and
  [`?amatrix_gpu_status`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)
  – enablement and diagnostics
- [`?amatrix_explain`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_explain.md)
  – per-operation dispatch reasoning
- [`?resident_handle`](https://bbuchsbaum.github.io/amatrix/reference/resident_handle.md)
  – the mutable device-resident path for iterative code
