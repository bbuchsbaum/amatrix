# GPU Acceleration: Zero to First Matmul

``` r

library(amatrix)
```

`amatrix` runs on the CPU unless you do two things: install a GPU
package, and allow single precision. The GPU packages calculate in
single precision, so `amatrix` normally waits until you say that is
acceptable. A few functions are [exceptions](#wrap-a-matrix). This
article shows how to allow it, how to check that the GPU was used, and
what to do if it wasn’t.

The GPU examples aren’t run when this page is built, because most build
machines have no GPU. The output shown was recorded on an Apple M3 Max
with `amatrix.mlx` and `amatrix.metal` installed.

## How do I install GPU support?

On a Mac with Apple Silicon:

``` r

install.packages(c("amatrix", "amatrix.mlx", "amatrix.metal"),
                 repos = c("https://bbuchsbaum.r-universe.dev", "https://cloud.r-project.org"))
```

`amatrix.mlx` handles dense matrices and `amatrix.metal` handles large
sparse products. Nothing else is needed. For other GPUs, see [OpenCL and
ArrayFire](#what-about-other-gpus) below.

Update `amatrix` and its GPU packages together. `amatrix` won’t use a
GPU package that doesn’t match it, and tells you which command updates
it.

## How do I send work to the GPU?

There are three ways. Choose by the kind of code you have.

| Your code | Use |
|:---|:---|
| Already uses Matrix objects, and you want the same classes back | A `with_amatrix(keep_classes = TRUE, precision = "fast", ...)` block |
| Uses the same matrix several times, or starts from plain R matrices | `adgeMatrix(m, mode = "fast")`, then ordinary calls |
| Is a script or session where single precision is always fine | `amatrix_use_gpu(precision = "fast")` once, **plus** one of the two above |

### Put a calculation in a block

``` r

library(amatrix)
set.seed(1)
M <- Matrix(matrix(rnorm(2048^2), 2048), sparse = FALSE)

G <- with_amatrix(keep_classes = TRUE, precision = "fast", code = crossprod(M))
```

Both arguments matter. Without `keep_classes = TRUE` (or `wrap`), the
block only changes default settings, and `crossprod(M)` still runs in
Matrix. Without `precision = "fast"`, it runs in `amatrix` but on the
CPU.

`keep_classes` works on Matrix objects. For plain R matrices, name them
in `wrap` instead. The result is then an `amatrix` object:

``` r

m <- as.matrix(M)
G <- with_amatrix(wrap = "m", precision = "fast", code = crossprod(m))
```

### Wrap a matrix

You don’t need a block. Wrap the matrix once, and ordinary calls on it
can use the GPU:

``` r

A <- adgeMatrix(m, mode = "fast")
G <- crossprod(A)
P <- A %*% m
```

Only one of the two matrices in a product has to be wrapped. For a
sparse matrix, use `as_adgCMatrix(S, mode = "fast")`.
[`as.matrix()`](https://rdrr.io/r/base/matrix.html) turns a dense result
back into a plain matrix.

Most of the package’s own functions, such as
[`am_many_lm()`](https://bbuchsbaum.github.io/amatrix/reference/am_many_lm.md)
and
[`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md),
also follow the matrix you give them. Pass a wrapped matrix if you want
them to use the GPU.

**Some functions also accept a plain matrix.**
[`am_block_lanczos()`](https://bbuchsbaum.github.io/amatrix/reference/am_block_lanczos.md),
[`am_block_svd()`](https://bbuchsbaum.github.io/amatrix/reference/am_block_lanczos.md),
[`am_irlba()`](https://bbuchsbaum.github.io/amatrix/reference/am_irlba.md),
[`am_irlba_native()`](https://bbuchsbaum.github.io/amatrix/reference/am_irlba_native.md)
and
[`am_sinkhorn()`](https://bbuchsbaum.github.io/amatrix/reference/am_sinkhorn.md)
have their own `mode` argument. Set `mode = "fast"` to allow single
precision for one call. Otherwise they follow the block or the session.
A block with `precision = "strict"` always keeps them on the CPU.

### Change the default for the session

``` r

amatrix_use_gpu(precision = "fast")

G <- with_amatrix(keep_classes = TRUE, code = crossprod(M))  # can use the GPU
G <- crossprod(adgeMatrix(m))                                # can use the GPU
G <- crossprod(M)                                            # still runs in Matrix
```

This changes the default for blocks, and for matrices you wrap
afterwards. It does **not** change plain Matrix or base R code. Without
`precision = "fast"`,
[`amatrix_use_gpu()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md)
turns the GPU on but leaves the precision alone, so the work stays on
the CPU. To go back, call `amatrix_set_default_precision("strict")`.

### What each call does

We traced
[`crossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
on a 2048 × 2048 matrix. `M` is a Matrix object and `m` is a plain R
matrix.

| Call | Where it ran |
|:---|:---|
| `crossprod(M)` | Matrix, on the CPU |
| `with_amatrix(precision = "fast", code = crossprod(M))` | Matrix, on the CPU |
| `with_amatrix(keep_classes = TRUE, code = crossprod(M))` | `amatrix`, on the CPU |
| `with_amatrix(keep_classes = TRUE, precision = "fast", code = crossprod(M))` | **GPU** |
| `with_amatrix(keep_classes = TRUE, precision = "fast", code = crossprod(m))` | Base R, on the CPU |
| `with_amatrix(wrap = "m", precision = "fast", code = crossprod(m))` | **GPU** |
| `crossprod(adgeMatrix(m))` | `amatrix`, on the CPU |
| `crossprod(adgeMatrix(m, mode = "fast"))` | **GPU** |
| `amatrix_use_gpu(precision = "fast")`, then `crossprod(M)` | Matrix, on the CPU |
| `amatrix_use_gpu(precision = "fast")`, then `crossprod(adgeMatrix(m))` | **GPU** |

A matrix wrapped in double precision stays in double precision, even in
a block with `precision = "fast"`. Wrap it again with `mode = "fast"` to
change that.

## Did it run on the GPU?

Wrap the call in
[`amatrix_trace()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md).
It runs the code once and lists the operations that `amatrix` carried
out:

``` r

run <- amatrix_trace(crossprod(adgeMatrix(m, mode = "fast")))
run$events
#>          op backend device     path precision success reason
#> 1 crossprod     mlx    gpu resident      fast    TRUE   <NA>
```

The result of the code is in `run$value`. Read the table like this:

- **`device` is `gpu`:** it ran on the GPU.
- **`device` is `cpu`:** look at `reason`. `strict input` means that
  single precision wasn’t allowed. A size limit means that `amatrix`
  expected the CPU to be faster.
- **No rows:** `amatrix` recorded nothing. Usually the call went to
  Matrix or base R, so check it against the table above.
  [`?amatrix_trace`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md)
  lists the few functions that aren’t recorded.
- **`device` is `unknown`:** the GPU package couldn’t say where it ran.

Some work stays on the CPU even when the GPU package does it. For
example, MLX computes the QR factorization in
`am_many_lm(method = "qr")` on the CPU, while the products in the
default `method = "normal"` can use the GPU.

[`amatrix_gpu_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)
shows which GPU packages are installed and working. Its `reason` column
says what’s wrong if one isn’t. In the `gpu` column, `TRUE` means a
confirmed GPU.
[`amatrix_explain()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_explain.md)
prints the plan for an operation without running it.

Metal can be listed as not registered or not available even though it
works. `amatrix` loads it when it reaches the first large sparse
product, so you don’t need to turn it on:

``` r

amatrix_gpu_status()

A <- adgeMatrix(m, mode = "fast")
amatrix_explain(A, "matmul", A)
```

## Why did my calculation stay on the CPU?

If single precision is allowed and the GPU package works, the likely
reason is size. Copying a matrix to the GPU and back can take longer
than the calculation.

- **Dense products:** by default on an Apple Silicon Mac, MLX is used
  once the left matrix has about a million values. The shape matters
  too, so a product with few columns can stay on the CPU.
- **Sparse products:** Metal is used once the sparse matrix has 500,000
  stored values and the dense one has at least 64 columns, or 512 rows
  if it’s on the left.
- **Elementwise arithmetic,
  [`rowSums()`](https://rdrr.io/r/base/colSums.html) and
  [`colSums()`](https://rdrr.io/r/base/colSums.html):** these use the
  GPU only if the data is already there.

These limits don’t apply to a matrix that is already on the GPU. See
[`vignette("performance", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/performance.md)
for the measurements behind them.

To insist on the GPU, for example in a test, use
`policy = "gpu-required"`. It skips the size limits for supported
products and stops with an error if nothing ran on a GPU:

``` r

with_amatrix(policy = "gpu-required", precision = "fast", keep_classes = TRUE,
             code = crossprod(M))
```

## How accurate is single precision?

Single precision keeps about 7 significant digits, against about 16 for
double. Work that stays on the CPU is still done in double precision.
The package’s tests compare GPU results with a tolerance of `1e-4`.
Check the error on your own data, especially if your problem is poorly
conditioned:

``` r

observed <- as.matrix(A %*% A)
reference <- m %*% m
sqrt(sum((observed - reference)^2) / sum(reference^2))
#> [1] 8.1e-07
```

To insist on double precision, use `mode = "exact"` for a matrix. In a
block, use `precision = "strict"` and name the inputs in `wrap`.

## Can I use sparse matrices?

Yes. This block multiplies a sparse matrix and a dense one in the same
way. On the M3 Max, the sparse product ran on Metal and the dense one on
MLX:

``` r

S <- rsparsematrix(4096, 4096, nnz = 1000000L)
X <- Matrix(matrix(rnorm(4096 * 128), 4096), sparse = FALSE)

out <- with_amatrix(keep_classes = TRUE, precision = "fast", code = {
  list(sparse = S %*% X, dense = M %*% M)
})
class(out$sparse)[1]
#> [1] "dgeMatrix"
```

`amatrix` switches between MLX and Metal only when you let it choose.
After `amatrix_use_gpu("mlx")`, sparse products like this one run on the
CPU. Call `amatrix_set_default_policy("auto")` to let it choose again.

## How do I reuse a function or a result?

A function defined in a block keeps the settings of the block. You can
call it anywhere, with ordinary Matrix inputs:

``` r

multiply <- with_amatrix(keep_classes = TRUE, precision = "fast",
                         code = function(x, y) x %*% y)
P <- multiply(S, X)
```

With MLX and Metal, a result stays on the GPU until R needs its values,
so the next calculation can use it without another copy. Reading the
values, editing the data or changing the shape ends that. To copy every
result back at once, set `options(amatrix.defer_host = FALSE)`.

## What about other GPUs?

`amatrix.opencl` and `amatrix.arrayfire` cover other hardware. So far,
GPU speed and accuracy have been measured only on Apple hardware.

| Package | Runs on | You also need | Status |
|:---|:---|:---|:---|
| `amatrix.mlx` | Apple Silicon, macOS 14 or later | Nothing. It contains MLX, a download of about 40 MB | Provisional |
| `amatrix.metal` | macOS | Nothing. Building from source needs the Xcode Command Line Tools | Experimental |
| `amatrix.arrayfire` | Systems with an NVIDIA GPU | ArrayFire 3.8 or later, installed first | Provisional |
| `amatrix.opencl` | macOS, Linux and Windows | An OpenCL driver and CLBlast | Experimental |

*Provisional* packages still need a longer run of clean nightly tests.
*Experimental* ones cover fewer operations or have been tested on less
hardware.

Turn these two on by name in each session. Then allow single precision
in one of the three ways above:

``` r

amatrix_use_gpu("opencl")      # or "arrayfire"
```

- **OpenCL:** without CLBlast, dense products and linear algebra stay on
  the CPU. `amatrix.opencl::amatrix_install_clblast()` downloads it on
  Windows, and on Linux and Macs with an Intel or AMD processor. On
  Apple Silicon, use `brew install clblast`.
- **ArrayFire:** install ArrayFire first, then the package with
  `type = "source"`. If ArrayFire is in an unusual place, set the
  environment variable `ARRAYFIRE_PREFIX`. On Apple Silicon it uses
  ArrayFire’s CPU version by default. `amatrix_use_gpu("arrayfire")`
  accepts only ArrayFire’s CUDA version, for NVIDIA GPUs, and refuses
  the others.

## What happens when the GPU fails?

If an operation stops with an error on the GPU, `amatrix` repeats it on
the CPU, stops using that GPU package for the session, and records it in
a log:

``` r

amatrix_fallback_log()
amatrix_gpu_status()[, c("backend", "available", "health", "reason")]
```

An operation that was planned for the CPU isn’t a failure and isn’t
logged. Call
[`amatrix_fallback_log_reset()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_fallback_log_reset.md)
to start a fresh log.

## Can I stop amatrix from looking for a GPU?

Loading `amatrix` doesn’t touch the GPU. The first calculation that
could use it checks that it works, in a separate process. Set these
options before you load the package:

- `options(amatrix.auto_probe = FALSE)` stops the automatic MLX check.
- `options(amatrix.disable_mlx = TRUE)` leaves out one package. The
  others are `amatrix.disable_metal`, `amatrix.disable_opencl` and
  `amatrix.disable_arrayfire`.
- `options(amatrix.optional_backends = FALSE)` ignores every GPU
  package.
- `options(amatrix.quiet_startup = TRUE)` hides the startup message. The
  environment variable `AMATRIX_QUIET=1` does the same.

## Can two objects share the same GPU memory?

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

X <- adgeMatrix(m, mode = "fast")
X <- amatrix_bind_resident(X, "mlx")

h <- resident_handle(X, backend = "mlx")
am_ewise_inplace(h, 2, "*")            # doubles the buffer in place

isTRUE(all.equal(as.matrix(X)[1, 1], 2 * m[1, 1], tolerance = 1e-4))
#> [1] TRUE
```

After a write like this, read the matrix with
[`as.matrix()`](https://rdrr.io/r/base/matrix.html) or
[`amatrix_materialize_host()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_materialize_host.md).
The slot `X@x` can still hold the old values.

For an independent copy, create a handle from a plain matrix with
`resident_handle(m, backend = "mlx")`. That call uploads a fresh buffer
owned by the handle.

## Where next?

- [`vignette("amatrix", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/amatrix.md):
  fit many regressions that share a design matrix
- [`vignette("matrix-code", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/matrix-code.md):
  blocks, loops and classes in existing Matrix code
- [`vignette("performance", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/performance.md):
  when a GPU is faster
- [`?with_amatrix`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md),
  [`?adgeMatrix`](https://bbuchsbaum.github.io/amatrix/reference/adgeMatrix.md)
  and
  [`?amatrix_use_gpu`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md):
  every option of the three routes
