# amatrix

`amatrix` is an R package that speeds up code written for the
[Matrix](https://cran.r-project.org/package=Matrix) package and can run
large calculations on a GPU. You keep using `%*%`,
[`crossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
[`solve()`](https://rdrr.io/r/base/solve.html) and
[`qr()`](https://rdrr.io/r/base/qr.html). On a computer without a GPU,
the same code runs on the CPU.

It is most useful when you work with the same matrix repeatedly, for
example to fit thousands of regressions that share one design matrix.

## Installation

`amatrix` needs R 4.3 or later.

``` r

repos <- c("https://bbuchsbaum.r-universe.dev", "https://cloud.r-project.org")
install.packages("amatrix", repos = repos)
```

On a Mac with Apple Silicon, add the GPU packages:

``` r

install.packages(c("amatrix.mlx", "amatrix.metal"), repos = repos)
```

Update `amatrix` and its GPU packages together. `amatrix` won’t use a
GPU package that doesn’t match it.

The examples below need version 0.2.0 or later, which you can check with
`packageVersion("amatrix")`. To install from source, clone this
repository and run `R CMD INSTALL .` in it. For the GPU packages, run
the same command on their folders, such as `backends/amatrix.mlx`.

## Quick start

Load `amatrix` in place of Matrix, then put a calculation inside
[`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md).
Set `keep_classes = TRUE` to use the faster operations on ordinary
Matrix objects and get back the classes that Matrix would return.

``` r

library(amatrix)

set.seed(1)
X <- Matrix(matrix(rnorm(2000 * 500), 2000), sparse = FALSE)

G <- with_amatrix(keep_classes = TRUE, code = crossprod(X))
all.equal(G, Matrix::crossprod(X))
#> [1] TRUE
```

To fit many regressions with the same design matrix, wrap the matrix
once. `amatrix` keeps its factorization and reuses it for the next set
of responses.

``` r

design <- adgeMatrix(matrix(rnorm(5000 * 50), 5000))
Y1 <- matrix(rnorm(5000 * 1000), 5000)
Y2 <- matrix(rnorm(5000 * 1000), 5000)

fit1 <- am_many_lm(design, Y1, method = "qr", cache = TRUE)
fit2 <- am_many_lm(design, Y2, method = "qr", cache = TRUE)

dim(coef(fit2))
#> [1]   50 1000
fit2$cache_reused
#> [1] TRUE
```

## Using a GPU

GPUs compute in single precision here, so you have to allow it.
Everything else stays in double precision on the CPU.

``` r

big <- Matrix(matrix(rnorm(4096 * 2048), 4096), sparse = FALSE)

G <- with_amatrix(keep_classes = TRUE, precision = "fast", code = crossprod(big))
all.equal(G, Matrix::crossprod(big), tolerance = 1e-4)
#> [1] TRUE
```

With `amatrix.mlx` installed, this product runs on the GPU. `amatrix`
uses the GPU only when it expects that to be faster, so small
calculations stay on the CPU. Check the accuracy on your own data before
you use `"fast"` for a whole analysis.

MLX starts by itself when you allow single precision. For OpenCL or
ArrayFire, call `amatrix_use_gpu("opencl")` or
`amatrix_use_gpu("arrayfire")` first. That call enables the GPU but
leaves precision alone.

- `adgeMatrix(m, mode = "fast")` wraps one matrix, so that ordinary
  calls on it, such as
  [`crossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
  can use the GPU without a block.
- `amatrix_use_gpu(precision = "fast")` also allows single precision for
  the rest of the session, in
  [`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md)
  blocks that set no precision of their own and in newly wrapped
  matrices. To undo it, call `amatrix_set_default_precision("strict")`.
- [`amatrix_trace()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md)
  around a call shows which operations ran on the GPU.
- [`amatrix_gpu_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)
  shows which GPU packages work, and what’s wrong if one doesn’t.
- `amatrix_explain(adgeMatrix(big, mode = "fast"), "crossprod")` shows
  where an operation would run, and why.

| Package | Runs on | You also need | Status |
|:---|:---|:---|:---|
| `amatrix.mlx` | Apple Silicon, macOS 14 or later | Nothing | Provisional |
| `amatrix.metal` (sparse products) | macOS | Nothing. Building from source needs the Xcode Command Line Tools | Experimental |
| `amatrix.arrayfire` | Any system with ArrayFire | ArrayFire 3.8 or later. Install it first, then install this package from source | Provisional |
| `amatrix.opencl` | macOS, Linux and Windows | An OpenCL driver and CLBlast, which `amatrix.opencl::amatrix_install_clblast()` can download on Intel and AMD systems | Experimental |

*Provisional* packages still need a longer run of clean nightly tests.
*Experimental* ones cover fewer operations or have been tested on less
hardware. So far, GPU speed and accuracy have been measured only on
Apple hardware.

## When does it help?

**Good fit:** large matrices, repeated fits or solves with the same
matrix, and iterative algorithms that can keep their data on the GPU.

**Little or no gain:** a single dense product or factorization when R
already uses an optimized BLAS such as Accelerate, OpenBLAS or MKL.

**On a Mac with R’s default BLAS:** `amatrix` uses Apple’s Accelerate
for large dense products without any setup. Factorizations still use R’s
own libraries.

On an Apple M3 Max with R set to use Accelerate, `amatrix` was faster
than Matrix in all 98 benchmark cases inside a
[`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md)
block, with a median speedup of 3.2× on the CPU. At 512 × 512, the gain
ranged from 1.1× for a dense product to 10× for a dense matrix times a
sparse one. Those timings leave out the few microseconds it takes to
enter the block, which matter for a single operation on a tiny matrix.
See the [performance
article](https://bbuchsbaum.github.io/amatrix/articles/performance.html)
for the results and how to repeat them.

## Documentation

- [Getting
  started](https://bbuchsbaum.github.io/amatrix/articles/amatrix.html):
  fit many regressions and check where they run
- [Speeding up existing Matrix
  code](https://bbuchsbaum.github.io/amatrix/articles/matrix-code.html):
  blocks, loops, classes and compatibility
- [GPU
  acceleration](https://bbuchsbaum.github.io/amatrix/articles/gpu.html):
  setup, precision and troubleshooting
- [When is amatrix
  fast?](https://bbuchsbaum.github.io/amatrix/articles/performance.html):
  benchmarks, calibration and CPU settings
- [Using amatrix in your own
  package](https://bbuchsbaum.github.io/amatrix/articles/package-authors.html),
  with a [complete example
  package](https://github.com/bbuchsbaum/amatrix/tree/main/demopkg/amatrix.demo)
- [Function reference](https://bbuchsbaum.github.io/amatrix/reference/)

## Contributing

Please report bugs and ask questions in the [issue
tracker](https://github.com/bbuchsbaum/amatrix/issues). For a bug,
include the output of
[`amatrix_gpu_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)
and [`sessionInfo()`](https://rdrr.io/r/utils/sessionInfo.html). Run
`devtools::test()` before you open a pull request.

## License

MIT © Bradley Buchsbaum
