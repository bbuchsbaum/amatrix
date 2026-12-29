# amatrix

<!-- badges: start -->
[![Lifecycle: experimental](https://img.shields.io/badge/lifecycle-experimental-orange.svg)](https://lifecycle.r-lib.org/articles/stages.html#experimental)
[![R-CMD-check](https://github.com/bbuchsbaum/amatrix/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/bbuchsbaum/amatrix/actions/workflows/R-CMD-check.yaml)
[![Matrix compatibility](https://github.com/bbuchsbaum/amatrix/actions/workflows/matrix-compatibility.yaml/badge.svg)](https://github.com/bbuchsbaum/amatrix/actions/workflows/matrix-compatibility.yaml)
[![amatrix status badge](https://bbuchsbaum.r-universe.dev/badges/amatrix)](https://bbuchsbaum.r-universe.dev/amatrix)
<!-- badges: end -->

`amatrix` keeps matrix-heavy R code in the `Matrix` idiom while adding backend-aware dispatch and optional accelerator execution. The main target is repeated linear algebra on the same design matrix, especially many-response regression where factorization reuse matters.

## What problem does it solve?

If your workflow already starts with matrices and ends in `%*%`, `crossprod()`, `qr()`, or repeated least-squares fits, `amatrix` gives you:

- Matrix-compatible dense and sparse objects
- predictable CPU fallback when no accelerator backend is available
- optional fast backends such as MLX on Apple Silicon
- shared-design workflows such as `am_many_lm()`

You do not need to adopt a new tensor framework or rewrite the analysis around a separate object model.

## Quick start

```r
library(amatrix)

set.seed(1)
X <- matrix(rnorm(120 * 6), nrow = 120, ncol = 6)
Y <- matrix(rnorm(120 * 8), nrow = 120, ncol = 8)

# Safe default: strict CPU semantics
X_am <- adgeMatrix(X)
fit <- am_many_lm(X_am, Y, method = "qr", cache = TRUE,
               include_residuals = TRUE)

dim(coef(fit))
fit$sigma2[1:3]  # residual variances (needs include_residuals = TRUE)
```

On a machine with an available accelerator backend, the workflow stays the same and only the constructor metadata changes.

```r
X_fast <- adgeMatrix(X, mode = "fast")
fit_fast <- am_many_lm(X_fast, Y, method = "qr", cache = TRUE)
```

## Using existing Matrix code

For common dense and sparse workflows, replace `library(Matrix)` with
`library(amatrix)`. The package re-exports Matrix's constructors, helpers,
S4 classes and methods, including version-specific names such as
`expand2` when available. Plain constructors preserve the original classes
and continue to run Matrix code. Packages can use
`importClassesFrom(amatrix, dgeMatrix, dgCMatrix)` in `NAMESPACE`.
The [compatibility checks](planning_docs/quality-tracking.md#38-compatibility-checks)
passed with 21 Matrix releases from 1.5-0 through 1.7-8 on Ubuntu, macOS
and Windows.

```r
library(amatrix)
X <- sparseMatrix(i = c(1, 2, 3, 3), j = c(1, 2, 1, 2), x = c(1, 2, 3, 4))
A <- crossprod(X) + Diagonal(ncol(X))
solve(A, c(1, 2))
rowSums(X, sparseResult = TRUE)
```

To use amatrix kernels with existing code, put the constructor calls in
`with_amatrix(wrap = TRUE, ...)`. The block below permits float32 so that a
compatible GPU can run sufficiently large products. Small host operations
usually stay on the CPU. Omit `precision = "fast"` for the session default,
which starts in strict double precision.

```r
library(amatrix)
result <- with_amatrix(precision = "fast", wrap = TRUE, code = {
  X <- Matrix(matrix(rnorm(2048 * 2048), 2048), sparse = FALSE)
  crossprod(X)
})
amatrix_residency_info(result)
```

Inside this block, unqualified calls to `Matrix`, `sparseMatrix`,
`rsparsematrix`, `bandSparse` and `bdiag` wrap general double dense and
compressed-column results. Assignments stay local. Structured matrices
and explicit calls such as `Matrix::Matrix()` keep their original classes.

For existing inputs, give the block their names. It wraps each numeric base
matrix, `dgeMatrix` or `dgCMatrix` once. The original variables stay unchanged.

```r
X <- matrix(rnorm(2048 * 2048), 2048)
Y <- Matrix::Matrix(matrix(rnorm(2048 * 512), 2048), sparse = FALSE)
product <- with_amatrix(precision = "fast", wrap = c("X", "Y"), code = X %*% Y)
as.matrix(product)[1:3, 1:3]
```

Previously wrapped objects keep their policy and precision. For a wrapper
that outlives the block, use `as_adgCMatrix(X)` or `as_adgeMatrix(X)`.
Put the block around the whole calculation, including any loops. Local
versions of `%*%`, `crossprod`, `tcrossprod`, row and column sums and means
save repeated method lookup on eligible inputs. Other arguments and
classes go through the original generic. Functions defined outside the
block keep their own lexical scope.

The package still depends on Matrix. See `help("matrix-exports")` for the
re-exported functions. Code that checks exact classes should keep the
original constructors. For example,
a wrapped dense cross-product returns an `adgeMatrix`, while Matrix can
return a symmetric `dpoMatrix`. On CPU, large self-products can use the
upper triangle until an operation needs the full matrix. Sparse pairs
stay compressed. Use `amatrix_materialize_host()` to get a regular
`dgeMatrix` or `dgCMatrix` from a wrapped result.

On an M3 Max with Matrix 1.7-3 and Apple Accelerate, ordinary wrapped S4
calls beat Matrix in all 28 original cases at sizes 32 and 512. Adding
sizes 1 through 16 brought the total to 89 wins, one tie and eight losses.
The losses were dense `rowSums()` and `colMeans()` at sizes 1 through 8.

Inside one wrapped block, amatrix won all 98 cases in both strict and
automatic modes. Median paired speedups were 2.38× and 2.03× respectively.
The closest result was a 0.8% advantage for the automatic 512 × 512 dense
product. These measurements exclude wrapping and first dispatch. Machine
load, storage format, BLAS and GPU transfer costs can change the outcome.

To compare preconstructed inputs on your machine, install the package and
run `Rscript tools/benchmark-matrix-core.R --paired --tiny` with the
optional `bench` package installed. Add `--scoped` to time calls defined
inside one `with_amatrix(wrap = TRUE)` block and `--auto` to permit
float32. Save the CSV output and run
`Rscript tools/summarize-matrix-core.R --tiny --require-faster run.csv`
to flag any case where Matrix ties or wins. See the
[measured timings and limits](planning_docs/quality-tracking.md#36-cpu-comparison-with-matrix)
for the test conditions and the separate GPU comparison.

## How does backend selection work?

`amatrix` separates the matrix object from the execution backend. You can inspect what is available and what will be chosen for a specific operation.

```r
amatrix_backend_status()
amatrix_backend_plan(X_am, "qr")
amatrix_explain(X_am, "qr")
```

If no accelerator backend is available, the same code still runs on CPU.

Use `with_amatrix(precision = "fast", wrap = TRUE, code = {...})` for a
single calculation or call `amatrix_use_gpu()` once for new wrapped
objects throughout a session. On Apple Silicon with MLX and Metal installed,
MLX can run dense products and Metal can handle a sparse operand on either
side of `%*%`, `crossprod()` or `tcrossprod()`. If amatrix selected MLX
automatically, it only considers Metal once the sparse input has at least
500,000 stored entries. The dense block needs at least 64 columns after
transposition, or 512 rows for a dense left operand. The final choice
depends on the dimensions, transfer costs and any local calibration.
An explicit backend, a disabled driver or a live device binding takes priority.
Check `amatrix_backend_plan(X, "matmul", Y)` before the call and
`amatrix_residency_info(result)` afterwards.

MLX and Metal can keep intermediate results on device until R reads the values.
`options(amatrix.defer_host = FALSE)` requests eager downloads. After an
in-place write through a resident handle, read the updated object with
`as.matrix()` or `amatrix_materialize_host()`. A raw slot can still contain
the previous host data.

For dense products and Gram matrices, amatrix uses the optimized BLAS
linked to R when it recognizes one. On reference BLAS builds, finite
double products with all dimensions at least 32 use a blocked CPU kernel.
If R uses an optimized library under a generic filename, set
`options(amatrix.host_blas = "optimized")` to keep using it.

On Apple Silicon, x86-64 Linux and x86-64 Windows, CPU kernels can reuse up to 64 MiB of idle output
storage after garbage collection. Check `amatrix_memory_stats()$cpu_workspace`,
release idle storage with `amatrix_gc()`, or disable reuse with
`options(amatrix.cpu_workspace_mb = 0)`.

For larger sparse-by-dense products, the CPU backend can divide independent
output columns or rows among up to six workers. It uses system dispatch on
macOS and OpenMP when available elsewhere. Set
`options(amatrix.cpu_threads = 1L)` for serial execution of these kernels
and the Apple Silicon matrix-vector kernel. This option leaves the BLAS
and GPU settings unchanged. Use `Rscript tools/benchmark-matrix-mixed.R`
to compare both operand orders with Matrix, or add `--edges` to check
narrow and partial groups of columns.

For library code, the default per-object path is to wrap at the boundary with `mode = "fast"` and then keep the rest of the code generic:

```r
X_am <- as_adgeMatrix(X, mode = "fast")
fit <- am_many_lm(X_am, Y, method = "qr", cache = TRUE)
```

That asks `amatrix` to prefer an available fast-capable accelerator automatically and otherwise fall back to CPU. You do not need to hardcode `"mlx"` or set session-global defaults first.

If a caller wants to flip defaults for one local block instead of one object, use `with_amatrix()`:

```r
with_amatrix(policy = "auto", precision = "fast", {
  X_am <- as_adgeMatrix(X)
  fit <- am_many_lm(X_am, Y, method = "qr", cache = TRUE)
})
```

Persistent session setters such as `amatrix_set_default_policy()` and `amatrix_set_default_precision()` are still available for power users who genuinely want session-wide behavior, for example from `.Rprofile`.

For especially hot repeated paths, you can still bind resident storage explicitly with `amatrix_bind_resident()`, but that should be an optimization step rather than the default package-author workflow.

If you maintain a package and want a complete worked example of this adoption path, see [`demopkg/amatrix.demo`](demopkg/amatrix.demo) in this repo: logistic regression via IRLS whose hot kernels are `amatrix` calls — the same function runs on plain matrices (CPU) and on `adgeMatrix` inputs (GPU), verified against `stats::glm.fit()` and benchmarked with `logit_demo_benchmark()`.

## Which hardware is supported?

- **CPU**: always available, and the reference for correctness.
- **Apple Silicon** (`amatrix.mlx`): the supported accelerator. It is used automatically for `mode = "fast"` when installed.
- **NVIDIA, AMD and Intel GPUs** (`amatrix.arrayfire`, `amatrix.opencl`): the backends exist and pass the conformance suite, but so far they have only been certified on Apple hardware. They are enabled on request with `amatrix_use_gpu()` and should be treated as experimental elsewhere.

If you maintain a package, see the *Using amatrix in Your Own Package* article (`vignette("package-authors", package = "amatrix")`) for the adoption pattern, imports, precision choices and how to test without a GPU.

## When is it worth using?

- one design matrix and many response columns
- repeated fits where QR or other factors can be reused
- workflows that need Matrix-compatible objects instead of a separate tensor API
- iterative algorithms that keep their data on the device (the recorded benchmarks show the largest gains there; a single moderate-size dense product is often no faster than a tuned CPU BLAS)
- Apple Silicon systems where MLX can accelerate the hot path

## Modes

- `adgeMatrix(x)` uses the conservative default path and is safe on CPU-only machines.
- `adgeMatrix(x, mode = "exact")` pins execution to strict CPU semantics.
- `adgeMatrix(x, mode = "fast")` (also spelled `mode = "float32"`) **permits single-precision arithmetic** so an accelerator can be used: about 7 significant digits instead of 16, so results differ from base R at roughly the `1e-6` relative level. With no accelerator available it falls back to the CPU in double precision. Use it when your algorithm tolerates float32; leave the default when it does not.

## Backend tiers

amatrix makes explicit support claims per backend. Tier labels track what the
quality gates have actually proven on the current release, not aspiration.

| Tier             | Backend(s)                     | What it means                                                                                          |
|------------------|--------------------------------|--------------------------------------------------------------------------------------------------------|
| **Authoritative**| `cpu`                          | Reference of record for correctness. Always available. CPU failures are stop-ship.                    |
| **Supported**    | `mlx` (Apple Silicon)          | Default Apple Silicon fast path when installed and healthy. Conformance-green on dense/model workloads. |
| **Explicit probe** | `arrayfire`, `opencl`, `metal` | Installed and loadable, but enabled only on explicit request — one call: `amatrix_use_gpu()`. Supported surface is backend-specific and evidence-backed. |
| **Experimental** | other registered backends      | Limited or local-only coverage. Health probe may route away silently. Not a general beta fast-path claim. |

Each tier is backed by the cross-backend conformance suite (`devtools::test()`)
and the benchmark regression gate: a backend earns "Supported" only once it is
conformance-green on the dense and model workloads and holds the speed contract
against the CPU baseline. At runtime, the tier claim plus the current health
state from the first-use canary probe is available via:

```r
amatrix_backend_status()
```

Optional backends ship as separate packages: `amatrix.mlx`,
`amatrix.arrayfire`, `amatrix.opencl`, `amatrix.metal`. Install only the
ones you need — the core package works on pure CPU with no accelerator
dependencies.

## Installation

Core `amatrix` is CPU-only and has no accelerator dependencies. Install it from
the `bbuchsbaum` R-universe:

```r
install.packages(
  "amatrix",
  repos = c("https://bbuchsbaum.r-universe.dev", "https://cloud.r-project.org")
)
```

GPU execution comes from optional sister packages — install the one that matches
your platform from the same repository:

```r
# Apple Silicon GPU via MLX
install.packages(
  "amatrix.mlx",
  repos = c("https://bbuchsbaum.r-universe.dev", "https://cloud.r-project.org")
)
```

| Backend package     | Platform                     | System prerequisite                                                       |
|:--------------------|:-----------------------------|:-------------------------------------------------------------------------|
| `amatrix.mlx`       | macOS arm64 (Apple Silicon)  | Homebrew `mlx-c`, or `MLX_C_PREFIX`; builds a mock bridge without it      |
| `amatrix.metal`     | macOS                        | Xcode Command Line Tools                                                  |
| `amatrix.arrayfire` | any OS with ArrayFire >= 3.8 | ArrayFire runtime (on arm64 macOS it pins to the CPU runtime by default)  |
| `amatrix.opencl`    | unix with OpenCL + CLBlast   | OpenCL driver and CLBlast; enable with `amatrix_use_gpu()`                |

Install only the backends you need; the core package works on pure CPU without
any of them.

## GPU in one line

On **Apple Silicon** the GPU is zero-config: install `amatrix.mlx` and MLX
probing is on by default in every launch mode. The first operation that needs
the GPU probes it in a disposable child process and routes eligible work to MLX
automatically — there is nothing to call.

```r
library(amatrix)
#> amatrix GPU backends: mlx ready (activates on first use). See amatrix_gpu_status().

X <- adgeMatrix(matrix(rnorm(4096 * 4096), 4096), mode = "fast")
Z <- X %*% X   # runs on the GPU
```

**Everywhere else** (OpenCL, ArrayFire, Metal) the backends are opt-in, so turn
one on with a single call that enables, health-checks, and adopts the best
installed backend:

```r
amatrix_use_gpu()
#> amatrix: GPU enabled - opencl backend (float32 'fast' precision, ~1e-4 vs
#> float64; 'strict' float64 stays on CPU). amatrix_gpu_status() for details.
```

To see why you are (or are not) on the GPU, call `amatrix_gpu_status()`. GPU work
runs in float32 (`mode = "fast"`, conformance tolerance ~`1e-4`); strict float64
always stays on the CPU. See the [GPU article](https://bbuchsbaum.github.io/amatrix/articles/gpu.html)
for the full story.

## CPU-only / quiet startup

The default policy is already CPU-first, and attaching the package does no GPU
probing — the one-line note is purely informational, printed only when an
optional backend package is installed. If you want it quiet (for example on a
shared CPU-only machine, or in scripts and reports), pick the level that suits
you:

- **Suppress the note for one call:**
  `suppressPackageStartupMessages(library(amatrix))` — always works, no config.
- **Suppress the note session-wide:** set `options(amatrix.quiet_startup = TRUE)`
  in your `.Rprofile`, or export the environment variable `AMATRIX_QUIET=1`.
- **Turn off optional GPU backends entirely** (and silence the note as a side
  effect): `options(amatrix.optional_backends = FALSE)`. The package then behaves
  as pure-CPU, ignoring any installed accelerator packages.
- **Drop a single backend:** `options(amatrix.disable_mlx = TRUE)` (and likewise
  `amatrix.disable_opencl`, `amatrix.disable_arrayfire`, `amatrix.disable_metal`)
  removes just that backend from consideration and from the note.

None of these change correctness — the CPU reference path is always available.

## Start here

The full articles live on the [pkgdown site](https://bbuchsbaum.github.io/amatrix/articles/):
[Getting started](https://bbuchsbaum.github.io/amatrix/articles/amatrix.html) for the
core workflow, [GPU acceleration](https://bbuchsbaum.github.io/amatrix/articles/gpu.html)
for going from install to a matmul on the GPU, and
[When is amatrix fast?](https://bbuchsbaum.github.io/amatrix/articles/performance.html)
for where amatrix wins (and where it doesn't). The same articles ship as vignettes when
you install from R-universe (binary) or build them locally with
`devtools::install(build_vignettes = TRUE)`; then `browseVignettes("amatrix")` lists them
offline. (Plain `devtools::install()` / `install_github()` / `R CMD INSTALL` skip vignette
builds, so use the links above until you have them installed.)

Key help pages:

- `?adgeMatrix` for matrix constructors
- `?am_many_lm` for the flagship shared-design regression path
- `?amatrix_backend_status` for backend availability and health
- `?amatrix_benchmark_report` for cold/warm timings and calibrated thresholds
- `?amatrix_fallback_log` for dispatch fallback telemetry
