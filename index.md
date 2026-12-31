# amatrix

`amatrix` keeps matrix-heavy R code in the `Matrix` idiom while adding
backend-aware dispatch and optional accelerator execution. The main
target is repeated linear algebra on the same design matrix, especially
many-response regression where factorization reuse matters.

## What problem does it solve?

If your workflow already starts with matrices and ends in `%*%`,
[`crossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
[`qr()`](https://rdrr.io/r/base/qr.html), or repeated least-squares
fits, `amatrix` gives you:

- Matrix-compatible dense and sparse objects
- predictable CPU fallback when no accelerator backend is available
- optional fast backends such as MLX on Apple Silicon
- shared-design workflows such as
  [`am_many_lm()`](https://bbuchsbaum.github.io/amatrix/reference/am_many_lm.md)

You do not need to adopt a new tensor framework or rewrite the analysis
around a separate object model.

## Quick start

``` r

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

On a machine with an available accelerator backend, the workflow stays
the same and only the constructor metadata changes.

``` r

X_fast <- adgeMatrix(X, mode = "fast")
fit_fast <- am_many_lm(X_fast, Y, method = "qr", cache = TRUE)
```

## Using existing Matrix code

For common dense and sparse workflows, replace
[`library(Matrix)`](https://codeberg.org/jaganmn/Matrix) with
[`library(amatrix)`](https://bbuchsbaum.github.io/amatrix/). The package
re-exports Matrix’s constructors, helpers, S4 classes and methods,
including version-specific names such as `expand2` when available. Plain
constructors preserve the original classes and continue to run Matrix
code. Packages can use
`importClassesFrom(amatrix, dgeMatrix, dgCMatrix)` in `NAMESPACE`. The
[compatibility
checks](https://bbuchsbaum.github.io/amatrix/planning_docs/quality-tracking.html#38-compatibility-checks)
passed with 21 Matrix releases from 1.5-0 through 1.7-8 on Ubuntu, macOS
and Windows.

``` r

library(amatrix)
X <- sparseMatrix(i = c(1, 2, 3, 3), j = c(1, 2, 1, 2), x = c(1, 2, 3, 4))
A <- crossprod(X) + Diagonal(ncol(X))
solve(A, c(1, 2))
rowSums(X, sparseResult = TRUE)
```

### Accelerate a calculation and keep Matrix classes

Put the calculation, including its loops, in one
[`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md)
block. With `keep_classes = TRUE` the inputs and intermediate results
keep their ordinary Matrix classes. The default session precision is
strict double. Add `precision = "fast"` to allow float32 on an available
accelerator. The planner chooses a device for each eligible operation,
accounting for input size and transfer costs. Small operations usually
stay on the CPU. On Apple Silicon with the native MLX and Metal add-ons
installed, the same block can use MLX for a large dense product and
Metal for a wide sparse product. There is no need to set a backend on
either operand. Leaving the block restores the previous session
precision.

``` r

library(amatrix)
X <- Matrix(matrix(rnorm(2048 * 2048), 2048), sparse = FALSE)
Y <- Matrix(matrix(rnorm(2048 * 1024), 2048), sparse = FALSE)
result <- with_amatrix(keep_classes = TRUE, precision = "fast", code = {
  P <- X %*% Y
  stopifnot(is(P, "dgeMatrix"))
  list(totals = rowSums(P), gram = crossprod(P))
})
```

An unread dense result can go straight into another operation on the
same GPU. For example, MLX can reuse `P` for the sums and the
cross-product. R still sees an ordinary double vector in `P@x`. Reading
the values, editing the data or changing its shape can require a
transfer. Set `options(amatrix.defer_host = FALSE)` to request eager
downloads.

Unqualified calls inside the block can use accelerated products,
arithmetic, sums, means, transposes, diagonal and column extraction,
solves and QR helpers. Other classes and arguments use the installed
Matrix methods. For example, `Matrix::crossprod(P)` explicitly requests
Matrix’s own generic. Assignments stay local. Functions defined outside
the block keep their own lexical scope. A dense solve can cache its
factors privately, so code that inspects `X@factors` can see a
difference.

This also works if you already wrapped an input or saved a factor.
Inside a class-preserving block, unqualified
[`qr()`](https://rdrr.io/r/base/qr.html),
[`lu()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
[`chol()`](https://rdrr.io/r/base/chol.html),
[`Cholesky()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
[`BunchKaufman()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
and
[`Schur()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
use the classes returned by your installed Matrix version. For example,
the following code uses an existing QR factor and checks the class of a
fresh one.

``` r

A <- Matrix(matrix(c(4, 1, 2, 3), 2L), sparse = FALSE)
x <- adgeMatrix(A, mode = "exact")
fit <- am_qr(x)
out <- with_amatrix(keep_classes = TRUE, code = list(qr(x), qr.R(fit)))
stopifnot(identical(class(out[[1L]]), class(Matrix::qr(A))),
          identical(out[[2L]], Matrix::qr.R(Matrix::qr(A))))
```

Use finite entries for packed symmetric matrices. Inside a
`keep_classes = TRUE` block, the default
[`BunchKaufman()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
method rejects non-finite entries before they reach LAPACK. Some builds
can crash on a NaN pivot. Calling
[`Matrix::BunchKaufman()`](https://rdrr.io/pkg/Matrix/man/BunchKaufman-methods.html)
directly bypasses this check.

For repeated calls, define the function inside the block once. Its
unqualified operators keep using the block’s settings when you call it
later. The function accepts ordinary Matrix objects.

``` r

multiply <- with_amatrix(keep_classes = TRUE, code = function(a, b) a %*% b)
A <- Matrix(matrix(c(1, 2, 3, 4), 2L), sparse = FALSE)
stopifnot(identical(multiply(A, A), A %*% A))
```

### Work with amatrix objects

Use `wrap = TRUE` to inspect device residency and retain explicit
control over individual objects.

``` r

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
and explicit calls such as
[`Matrix::Matrix()`](https://rdrr.io/pkg/Matrix/man/Matrix.html) keep
their original classes.

For existing inputs, give the block their names. It wraps each numeric
base matrix, `dgeMatrix` or `dgCMatrix` once. The original variables
stay unchanged.

``` r

X <- matrix(rnorm(2048 * 2048), 2048)
Y <- Matrix::Matrix(matrix(rnorm(2048 * 512), 2048), sparse = FALSE)
run <- with_amatrix(precision = "fast", wrap = c("X", "Y"), code = {
  plan <- amatrix_backend_plan(X, "matmul", Y)
  list(backend = plan$chosen, product = X %*% Y)
})
run$backend
as.matrix(run$product)[1:3, 1:3]
```

Previously wrapped objects keep their policy and precision. For a
wrapper that outlives the block, use `as_adgCMatrix(X)` or
`as_adgeMatrix(X)`. Put the block around the whole calculation,
including any loops. Local versions of `%*%`, `crossprod`, `tcrossprod`,
row and column sums and means save repeated method lookup on eligible
inputs. Other arguments and classes go through the original generic.
Functions defined outside the block keep their own lexical scope.

The package still depends on Matrix. See
[`help("matrix-exports")`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
for the re-exported functions. A wrapped dense cross-product returns an
`adgeMatrix`, while Matrix can return a symmetric `dpoMatrix`. A wrapped
QR returns an `amQR`. On CPU, large self-products can use the upper
triangle until an operation needs the full matrix. Sparse pairs stay
compressed. Use
[`amatrix_materialize_host()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_materialize_host.md)
to get a regular `dgeMatrix` or `dgCMatrix` from a wrapped matrix. The
same function returns `qr` or `sparseQR` for an `amQR`, a `denseLU` for
an `amLU`, and Matrix’s upper triangular factor for an `amChol`.

### Performance against Matrix

On an Apple M3 Max with R 4.5.1, Matrix 1.7-3 and Apple Accelerate,
amatrix won all 28 cases in the [original
benchmark](https://bbuchsbaum.github.io/amatrix/planning_docs/benchmarks/matrix-original-20261229.csv)
across six fresh processes, with a median speedup of 1.75×. The closest
result was a 512 × 512 dense product at 1.004×.

All six paths also won the original 28 cases in a paired comparison. The
table includes 70 additional cases at sizes 1, 2, 4, 8 and 16. Each
entry gives wins and median speedup across the 98 cases.

| How the expression ran | Strict double | Automatic, float32 allowed |
|----|---:|---:|
| Ordinary Matrix classes inside one block | 98/98, 3.19× | 98/98, 2.84× |
| Wrapped objects inside one block | 98/98, 2.53× | 98/98, 2.23× |
| Wrapped objects using S4 directly | 90/98, 1.71× | 88/98, 1.51× |

Direct S4 tied or lost on some tiny dense row sums and column means.
[Hosted CPU
checks](https://bbuchsbaum.github.io/amatrix/planning_docs/benchmarks/matrix-hosted-timings-20261229.csv)
with Matrix 1.7-8 on Ubuntu, macOS and Windows also found 98/98 wins for
both kinds of block. Direct S4 won 90/98 on each system.

The [paired
measurements](https://bbuchsbaum.github.io/amatrix/planning_docs/benchmarks/matrix-core-20261229.csv)
use preconstructed objects after first dispatch and exclude block entry.
[Including
setup](https://bbuchsbaum.github.io/amatrix/planning_docs/benchmarks/matrix-blocks-20261229.csv),
Matrix was faster for a single 4 × 4 product. At eight products inside
one class-preserving block, amatrix was 1.41× faster. With the function
[defined
once](https://bbuchsbaum.github.io/amatrix/planning_docs/benchmarks/matrix-prepared-20261229.csv),
one product took 1.23 µs against 2.99 µs for Matrix.

[Automatic
routing](https://bbuchsbaum.github.io/amatrix/planning_docs/benchmarks/matrix-routing-20261229.csv)
won 78/78 comparisons that included reading the full result on the host.
The CPU handled 26, MLX handled 44 and Metal handled eight. A separate
slot-read test won 71/78. Results depend on the machine, BLAS, access
pattern and transfer costs.

To compare preconstructed inputs on your machine, install the package
and run `Rscript tools/benchmark-matrix-core.R --paired --tiny` with the
optional `bench` package installed. Add `--keep-classes` for the
ordinary Matrix block or `--scoped` for the wrapped block. Add `--auto`
to permit float32. Save the CSV output and run
`Rscript tools/summarize-matrix-core.R --tiny --require-faster run.csv`
to flag any case where Matrix ties or wins. See the [measured timings
and
limits](https://bbuchsbaum.github.io/amatrix/planning_docs/quality-tracking.html#36-cpu-comparison-with-matrix)
for the test conditions and the separate GPU comparison.

## How does backend selection work?

`amatrix` separates the matrix object from the execution backend. You
can inspect what is available and what will be chosen for a specific
operation.

``` r

amatrix_backend_status()
amatrix_backend_plan(X_am, "qr")
amatrix_explain(X_am, "qr")
```

If no accelerator backend is available, the same code still runs on CPU.

Use `with_amatrix(precision = "fast", wrap = TRUE, code = {...})` for a
single calculation or call
[`amatrix_use_gpu()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md)
once for new wrapped objects throughout a session. On Apple Silicon with
MLX and Metal installed, MLX can run dense products and Metal can handle
a sparse operand on either side of `%*%`,
[`crossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
or
[`tcrossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md).
If amatrix selected MLX automatically, it only considers Metal once the
sparse input has at least 500,000 stored entries. The dense block needs
at least 64 columns after transposition, or 512 rows for a dense left
operand. The final choice depends on the dimensions, transfer costs and
any local calibration. An explicit backend, a disabled driver or a live
device binding takes priority. Call
[`amatrix_backend_plan()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_plan.md)
on wrapped inputs before the operation, as in the named-input example.
Use
[`amatrix_residency_info()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_residency_info.md)
on the wrapped result to inspect its current device binding.

MLX and Metal can keep intermediate results on device until R reads the
values. `options(amatrix.defer_host = FALSE)` requests eager downloads.
After an in-place write through a resident handle, read the updated
object with [`as.matrix()`](https://rdrr.io/r/base/matrix.html) or
[`amatrix_materialize_host()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_materialize_host.md).
A raw slot can still contain the previous host data.

For dense products and Gram matrices, amatrix uses the optimized BLAS
linked to R when it recognizes one. On reference BLAS builds, finite
double products with all dimensions at least 32 use a blocked CPU
kernel. If R uses an optimized library under a generic filename, set
`options(amatrix.host_blas = "optimized")` to keep using it.

On Apple Silicon, x86-64 Linux and x86-64 Windows, CPU kernels can reuse
up to 64 MiB of idle output storage after garbage collection. Check
`amatrix_memory_stats()$cpu_workspace`, release idle storage with
[`amatrix_gc()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gc.md),
or disable reuse with `options(amatrix.cpu_workspace_mb = 0)`. On Apple
Silicon, arithmetic starts using multiple workers at smaller sizes when
the result needs fresh storage.

The CPU backend can divide larger sparse-by-dense products among up to
six workers. It uses system dispatch on macOS and OpenMP when available
elsewhere. Set `options(amatrix.cpu_threads = 1L)` to run amatrix’s CPU
kernels serially. This leaves BLAS and GPU settings unchanged. Use
`Rscript tools/benchmark-matrix-mixed.R` to compare both operand orders
with Matrix, or add `--edges` to check narrow and partial groups of
columns.

For library code, set `mode = "fast"` at the boundary and keep the
calculation generic. Here every column of `responses` has the same
design matrix.

``` r

design <- matrix(rnorm(120 * 6), 120)
responses <- matrix(rnorm(120 * 8), 120)
X_am <- as_adgeMatrix(design, mode = "fast")
fit <- am_many_lm(X_am, responses, method = "qr", cache = TRUE)
```

The equivalent choice for a local block is `precision = "fast"`.

``` r

fit <- with_amatrix(policy = "auto", precision = "fast", code = {
  X_am <- as_adgeMatrix(design)
  am_many_lm(X_am, responses, method = "qr", cache = TRUE)
})
```

For explicit control over the lifetime of device buffers, see
[`amatrix_bind_resident()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_bind_resident.md).

If you maintain a package and want a complete worked example of this
adoption path, see
[`demopkg/amatrix.demo`](https://bbuchsbaum.github.io/amatrix/demopkg/amatrix.demo)
in this repo: logistic regression via IRLS whose hot kernels are
`amatrix` calls — the same function runs on plain matrices (CPU) and on
`adgeMatrix` inputs (GPU), verified against
[`stats::glm.fit()`](https://rdrr.io/r/stats/glm.html) and benchmarked
with `logit_demo_benchmark()`.

## Which hardware is supported?

- **CPU** supplies the double-precision reference and is always
  available.
- **Apple Silicon** can use `amatrix.mlx` automatically for eligible
  fast-precision operations. Add `amatrix.metal` for sparse products.
- **OpenCL and ArrayFire** require a compatible runtime and backend. Use
  [`amatrix_use_gpu()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md)
  to enable one for the session. The timing data here cover Apple
  hardware. Other GPU configurations are experimental.

If you maintain a package, see the *Using amatrix in Your Own Package*
article
([`vignette("package-authors", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/package-authors.md))
for the adoption pattern, imports, precision choices and how to test
without a GPU.

## When is it worth using?

- one design matrix and many response columns
- repeated fits where QR or other factors can be reused
- workflows that need Matrix-compatible objects instead of a separate
  tensor API
- iterative algorithms that keep their data on the device (the recorded
  benchmarks show the largest gains there; a single moderate-size dense
  product is often no faster than a tuned CPU BLAS)
- Apple Silicon systems where MLX can accelerate the hot path

## Modes

- `adgeMatrix(x)` uses the conservative default path and is safe on
  CPU-only machines.
- `adgeMatrix(x, mode = "exact")` pins execution to strict CPU
  semantics.
- `adgeMatrix(x, mode = "fast")` (also spelled `mode = "float32"`)
  permits single precision. A supported GPU can compute in float32. The
  CPU fallback stays in double precision. Check accuracy on your data
  before enabling fast precision for a whole analysis.

## Backend tiers

| Tier | Backend | Behavior |
|----|----|----|
| Authoritative | `cpu` | Double-precision reference for the conformance tests. |
| Provisional | `mlx` | First choice on Apple Silicon for eligible fast work. |
| Experimental | `metal` | Can run eligible sparse products automatically alongside MLX. Call `amatrix_use_gpu("metal")` to select Metal directly. |
| Provisional | `arrayfire` | Explicit probe. ArrayFire defaults to its CPU runtime on Apple Silicon. |
| Experimental | `opencl` | Use `amatrix_use_gpu("opencl")` to request activation. Coverage depends on the device and driver. |
| Experimental | Other registered backends | Check support and accuracy before use. |

Inspect availability and health for the current session with
[`amatrix_backend_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_status.md).

## Installation

The core package requires R 4.3 or later and Matrix. To use the
implementation described here, install from this checkout in a shell
with the R build tools available. The last two commands are optional on
Apple Silicon and require the prerequisites below.

``` sh
R CMD INSTALL .
R CMD INSTALL backends/amatrix.mlx
R CMD INSTALL backends/amatrix.metal
```

For the packaged version, use the `bbuchsbaum` R-universe. Its build may
differ from this branch. Keep the core and its backends at the same
version: amatrix refuses a backend built for another one, and
[`amatrix_gpu_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)
prints the command that updates it.

``` r

install.packages(
  "amatrix",
  repos = c("https://bbuchsbaum.r-universe.dev", "https://cloud.r-project.org")
)
```

GPU execution comes from optional add-ons. On Apple Silicon you can
install both the dense and sparse backends.

``` r

install.packages(
  c("amatrix.mlx", "amatrix.metal"),
  repos = c("https://bbuchsbaum.r-universe.dev", "https://cloud.r-project.org")
)
```

| Backend package | Platform | System prerequisite |
|:---|:---|:---|
| `amatrix.mlx` | macOS 14+ on Apple Silicon | None. The package contains MLX (a download of about 40 MB). |
| `amatrix.metal` | macOS | Xcode Command Line Tools |
| `amatrix.arrayfire` | any OS with ArrayFire \>= 3.8 | ArrayFire runtime (on arm64 macOS it pins to the CPU runtime by default) |
| `amatrix.opencl` | unix with OpenCL + CLBlast | OpenCL driver and CLBlast. Enable with [`amatrix_use_gpu()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md). |

## Automatic GPU selection

On Apple Silicon, install `amatrix.mlx` with its native library and
allow float32 using `precision = "fast"` inside a block or
`mode = "fast"` on an object. On first use amatrix can probe MLX in a
separate process. If MLX is the automatic choice, eligible sparse
products can also use an installed `amatrix.metal` backend. Specifying a
backend explicitly prevents this automatic switch.

``` r

library(amatrix)
X <- adgeMatrix(matrix(rnorm(4096 * 4096), 4096), mode = "fast")
Z <- X %*% X
amatrix_residency_info(Z)
```

To enable GPU use across the session, call
[`amatrix_use_gpu()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md)
once. This also lets you opt into backends such as OpenCL. On success
the call sets the session precision to `"fast"`. Pass a backend name
only if you want to set a specific policy.

``` r

amatrix_use_gpu()
amatrix_gpu_status()
```

Strict double precision stays on the CPU. Tests compare float32 results
at a tolerance of `1e-4`. Performance and accuracy depend on the
workload. See the [GPU
article](https://bbuchsbaum.github.io/amatrix/articles/gpu.html) for
backend setup and the [routing
checks](https://bbuchsbaum.github.io/amatrix/planning_docs/quality-tracking.html#37-automatic-gpu-routing-and-host-reads)
for device traces and measurements.

## CPU-only / quiet startup

The default policy is `"auto"` and the default precision is `"strict"`.
Attaching the package checks for installed add-ons without probing
devices. You can control the startup message and backend discovery.

- **Suppress the note for one call:**
  `suppressPackageStartupMessages(library(amatrix))` — always works, no
  config.
- **Suppress the note session-wide:** set
  `options(amatrix.quiet_startup = TRUE)` in your `.Rprofile`, or export
  the environment variable `AMATRIX_QUIET=1`.
- **Turn off optional GPU backends entirely** (and silence the note as a
  side effect): `options(amatrix.optional_backends = FALSE)`. The
  package then behaves as pure-CPU, ignoring any installed accelerator
  packages.
- **Drop a single backend:** `options(amatrix.disable_mlx = TRUE)` (and
  likewise `amatrix.disable_opencl`, `amatrix.disable_arrayfire`,
  `amatrix.disable_metal`) removes just that backend from consideration
  and from the note.

None of these change correctness — the CPU reference path is always
available.

## Start here

The full articles live on the [pkgdown
site](https://bbuchsbaum.github.io/amatrix/articles/): [Getting
started](https://bbuchsbaum.github.io/amatrix/articles/amatrix.html) for
the core workflow, [GPU
acceleration](https://bbuchsbaum.github.io/amatrix/articles/gpu.html)
for going from install to a matmul on the GPU, and [When is amatrix
fast?](https://bbuchsbaum.github.io/amatrix/articles/performance.html)
for where amatrix wins (and where it doesn’t). The same articles ship as
vignettes when you install from R-universe (binary) or build them
locally with `devtools::install(build_vignettes = TRUE)`; then
`browseVignettes("amatrix")` lists them offline. (Plain
`devtools::install()` / `install_github()` / `R CMD INSTALL` skip
vignette builds, so use the links above until you have them installed.)

Key help pages:

- [`?adgeMatrix`](https://bbuchsbaum.github.io/amatrix/reference/adgeMatrix.md)
  for matrix constructors
- [`?am_many_lm`](https://bbuchsbaum.github.io/amatrix/reference/am_many_lm.md)
  for the flagship shared-design regression path
- [`?amatrix_backend_status`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_status.md)
  for backend availability and health
- [`?amatrix_benchmark_report`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_benchmark_report.md)
  for cold/warm timings and calibrated thresholds
- [`?amatrix_fallback_log`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_fallback_log.md)
  for dispatch fallback telemetry
