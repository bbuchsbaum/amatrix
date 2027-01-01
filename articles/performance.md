# When is amatrix fast?

amatrix exists because some linear-algebra workloads are dramatically
faster on a GPU than on a CPU. It also exists because **most workloads
are not**. This vignette is about telling those two apart on your
machine.

The short version: **a GPU helps when you’re amortizing upload cost over
a large amount of compute, and when the compute is GPU-shaped (dense
matmul, big factorizations, iterative solvers).** For everything else —
small matrices, per-row operations, low arithmetic intensity,
unpredictable shapes — the CPU is either faster or not worth the routing
complexity.

amatrix tries very hard to route to the CPU when the GPU wouldn’t win.
If you’re ever unsure whether a given call is routing where you want,
the dispatcher is introspectable: ask it.

## The speed contract

amatrix makes two promises about performance:

1.  **Never worse than CPU by more than 10% on a calibrated op.** When
    calibration data says a backend is slower than the CPU for a given
    (op, size) cell, the dispatcher routes to the CPU instead. You don’t
    need to guess — you can check.

2.  **Regressions are stop-ship.** The nightly benchmark gate fails when
    any op slows down by more than 20% against the recorded baseline on
    the reference machine, so a performance regression blocks a release
    the same way a correctness failure does.

Neither promise is magic — both require a baseline and a calibration on
your hardware. Running them is a one-time step per machine.

## Calibrate once per machine

Performance is machine-specific. A baseline from a MacBook M3 is not
comparable to one from a Linux GPU box, and the crossover point where a
GPU starts beating a CPU depends on the CPU/GPU you happen to own. The
first time you use amatrix on a machine — or any time the hardware
changes — run:

``` r

library(amatrix)

# Calibrate the currently-registered non-CPU backends and keep the result
# for future sessions.
amatrix_calibrate(persist = TRUE)
```

This measures every calibration op on every registered backend at a set
of canonical sizes and derives the minimum workload size at which each
backend beats the CPU. With `persist = TRUE` the result is saved to the
user cache directory; by default it is kept for the current session only
and nothing is written to disk. The cache is tagged with a `sys_hash`
covering your OS, machine, and R version; if you move the cache to a
different machine, amatrix detects the mismatch and refuses to use the
stale data.

Inspect the current calibration at any time:

``` r

info <- amatrix_calibration_info()
str(info$thresholds, max.level = 2)
```

## Read the benchmark report

[`amatrix_benchmark_report()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_benchmark_report.md)
surfaces the cold-vs-warm timings from the machine-local baseline plus
the calibrated thresholds in one call:

``` r

rep <- amatrix_benchmark_report()

# Cold vs warm per op × backend, with warm/cold ratio.
head(rep$baseline)
#>            op     size     backend  cold_ms    warm_ms  warm_vs_cold_ratio  speedup_vs_cpu
#> 1  covariance  1024x128  cpu       11.19      11.24     1.00                1
#> 2  matmul      1024x128  cpu        5.17       5.17     1.00                1
#> ...
#> 10 many_lm     1024x128  cpu       10.90       1.13     9.67                1

# Calibrated thresholds: for each (backend, op) pair, the minimum workload
# where the backend beats CPU.
head(rep$calibration)
```

`warm_vs_cold_ratio` is the signal you care about most:

- **≈ 1.0** means the op has no warm-up overhead. First call and tenth
  call cost the same.
- **\> 2.0** means there’s a significant cold-start cost — typically the
  first upload of the matrix to the backend, or the first call pulling
  in a JIT-compiled kernel. The warm runs are fast; the cold run is not.
- For ops like `am_many_lm`, the ratio is close to 10× because the cache
  stores the QR factorization on the first call and reuses it on
  subsequent calls.

## When the GPU wins

The honest answer depends first on **which BLAS your R is linked to**.
The recorded history in the source repository
(`tools/benchmark-history.csv`, one Apple Silicon machine) contains two
regimes. Between 2 July and 24 July 2026 the CPU timings on that machine
became roughly 100 times faster while the MLX timings barely moved,
which is the signature of R being switched from its reference BLAS to an
optimized one. The history did not record the BLAS at the time, so this
is an inference; the harness now records it, and a run on 12 November
2026 confirmed the machine is linked to Accelerate (`libBLAS.dylib`)
with timings matching the later regime.

| 4096 x 1024, warm | CPU before | CPU after | MLX | MLX vs before | MLX vs after |
|----|---:|---:|---:|---:|---:|
| `matmul` | 1230 ms | 21.5 ms | 14 to 22 ms | about 56x | 1.5x |
| `crossprod` | 2360 ms | 12.7 ms | 6 to 9 ms | about 260x | 2.0x |
| `chol` | 164 ms | 6.0 ms | 21 to 24 ms | about 7x | 0.3x |
| `svd` | 9040 ms | 364 ms | 690 to 710 ms | about 13x | 0.5x |

So:

- **Against R’s reference BLAS** (the default for the CRAN builds of R
  on macOS and Windows), an accelerator backend is one to two orders of
  magnitude faster for dense products and several times faster for
  factorizations. On a Mac, `amatrix` now calls Accelerate for large
  products even then, so use the next point for those.
- **Against an optimized BLAS** (Accelerate, OpenBLAS, MKL), the gain
  for a single dense product is modest and dense factorizations are
  slower. Switching BLAS gets most of the same benefit for these
  operations.

Check yours with `extSoftVersion()[["BLAS"]]` and
[`La_library()`](https://rdrr.io/r/base/La_library.html).

The fuller table below is the 24 July snapshot, i.e. the optimized-BLAS
regime: warm speed-up over the CPU backend, bold at 1.2x or more.

| Operation             | Size        | CPU (ms) |       MLX |    OpenCL |
|-----------------------|-------------|---------:|----------:|----------:|
| `block_lanczos`       | 1024 x 128  |     27.5 |  **1.6x** |  **1.3x** |
| `block_lanczos`       | 4096 x 128  |      107 |  **2.3x** |  **2.7x** |
| `chol`                | 1024 x 128  |     1.06 |      1.0x |      0.8x |
| `chol`                | 4096 x 1024 |     6.02 |      0.3x |      0.1x |
| `covariance`          | 1024 x 128  |     3.19 |  **1.5x** |      0.8x |
| `covariance`          | 4096 x 1024 |     49.4 |  **2.1x** |      1.1x |
| `crossprod`           | 1024 x 128  |    0.937 |      0.5x |      0.3x |
| `crossprod`           | 4096 x 1024 |     12.7 |  **2.0x** |      0.8x |
| `dist`                | 1024 x 128  |     3.55 |      0.8x |      0.5x |
| `dist`                | 4096 x 1024 |     6.23 |      0.8x |      0.7x |
| `eigen_sym`           | 1024 x 128  |     1.56 |      1.2x |      1.0x |
| `eigen_sym`           | 4096 x 1024 |      127 |  **1.9x** |      1.0x |
| `many_lm`             | 1024 x 128  |     1.28 |      0.7x |      1.0x |
| `many_lm`             | 4096 x 1024 |     17.5 |  **1.5x** |      1.0x |
| `matmul`              | 1024 x 128  |    0.997 |      0.5x |      0.3x |
| `matmul`              | 4096 x 1024 |     21.5 |  **1.5x** |      1.0x |
| `rsvd`                | 1024 x 128  |     2.62 |      0.2x |      0.3x |
| `rsvd`                | 4096 x 1024 |     19.1 |      0.5x |      0.7x |
| `sinkhorn`            | 1024 x 128  |       46 |  **1.5x** |  **4.8x** |
| `sinkhorn`            | 4096 x 1024 |     1090 | **13.2x** | **21.1x** |
| `solve_rhs`           | 1024 x 128  |     1.46 |  **1.3x** |      0.6x |
| `solve_rhs`           | 4096 x 1024 |     12.1 |      0.9x |      0.3x |
| `svd`                 | 1024 x 128  |     7.38 |      0.4x |      1.0x |
| `svd`                 | 4096 x 1024 |      364 |      0.5x |      1.0x |
| `svd_factor_subspace` | 1024 x 128  |     15.6 |      1.0x |      0.9x |
| `svd_factor_subspace` | 4096 x 128  |     51.1 |  **1.8x** |  **1.6x** |

What survives a fast CPU BLAS:

- **Iterative, resident workloads.** Sinkhorn scaling reaches 13x (MLX)
  and 21x (OpenCL) at the largest size, and block Lanczos and the
  subspace SVD gain 2x to 3x. These keep their data on the device across
  many kernel launches.
- **The largest dense products**, at 1.5x to 2x on MLX.

What does not: dense factorizations, and anything small. Below about
1024 x 128 nearly every operation is slower on a backend.

When no calibration has been run, amatrix therefore keeps two kinds of
cold work on the CPU for the accelerator backends: matrices with fewer
than 32768 elements, and element-wise operations and row/column
reductions on data that is not already on a device (they are
memory-bound, so a round trip cannot win). When R is linked to an
optimized BLAS the rule is stricter, following the table above. Cold
products need at least about one million elements on MLX and two million
on other backends. Cold solves on MLX depend mainly on the number of
right-hand sides. Cold `chol` and `svd` stay on the CPU. Data that is
already resident stays on the device. Run
[`amatrix_calibrate()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_calibrate.md)
to replace this rule with thresholds measured on your machine, or set
`options(amatrix.uncalibrated_min_elements = 0)` to switch it off.

``` r

# Thresholds used for routing on this machine
amatrix_calibrate()
amatrix_calibration_info()$thresholds

# The full table, from a source checkout
# Rscript tools/benchmark-regression.R --update
```

### Keeping results on the device

With MLX and Metal, a result stays on the device until R needs its
values. In a chain of operations, only the final result has to come
back.

``` r

Z <- X %*% B                          # no download
W <- crossprod(Z)                     # no upload, no download
as.matrix(W)                          # one download, here
```

Reading the values, editing the data or changing the shape ends the
reuse. Set `options(amatrix.defer_host = FALSE)` to copy every result
back at once.

## How does amatrix compare with Matrix on the CPU?

These comparisons ran on an Apple M3 Max with R 4.5.1, Matrix 1.7-3 and
Apple Accelerate, on 29 December 2026. They cover 14 operations on dense
and sparse matrices at seven sizes from 1 to 512, which makes 98 cases.
Each entry gives the cases where `amatrix` was faster and the median
speedup.

| How the code ran | Double precision | Single precision allowed |
|----|---:|---:|
| Matrix classes inside a block (`keep_classes = TRUE`) | 98/98, 3.19x | 98/98, 2.84x |
| Wrapped objects inside a block (`wrap = TRUE`) | 98/98, 2.53x | 98/98, 2.23x |
| Wrapped objects without a block | 90/98, 1.71x | 88/98, 1.51x |

Keep these limits in mind:

- **The gain depends on the operation.** In a separate run, a 512 x 512
  dense product was level with Matrix (1.004x). Both use the same BLAS
  there.
- **Without a block, tiny row sums and column means can be slower** than
  in Matrix. All the cases it didn’t win were of this kind, at sizes up
  to 16.
- **The timings leave out entering the block.** With it included, Matrix
  was faster for one 4 x 4 product, and `amatrix` was 1.41x faster for
  eight. A function defined once in a block avoids that cost: one
  product took 1.23 microseconds, against 2.99 for Matrix.
- **These runs had R set to use Accelerate.** R for macOS uses its
  slower reference BLAS by default. `amatrix` then calls Accelerate
  itself for large dense products. So does CRAN’s Apple Silicon build of
  Matrix 1.7-8 for R 4.5, and a 1024 x 1024 product took about 6 ms with
  either.

On GitHub’s Ubuntu, macOS and Windows runners with Matrix 1.7-8, both
kinds of block also won all 98 cases in double precision. Wrapped
objects without a block won 90 on each. One loss there was large:
scaling a 512 x 512 matrix on macOS ran at 0.825x.

With MLX and Metal available and single precision allowed, `amatrix` was
faster than Matrix in all 78 comparisons that read the full result back
into R. The planner left 26 of those on the CPU.

The [method and full
results](https://github.com/bbuchsbaum/amatrix/blob/main/planning_docs/quality-tracking.md#36-cpu-comparison-with-matrix)
are in the source repository. To repeat the comparison, install the
`bench` package and run this from a source checkout:

``` sh
Rscript tools/benchmark-matrix-core.R --paired --tiny --keep-classes > run.csv
Rscript tools/summarize-matrix-core.R --tiny --require-faster run.csv
```

Replace `--keep-classes` with `--scoped` for wrapped objects in a block,
or leave it out for wrapped objects without one. The second command
reports any case where Matrix ties or wins. To allow single precision on
Apple Silicon, start the script like this:

``` sh
Rscript -e 'source("tools/benchmark-matrix-core.R")' --paired --tiny --keep-classes --auto > run.csv
```

## Which CPU settings can I change?

- **BLAS.** `amatrix` uses the optimized BLAS linked to R when it
  recognizes one. With the reference BLAS, it uses its own faster kernel
  for finite products where every dimension is at least 32, except on a
  Mac. If your optimized BLAS has a generic file name, set
  `options(amatrix.host_blas = "optimized")`.
- **Accelerate on a Mac.** When R uses its reference BLAS, `amatrix`
  calls Accelerate for larger finite dense products. It doesn’t do this
  in processes forked by
  [`parallel::mclapply()`](https://rdrr.io/r/parallel/mclapply.html). To
  turn it off, set `options(amatrix.host_blas = "reference")`. The
  planner then also assumes that products are slow on the CPU, and sends
  smaller ones to the GPU.
- **Threads.** Large operations can use several threads: up to six for
  sparse-by-dense products, and fewer for most others. Set
  `options(amatrix.cpu_threads = 1L)` to use one. This doesn’t change
  the threads used by BLAS or the GPU.
- **Memory.** On Apple Silicon, and on x86-64 Linux and Windows,
  `amatrix` keeps up to 64 MiB of freed memory for reuse.
  `amatrix_memory_stats()$cpu_workspace` shows how much,
  [`amatrix_gc()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gc.md)
  releases it, and `options(amatrix.cpu_workspace_mb = 0)` turns it off.

## When the CPU wins (and you should let it)

- **1×1, 1×n, n×1 matrices.** Always CPU. Degenerate shapes never route
  to a GPU backend; the package’s adversarial-input test suite pins this
  behavior.
- **Element-wise ops on tiny matrices.** The dispatch overhead exceeds
  the compute cost.
- **Ops that allocate more than they compute.** If the GPU spends more
  time copying bytes than running flops, the CPU wins.
- **Backends you don’t have.** Optional backends (`amatrix.mlx`,
  `amatrix.arrayfire`, `amatrix.opencl`, `amatrix.metal`) are separate
  packages; if they’re not installed, the dispatcher routes to CPU. The
  health probe in
  [`amatrix_backend_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_status.md)
  tells you what’s registered and which backends passed the canary
  check.

## Ask the dispatcher

If you’re debugging a performance surprise, don’t guess — ask the
planner what it did:

``` r

x <- adgeMatrix(matrix(rnorm(1e6), 1000, 1000))
amatrix_backend_plan(x, "matmul", y = diag(1000))
```

The plan shows which backends were considered, which were rejected and
why, and which one was chosen. The human-readable equivalent:

``` r

amatrix_explain(x, "matmul", y = diag(1000))
```

## Residency and fallback telemetry

Two other surfaces help you understand runtime behavior:

- [`amatrix_backend_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_status.md)
  reports per-backend `health` (`unprobed` / `healthy` /
  `unhealthy:<reason>`), precision modes, feature flags, and
  capabilities. A backend that crashes during a health probe is marked
  `unhealthy` and never routed to again this session.

- [`amatrix_fallback_log()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_fallback_log.md)
  records every time dispatch was forced to fall back from a GPU backend
  to CPU. After a clean conformance run it should be empty. If it isn’t,
  something claimed support for an op it couldn’t actually execute.

``` r

amatrix_backend_status()
amatrix_fallback_log()
```

## Regenerating the baseline

The baseline you compare against is machine-local. For day-to-day
inspection you rarely touch the raw data —
[`amatrix_benchmark_report()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_benchmark_report.md)
reads and summarizes it for you. To *measure* a fresh baseline (a first
run, or after a hardware change), use the benchmark harness that ships
in the package repository,
[`tools/benchmark-regression.R`](https://github.com/bbuchsbaum/amatrix/blob/main/tools/benchmark-regression.R):

``` r

# First run or after a hardware change (writes a new baseline):
# Rscript tools/benchmark-regression.R --update

# Subsequent runs — compare to the saved baseline:
# Rscript tools/benchmark-regression.R
```

Regression against the baseline is informational on your laptop; the
authoritative gate runs in the nightly workflow on a reference machine.

## Honest defaults

amatrix ships with calibrated-conservative defaults: when no calibration
exists, the dispatcher routes small workloads to CPU even if a GPU is
available. This matches the Track 4 Speed Contract’s “never silently
worse than CPU” rule. Once you’ve calibrated, the thresholds sharpen and
the GPU gets its fair share of the work.

The bottom line: **you do not need to guess where amatrix is routing.**
Between
[`amatrix_backend_plan()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_plan.md),
[`amatrix_benchmark_report()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_benchmark_report.md),
and
[`amatrix_fallback_log()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_fallback_log.md),
the runtime state is always introspectable.
