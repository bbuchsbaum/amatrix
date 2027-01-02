# When is amatrix fast?

`amatrix` helps in two separate ways. On the CPU, its own routines are
faster than Matrix’s for many operations, mostly on small and medium
matrices. On a GPU, it can speed up the largest products and a few other
operations. This article shows where each one helps, where neither does,
and how to check your own code.

The short version:

- **Put existing Matrix code in a
  `with_amatrix(keep_classes = TRUE, ...)` block.** It was faster than
  Matrix for all 14 operations we timed, at sizes up to 512, on the CPU
  alone.
- **Consider a GPU for dense matrices with a few million values or
  more,** or for Sinkhorn scaling. See
  [`vignette("gpu", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/gpu.md)
  for how to turn it on.
- **Don’t expect a GPU to help** with small matrices, or with a single
  Cholesky factorization, SVD or solve when R uses a fast BLAS.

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

## When is a GPU faster?

It depends mostly on size, on the operation, and on how fast your CPU
is. The table compares a GPU, using MLX, with `amatrix` on the CPU. It
was measured on an Apple M3 Max with R set to use Accelerate. Except for
[`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md),
it shows the range over five benchmark runs on 29 and 30 December 2026.
A value above 1 means that the GPU was faster. The times include copying
the data to the GPU. For `%*%` and
[`crossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
they also include copying the result back.

| Operation | Size | GPU speed relative to the CPU |
|:---|:---|---:|
| [`am_sinkhorn()`](https://bbuchsbaum.github.io/amatrix/reference/am_sinkhorn.md), 25 steps | 2048 × 2048 | 12.1 to 13.0× |
| [`am_covariance()`](https://bbuchsbaum.github.io/amatrix/reference/am_covariance.md) | 4096 × 1024 | 3.1 to 3.6× |
| `%*%` | 4096 × 1024 by 1024 × 1024 | 2.1 to 2.7× |
| [`crossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md) | 4096 × 1024 | 1.4 to 2.6× |
| [`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md), 10 vectors | 8192 × 4096 | 2.8 to 4.0× |
| [`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md), 10 vectors | 4096 × 1024 | 1.5 to 2.5× |
| [`am_block_lanczos()`](https://bbuchsbaum.github.io/amatrix/reference/am_block_lanczos.md) | 4096 × 128 | 0.5 to 1.4× |

The
[`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md)
rows come from three separate runs on 1 January 2027, after it was made
faster. A second call with the same wrapped matrix skips the copy to the
GPU, and was 4 to 8 times faster than the CPU at 8192 × 4096.

MLX computes some operations on the CPU, with its own library. In the
December runs,
[`am_eigh()`](https://bbuchsbaum.github.io/amatrix/reference/am_eigh.md)
on a 1024 × 1024 matrix was about twice as fast that way.
[`chol()`](https://rdrr.io/r/base/chol.html) and
[`svd()`](https://bbuchsbaum.github.io/amatrix/reference/svd-methods.md)
stayed in `amatrix`’s own CPU code.

The December runs are in
[`tools/benchmark-history.csv`](https://github.com/bbuchsbaum/amatrix/blob/main/tools/benchmark-history.csv).
GPUs other than Apple’s haven’t been measured.

**Your BLAS changes the answer.** R for macOS and Windows comes with a
slower reference BLAS. Against timings that appear to use it, from July
2026, MLX was about 56 times faster for the same dense product, 13 times
for an SVD and 7 times for a Cholesky factorization. Switching R to a
fast BLAS gets you most of that without a GPU. On a Mac, `amatrix`
already uses Accelerate for large dense products, but not for
factorizations. To see which BLAS you have, run
`extSoftVersion()[["BLAS"]]`.

## How does amatrix choose between the CPU and the GPU?

Work in double precision always runs on the CPU. When single precision
is allowed, `amatrix` uses these rules by default:

- **Under 32,768 values:** the CPU.
- **Elementwise arithmetic,
  [`rowSums()`](https://rdrr.io/r/base/colSums.html) and
  [`colSums()`](https://rdrr.io/r/base/colSums.html):** the CPU, unless
  the data is already on the GPU.
- **Dense products, with a fast BLAS:** the GPU from about one million
  values in the left matrix on MLX, and two million on other GPUs. The
  calculation also has to be large enough to pay for copying the data.
- **[`chol()`](https://rdrr.io/r/base/chol.html) and
  [`svd()`](https://bbuchsbaum.github.io/amatrix/reference/svd-methods.md),
  with a fast BLAS:** the CPU.
- **[`solve()`](https://rdrr.io/r/base/solve.html), with a fast BLAS:**
  the CPU, unless there are a great many right-hand sides.
- **[`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md)**
  has one rule, which replaces the others: MLX when rows × columns ×
  (`k` + `n_oversamples`) is at least 5 million. With the default 10
  extra columns and `k = 10`, that is a matrix of 250,000 values.
  Smaller problems use the CPU, even if the matrix is already on the
  GPU.
- **Other operations,** including
  [`am_covariance()`](https://bbuchsbaum.github.io/amatrix/reference/am_covariance.md),
  [`am_eigh()`](https://bbuchsbaum.github.io/amatrix/reference/am_eigh.md)
  and QR: MLX from 32,768 values. That can be too early, so time it on
  your own data.
- **Data that is already on the GPU:** stays there if the GPU package
  supports the operation.

“A fast BLAS” includes Accelerate, OpenBLAS and MKL. On a Mac it also
covers dense products when R uses its reference BLAS. To switch most of
these size rules off, set
`options(amatrix.uncalibrated_min_elements = 0)`. The GPU packages still
have some minimum sizes of their own.

To see the choice for your own matrix, ask for the plan. Use
`mode = "fast"`, because a matrix in double precision always gets the
CPU:

``` r

library(amatrix)
x <- adgeMatrix(matrix(rnorm(2048^2), 2048), mode = "fast")

amatrix_backend_plan(x, "crossprod")$chosen
amatrix_explain(x, "crossprod")
```

That is only a plan.
[`amatrix_trace()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md)
runs the code and shows what happened:

``` r

amatrix_trace(crossprod(x))$events
```

### Keep results on the GPU

With MLX and Metal, a result stays on the GPU until R needs its values.
In a chain of operations, only the final result has to come back:

``` r

b <- adgeMatrix(matrix(rnorm(2048^2), 2048), mode = "fast")

z <- x %*% b                          # not copied back
w <- crossprod(z)                     # uses z where it is
result <- as.matrix(w)                # one copy, here
```

Reading the values, editing the data or changing the shape ends the
reuse. Set `options(amatrix.defer_host = FALSE)` to copy every result
back at once.

### Should I calibrate?

Usually not, although
[`amatrix_explain()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_explain.md)
suggests it.
[`amatrix_calibrate()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_calibrate.md)
times the GPU on your computer and replaces the size rules above for the
operations it measured. It also removes them for the operations it
didn’t measure, so elementwise arithmetic can start using the GPU. Its
default test matrices stop at 1024 × 512, which is below the size where
a GPU usually starts to win, and its timer is too coarse for the fastest
operations. On the M3 Max, running it with its default settings turned
the GPU off for `%*%` at every size, including large products that it
speeds up.

If you have tried it and large products stay on the CPU, check
`amatrix_calibration_info()$thresholds`. `Inf` means “never use the
GPU”. A calibration lasts for the session unless you set
`persist = TRUE`. To remove a saved one, delete `calibration.rds` from
the folder that `tools::R_user_dir("amatrix", "cache")` gives, then
restart R.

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

## How do I measure my own code?

Time the whole calculation, and read the result inside the timing.
Otherwise you can miss the cost of copying it back from the GPU. Run it
once first, because the first GPU call also starts the GPU.

``` r

m <- matrix(rnorm(4096 * 2048), 4096)
M <- Matrix(m, sparse = FALSE)

on_gpu <- function() {
  as.matrix(with_amatrix(keep_classes = TRUE, precision = "fast",
                         code = crossprod(M)))
}
first <- on_gpu()
system.time(for (i in 1:20) on_gpu())
system.time(for (i in 1:20) as.matrix(Matrix::crossprod(M)))
```

To follow the speed of `amatrix` itself over time, use the benchmark in
a source checkout. It saves a baseline and reports anything that gets
more than 20% slower:

``` sh
Rscript tools/benchmark-regression.R --update   # save a baseline
Rscript tools/benchmark-regression.R            # compare with it
```

From the same folder,
[`amatrix_benchmark_report()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_benchmark_report.md)
summarizes that baseline.

## Where next?

- [`vignette("matrix-code", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/matrix-code.md):
  speed up existing Matrix code
- [`vignette("gpu", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/gpu.md):
  turn on a GPU and check that it’s used
- [`?amatrix_explain`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_explain.md)
  and
  [`?amatrix_trace`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md):
  where an operation would run, and where it did
