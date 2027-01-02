# Calibrate GPU dispatch thresholds for this machine

Runs micro-benchmarks for each (op, backend, size) combination and
derives the minimum matrix element count at which each GPU backend
reliably outperforms CPU. Results are stored in the current session and
optionally persisted to disk for reuse in future sessions.

## Usage

``` r
amatrix_calibrate(
  backend = NULL,
  ops = c("gemm", "gemv", "crossprod", "rowSums", "colSums", "qr", "chol", "solve",
    "svd"),
  sizes = NULL,
  sparse_densities = c(0.01, 0.05, 0.2),
  n_reps = 10L,
  margin = 0.1,
  persist = FALSE,
  quiet = FALSE
)
```

## Arguments

- backend:

  Character vector of backend names to benchmark. Defaults to all
  registered non-CPU backends that report `available = TRUE`.

- ops:

  Character vector of operations to benchmark. Supported values:
  `"matmul"` (alias for `"gemm"`), `"gemm"`, `"gemv"`, `"spmv"`,
  `"spmm"`, `"crossprod"`, `"rowSums"`, `"colSums"`, `"qr"`, `"chol"`,
  `"solve"`, `"svd"`.

- sizes:

  List of integer vectors of length 2 giving `c(nrow, ncol)` test matrix
  dimensions. The default `NULL` goes up to 4096 by 2048 for `"gemm"`
  and `"crossprod"`, where a GPU needs large inputs to win, and up to
  1024 by 512 for the others.

- sparse_densities:

  Numeric vector of target fill densities used when benchmarking
  `"spmv"` and `"spmm"`.

- n_reps:

  Positive integer. Number of timed repetitions per benchmark cell,
  after 2 warm-up repetitions. Very short operations are timed in
  groups. Repetitions of slow ones stop after about a second, once there
  are three.

- margin:

  Non-negative numeric less than 1. Fraction by which GPU median time
  must beat CPU to count as a GPU win (default `0.10` means GPU must be
  at least 10% faster).

- persist:

  Logical. If `TRUE`, save the calibration to the user cache directory
  (`tools::R_user_dir("amatrix", "cache")`) so future sessions load it
  automatically. The default `FALSE` keeps it in the current session
  only; nothing is written to disk unless you ask for it.

- quiet:

  Logical. Suppress progress messages.

## Value

Invisibly, a list with elements `version`, `calibrated_at` (POSIXct),
`thresholds` (nested list keyed by backend then op), `tested` (the
largest workload measured, in the same form), and `results` (data.frame
of all benchmark measurements).

## Details

A threshold applies only to what was measured. The built-in size rules
still decide for operations without a measurement, and for inputs larger
than any tested if the GPU didn't win at the largest size. All test
matrices are square or twice as tall as wide, so a threshold can be
wrong for very narrow ones.

## See also

[`amatrix_calibration_info`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_calibration_info.md),
[`amatrix_backend_plan`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_plan.md)

## Examples

``` r
# Time one small product on available accelerators for illustration.
# Use the default grid for a full calibration.
cal <- amatrix_calibrate(ops = "matmul", sizes = list(c(64L, 32L)),
                         n_reps = 3L, quiet = TRUE)
names(cal)
#> [1] "version"       "calibrated_at" "sys_hash"      "thresholds"   
#> [5] "tested"        "results"      
```
