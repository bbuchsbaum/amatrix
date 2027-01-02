# Doubly-stochastic scaling via Sinkhorn-Knopp iterations

Alternates row and column normalization until the matrix is
approximately doubly stochastic. When the chosen backend supports
resident broadcast and reduction kernels, the iterations run on a
private device buffer. The result stays resident and its Matrix slots
are readable by default. Setting `options(amatrix.defer_host = TRUE)`
requests device-only storage until materialization. The input is never
modified.

## Usage

``` r
am_sinkhorn(
  A,
  max_iter = 200L,
  tol = 1e-08,
  check_every = 5L,
  eps = 1e-15,
  mode = NULL,
  backend = NULL,
  return_info = FALSE
)
```

## Arguments

- A:

  A dense numeric matrix or `adgeMatrix`. Sparse inputs are not yet
  supported in this surface.

- max_iter:

  Maximum number of Sinkhorn iterations.

- tol:

  Convergence tolerance on the maximum row/column sum error. Zero runs
  all iterations. With `return_info = TRUE`, errors are measured on the
  final result even when early stopping is disabled.

- check_every:

  Check convergence every `check_every` iterations.

- eps:

  Floor applied to row/column sums before division.

- mode:

  Execution mode used when coercing a plain matrix. `"fast"` permits
  single precision, which a GPU needs. The default `NULL` uses the
  precision of the enclosing
  [`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md)
  block or of the session. A block with `precision = "strict"` always
  uses double precision on the CPU.

- backend:

  Backend name used when coercing a plain matrix. When single precision
  is allowed for the block or the session, sufficiently large plain
  inputs may use an eligible resident backend automatically. Exact mode,
  small automatic workloads and unsafe float32 ranges stay on the CPU.
  Ignored for an `adgeMatrix`.

- return_info:

  When `TRUE`, return convergence metadata alongside the scaled matrix.

## Value

By default, an `adgeMatrix`. With `return_info = TRUE`, a list
containing `result`, `iterations`, `converged`, `row_error`,
`col_error`, `backend`, and `method`.

## See also

[`am_dist_matrix`](https://bbuchsbaum.github.io/amatrix/reference/am_dist_matrix.md)

## Examples

``` r
A <- abs(matrix(rnorm(16), nrow = 4)) + 0.1
S <- am_sinkhorn(A, max_iter = 50L)
# Row sums should be close to 1
rowSums(as.matrix(S))
#> [1] 1 1 1 1
```
