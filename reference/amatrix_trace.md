# Trace completed amatrix dispatches in an expression

Records core matrix products, arithmetic, margins, solves, Cholesky and
generic backend dispatch. Randomized SVD, covariance, pairwise
distances, kernels, segment and scatter reductions, row and column
argmax, Sinkhorn scaling and resident handle updates are also recorded.
A CPU step can be planned in a mixed calculation. Its `reason` says why
the planner chose the CPU when that is known. A failed attempt has path
`"fallback"` and a reason. The device is `"unknown"` when the driver
does not establish where a kernel ran. Precision describes the dispatch
contract, not measured floating point accuracy.

## Usage

``` r
amatrix_trace(code)
```

## Arguments

- code:

  Expression to run once.

## Value

A list with the expression's `value` and an `events` data frame in
completion order.

## Details

Tracing uses the instrumented dispatch path. It excludes ordinary R
computation, direct driver calls and operations outside these dispatch
paths, such as LU, batched factorizations and solves that reuse a saved
factor. It is intended for diagnosis, not for timing.

## Examples

``` r
x <- adgeMatrix(diag(3), mode = "exact")
amatrix_trace(x %*% x)$events
#>       op backend device path precision success       reason
#> 1 matmul     cpu    cpu cold    strict    TRUE strict input
```
