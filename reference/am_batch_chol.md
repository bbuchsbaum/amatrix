# Batch Cholesky factorization

Factorize B symmetric positive-definite matrices in parallel. Each
matrix is dispatched through the same backend as
[`am_chol_factor`](https://bbuchsbaum.github.io/amatrix/reference/am_chol_factor.md),
so MLX GPU acceleration applies to every element when available.

## Usage

``` r
am_batch_chol(A)
```

## Arguments

- A:

  A list of square numeric matrices, or a 3-D array `[n, n, B]`.

## Value

A list of `amChol` objects, one per input matrix.

## See also

[`am_chol_factor`](https://bbuchsbaum.github.io/amatrix/reference/am_chol_factor.md),
[`am_batch_solve`](https://bbuchsbaum.github.io/amatrix/reference/am_batch_solve.md)

## Examples

``` r
mats <- lapply(1:3, function(i) crossprod(matrix(rnorm(12), 4, 3)) + diag(3))
facs <- am_batch_chol(mats)
length(facs)
#> [1] 3
```
