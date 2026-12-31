# Weighted cross-product X'Wy

Computes \\X^T \mathrm{diag}(w) y\\, a `p x k` weighted cross-product
between `X` and response matrix `y`. A GPU-resident fast path is used
when available.

## Usage

``` r
am_xty_weighted(X, w, y)
```

## Arguments

- X:

  Numeric matrix or `adgeMatrix` of shape `[n, p]`.

- w:

  Positive numeric vector of length `n`; observation weights.

- y:

  Numeric vector or matrix of shape `[n, k]`; response(s).

## Value

An `adgeMatrix` of shape `[p, k]`.

## See also

[`am_crossprod_weighted`](https://bbuchsbaum.github.io/amatrix/reference/am_crossprod_weighted.md),
[`am_tcrossprod_weighted`](https://bbuchsbaum.github.io/amatrix/reference/am_tcrossprod_weighted.md)

## Examples

``` r
X <- matrix(rnorm(20), nrow = 5)
w <- runif(5)
y <- rnorm(5)
am_xty_weighted(X, w, y)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 4 x 1 Matrix of class "adgeMatrix"
#>           [,1]
#> [1,] -1.738735
#> [2,] -1.711395
#> [3,]  1.059540
#> [4,] -3.248412
```
