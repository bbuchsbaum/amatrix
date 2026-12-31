# Weighted cross-product X'WX

Computes \\X^T \mathrm{diag}(w) X\\, a `p x p` weighted cross-product. A
GPU-resident fast path is used when available.

## Usage

``` r
am_crossprod_weighted(X, w)
```

## Arguments

- X:

  Numeric matrix or `adgeMatrix` of shape `[n, p]`.

- w:

  Positive numeric vector of length `n`; observation weights.

## Value

An `adgeMatrix` of shape `[p, p]`.

## See also

[`am_tcrossprod_weighted`](https://bbuchsbaum.github.io/amatrix/reference/am_tcrossprod_weighted.md),
[`am_xty_weighted`](https://bbuchsbaum.github.io/amatrix/reference/am_xty_weighted.md)

## Examples

``` r
X <- matrix(rnorm(20), nrow = 5)
w <- runif(5)
am_crossprod_weighted(X, w)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 4 x 4 Matrix of class "adgeMatrix"
#>            [,1]       [,2]       [,3]       [,4]
#> [1,]  1.5282915 -1.9191437 -0.2529050  0.8752455
#> [2,] -1.9191437  3.1226085 -0.5015726 -1.1419216
#> [3,] -0.2529050 -0.5015726  2.1418370 -0.2982874
#> [4,]  0.8752455 -1.1419216 -0.2982874  0.8525987
```
