# Row-weighted outer cross-product

Computes \\W^{1/2} X X^T W^{1/2}\\ with \\W = \mathrm{diag}(w)\\: the
`n x n` outer cross-product of the row-weighted matrix \\W^{1/2} X\\. A
GPU-resident fast path is used when available.

## Usage

``` r
am_tcrossprod_weighted(X, w)
```

## Arguments

- X:

  Numeric matrix or `adgeMatrix` of shape `[n, p]`.

- w:

  Positive numeric vector of length `n`; observation weights.

## Value

An `adgeMatrix` of shape `[n, n]`.

## See also

[`am_crossprod_weighted`](https://bbuchsbaum.github.io/amatrix/reference/am_crossprod_weighted.md),
[`am_xty_weighted`](https://bbuchsbaum.github.io/amatrix/reference/am_xty_weighted.md)

## Examples

``` r
X <- matrix(rnorm(20), nrow = 5)
w <- runif(5)
am_tcrossprod_weighted(X, w)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 5 x 5 Matrix of class "adgeMatrix"
#>            [,1]       [,2]       [,3]       [,4]       [,5]
#> [1,]  3.1421362 -0.3622642 -0.6681127 -2.3610590 -0.2025911
#> [2,] -0.3622642  1.1338888  0.7252729  0.4570000 -0.4165190
#> [3,] -0.6681127  0.7252729  1.8748650  0.6871572 -0.3125115
#> [4,] -2.3610590  0.4570000  0.6871572  1.8521681  0.1120669
#> [5,] -0.2025911 -0.4165190 -0.3125115  0.1120669  0.2336324
```
