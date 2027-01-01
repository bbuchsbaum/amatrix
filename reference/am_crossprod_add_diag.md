# Cross-product plus diagonal perturbation

Computes \\X^T X + \lambda I\\ (scalar `lambda`) or \\X^T X +
\mathrm{diag}(\lambda)\\ (vector `lambda`). The cross-product can run on
a device. The diagonal update uses a host copy.

## Usage

``` r
am_crossprod_add_diag(X, lambda)
```

## Arguments

- X:

  Numeric matrix or `adgeMatrix` of shape `[n, p]`.

- lambda:

  Scalar or numeric vector of length `p`; diagonal perturbation to add
  to the cross-product.

## Value

An `adgeMatrix` of shape `[p, p]`: the perturbed cross-product.

## See also

[`am_crossprod_weighted`](https://bbuchsbaum.github.io/amatrix/reference/am_crossprod_weighted.md)

## Examples

``` r
X <- matrix(rnorm(20), nrow = 5)
am_crossprod_add_diag(X, lambda = 0.1)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 4 x 4 Matrix of class "adgeMatrix"
#>            [,1]       [,2]       [,3]       [,4]
#> [1,]  2.3567916  0.9701256  0.3586837 -1.9595558
#> [2,]  0.9701256  3.6753337 -0.9407094 -0.9387291
#> [3,]  0.3586837 -0.9407094  2.3699787  0.6157206
#> [4,] -1.9595558 -0.9387291  0.6157206  3.3463184
```
