# Reconstruct data from SVD coordinates

Computes `V %*% (Z / d)`, mapping coordinates in the rank-`k` SVD
subspace back to the original column space. Routes through a GPU backend
when the factor was computed in `"fast"` precision and a device copy of
`V` is available.

## Usage

``` r
am_svd_reconstruct(factor, Z)
```

## Arguments

- factor:

  An
  [`amSVD`](https://bbuchsbaum.github.io/amatrix/reference/amSVD-class.md)
  object from
  [`am_svd_factor`](https://bbuchsbaum.github.io/amatrix/reference/am_svd_factor.md).

- Z:

  Numeric matrix or vector with `nrow(Z)` equal to `factor@k`.

## Value

Numeric matrix of dimensions `ncol(X) x ncol(Z)`, where `X` is the
original source matrix.

## Examples

``` r
m <- matrix(rnorm(30), nrow = 6)
A <- adgeMatrix(m)
fac <- am_svd_factor(A, k = 2L)
coords <- am_svd_project(fac, m)
approx <- am_svd_reconstruct(fac, coords)
```
