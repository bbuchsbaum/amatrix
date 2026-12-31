# Extract the diagonal of a Cholesky factor

Returns the diagonal of the upper-triangular matrix `R` stored in an
[`amChol`](https://bbuchsbaum.github.io/amatrix/reference/amChol-class.md)
object.

## Usage

``` r
am_chol_diag(factor)
```

## Arguments

- factor:

  An
  [`amChol`](https://bbuchsbaum.github.io/amatrix/reference/amChol-class.md)
  object from
  [`am_chol_factor`](https://bbuchsbaum.github.io/amatrix/reference/am_chol_factor.md).

## Value

Numeric vector of length equal to the matrix dimension.

## Examples

``` r
m <- crossprod(matrix(rnorm(16), 4, 4)) + diag(4)
A <- adgeMatrix(m)
fac <- am_chol_factor(A)
am_chol_diag(fac)
#> [1] 2.247766 2.006956 1.798241 2.222641
```
