# Solve a linear system using an LU factor

Solves `A %*% x = B` where `A` is the square matrix stored in `factor`,
reusing the LU factorization computed by
[`am_lu_factor`](https://bbuchsbaum.github.io/amatrix/reference/am_lu_factor.md)
(LAPACK `DGETRS`); repeated solves do not refactor `A`.

## Usage

``` r
am_lu_solve(factor, B)
```

## Arguments

- factor:

  An
  [`amLU`](https://bbuchsbaum.github.io/amatrix/reference/amLU-class.md)
  object from
  [`am_lu_factor`](https://bbuchsbaum.github.io/amatrix/reference/am_lu_factor.md).

- B:

  Numeric vector or matrix; the right-hand side. The number of rows must
  equal the dimension of `factor@A`.

## Value

Numeric vector or matrix `x` satisfying `A %*% x == B`. Returns a vector
when `B` is a vector or single-column matrix.

## Examples

``` r
m <- matrix(c(2, 1, 5, 3), nrow = 2)
fac <- am_lu_factor(m)
b <- c(1, 2)
am_lu_solve(fac, b)
#> [1] -7  3
```
