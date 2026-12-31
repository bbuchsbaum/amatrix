# Force materialization of an aMatrix to a host Matrix object

Downloads any GPU-resident data and returns a standard `Matrix`-package
object on the host. For `adgeMatrix` inputs the result is a `dgeMatrix`;
for `adgCMatrix` inputs the result is a `dgCMatrix`; for
`aTransposeView` the transposed dense host matrix is returned. An `amQR`
returns the CPU factor or reconstructs a host factor from the backend
data. An `amChol` returns the upper-triangular class used by the
installed version of
[`Matrix::chol`](https://rdrr.io/pkg/Matrix/man/chol-methods.html). An
`amLU` returns its `denseLU` factor. For empty or missing-value LU
inputs without a cached factor,
[`Matrix::lu`](https://rdrr.io/pkg/Matrix/man/lu-methods.html)
determines the result or error. Other host-only objects are returned
unchanged.

## Usage

``` r
amatrix_materialize_host(x)
```

## Arguments

- x:

  An `aMatrix` object (`adgeMatrix`, `adgCMatrix`, or `aTransposeView`)
  or a factor (`amQR`, `amChol`, or `amLU`).

## Value

A host matrix, a host factorization, or the original object if no
materialization is needed.

## See also

[`amatrix_residency_info`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_residency_info.md),
[`amatrix_gc`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gc.md)

## Examples

``` r
m <- adgeMatrix(matrix(1:6, 2, 3))
host <- amatrix_materialize_host(m)
class(host)
#> [1] "dgeMatrix"
#> attr(,"package")
#> [1] "Matrix"
```
