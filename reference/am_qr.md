# QR decomposition of an amatrix object

Computes the QR decomposition of a matrix or `aMatrix`, routing to a
backend-specific implementation when available.

## Usage

``` r
am_qr(x, ...)
```

## Arguments

- x:

  A matrix or `aMatrix` object.

- ...:

  Additional arguments passed to the underlying QR routine.

## Value

An `amQR` object containing the factorization components. Dense factors
also inherit from `amDenseQR`.

## Details

A dense CPU factor inherits from `qr` and retains the original field
order, including the numeric matrix in `qr_obj$qr`. A sparse factor uses
[`Matrix::qr2rankMatrix`](https://rdrr.io/pkg/Matrix/man/rankMatrix.html)
on the computed factor to estimate rank. This diagonal estimate can
differ from an SVD near rank deficiency.

Explicit backend factors normally store thin Q. Requesting full `qr.Q`,
`qr.qy` or `qr.qty` on a tall factor can build and cache host reflectors
for the additional directions. The signs and choice of orthogonal
complement can depend on the backend. Dense QR options such as `tol` and
`LAPACK` use the host routine. Use
[`amatrix_materialize_host`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_materialize_host.md)
for a function that requires the original `qr` or `sparseQR` class.

## Examples

``` r
m <- adgeMatrix(matrix(rnorm(12), 4, 3))
qr_obj <- am_qr(m)
qr.R(qr_obj)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 3 x 3 Matrix of class "adgeMatrix"
#>           [,1]     [,2]         [,3]
#> [1,] 0.7413302 1.669555 -0.006162499
#> [2,] 0.0000000 1.124005  1.195182510
#> [3,] 0.0000000 0.000000 -0.507777450
```
