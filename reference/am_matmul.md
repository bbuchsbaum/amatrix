# Matrix multiplication

Multiplies two matrices, routing to an accelerated backend when
available. A vector supplied as `y` becomes a column, or a row for the
outer product with a one-column matrix.

## Usage

``` r
am_matmul(x, y)
```

## Arguments

- x:

  A matrix or `aMatrix` object.

- y:

  A matrix, `aMatrix` object, or numeric vector.

## Value

A matrix, including when one operand is a vector.

## Examples

``` r
A <- adgeMatrix(matrix(1:6, 2, 3))
B <- adgeMatrix(matrix(1:6, 3, 2))
am_matmul(A, B)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 2 x 2 Matrix of class "adgeMatrix"
#>      [,1] [,2]
#> [1,]   22   49
#> [2,]   28   64
```
