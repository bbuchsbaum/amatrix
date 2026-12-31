# Combine wrapped matrices by rows or columns

Use `cbind` or `rbind` with wrapped matrices, ordinary matrices or
vectors. The two-argument methods obtain the host values, combine them
with the corresponding Matrix methods and wrap compatible results using
the settings of a wrapped operand.

## Value

A matrix with the columns or rows of the inputs in order.

## Examples

``` r
x <- adgeMatrix(matrix(1:6, 2, 3))
cbind(x, c(7, 8))
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 2 x 4 Matrix of class "adgeMatrix"
#>      [,1] [,2] [,3] [,4]
#> [1,]    1    3    5    7
#> [2,]    2    4    6    8
rbind(x, x)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 4 x 3 Matrix of class "adgeMatrix"
#>      [,1] [,2] [,3]
#> [1,]    1    3    5
#> [2,]    2    4    6
#> [3,]    1    3    5
#> [4,]    2    4    6
```
