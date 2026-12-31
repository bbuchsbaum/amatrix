# Display wrapped matrices, views and factorizations

Printing a wrapped matrix shows its backend preference, policy and
precision along with the matrix values. Displaying deferred dense values
reads them back from the device. A transpose view, a Kronecker product
or a factorization has a compact display. Use `as.matrix` to inspect the
entries of a view.

## Examples

``` r
x <- adgeMatrix(matrix(1:6, 2, 3))
show(x)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 2 x 3 Matrix of class "adgeMatrix"
#>      [,1] [,2] [,3]
#> [1,]    1    3    5
#> [2,]    2    4    6
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 2 x 3 Matrix of class "adgeMatrix"
#>      [,1] [,2] [,3]
#> [1,]    1    3    5
#> [2,]    2    4    6
show(t(x))
#> An amatrix transpose view [cpu|policy=auto|precision=strict] 3 x 2
```
