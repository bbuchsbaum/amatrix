# Element-wise operations and diagonal replacement

Use arithmetic, comparisons, logical operators and mathematical
functions directly on wrapped matrices. For example, `x * y` multiplies
corresponding entries. Use `x %*% y` for a matrix product.

## Details

Supported binary operations use the backend selected for the operands.
Other methods use host values and wrap compatible results. A comparison
can return a logical matrix. An operation that changes implicit zeros,
such as adding a nonzero scalar, can turn a sparse matrix into a dense
one.

`diag(x) <- value` replaces the diagonal on the host and invalidates
cached results for the previous values. A transpose view is materialized
when an operation needs its entries.

## See also

[`am_ewise`](https://bbuchsbaum.github.io/amatrix/reference/am_ewise.md),
[`am_matmul`](https://bbuchsbaum.github.io/amatrix/reference/am_matmul.md).

## Examples

``` r
x <- adgeMatrix(matrix(1:6, 2, 3))
round(sqrt(x + 2), 2)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 2 x 3 Matrix of class "adgeMatrix"
#>      [,1] [,2] [,3]
#> [1,] 1.73 2.24 2.65
#> [2,] 2.00 2.45 2.83
x > 3
#> An amatrix dense logical matrix [cpu|policy=auto|precision=strict]
#> 2 x 3 Matrix of class "adlgeMatrix"
#>       [,1]  [,2] [,3]
#> [1,] FALSE FALSE TRUE
#> [2,] FALSE  TRUE TRUE
diag(x) <- 0
as.matrix(x)
#>      [,1] [,2] [,3]
#> [1,]    0    3    5
#> [2,]    2    0    6
```
