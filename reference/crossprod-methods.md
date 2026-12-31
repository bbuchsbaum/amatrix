# Cross-product methods for adgeMatrix

Compute \\t(x) \\\*\\ y\\ (`crossprod`) or \\x \\\*\\ t(y)\\
(`tcrossprod`) for `adgeMatrix` objects, dispatching through the amatrix
backend to preserve GPU residency.

## Usage

``` r
# S4 method for class 'adgeMatrix,ANY'
crossprod(x, y = NULL, ...)

# S4 method for class 'adgeMatrix,missing'
crossprod(x, y = NULL, ...)

# S4 method for class 'adgeMatrix,ANY'
tcrossprod(x, y = NULL, ...)

# S4 method for class 'adgeMatrix,missing'
tcrossprod(x, y = NULL, ...)
```

## Arguments

- x:

  An `adgeMatrix`.

- y:

  A matrix-like object, or `NULL` for the symmetric form \\t(x) \\\*\\
  x\\ or \\x \\\*\\ t(x)\\.

- ...:

  Further arguments passed to the underlying backend operation.

## Value

An `adgeMatrix` containing the result.

## Examples

``` r
A <- adgeMatrix(matrix(rnorm(12), 4, 3))
crossprod(A)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 3 x 3 Matrix of class "adgeMatrix"
#>           [,1]       [,2]        [,3]
#> [1,] 0.3530777 0.63709793  0.17718936
#> [2,] 0.6370979 1.34376944  0.02021941
#> [3,] 0.1771894 0.02021941 11.97148515
tcrossprod(A)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 4 x 4 Matrix of class "adgeMatrix"
#>            [,1]      [,2]        [,3]       [,4]
#> [1,] 5.05857100 1.8822441  0.08862041  5.5688168
#> [2,] 1.88224408 1.8383113  0.52276894  1.4785716
#> [3,] 0.08862041 0.5227689  0.21347498 -0.1693233
#> [4,] 5.56881681 1.4785716 -0.16932333  6.5579750
```
