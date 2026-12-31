# Solve a linear system for adgeMatrix

Compute the solution to \\a x = b\\ or the matrix inverse of `a` when
`b` is missing, dispatching through the amatrix backend.

## Usage

``` r
# S4 method for class 'adgeMatrix,missing'
solve(a, b, ...)

# S4 method for class 'adgeMatrix,ANY'
solve(a, b, ...)

# S4 method for class 'adgeMatrix,numeric'
solve(a, b, ...)

# S4 method for class 'adgeMatrix,logical'
solve(a, b, ...)

# S4 method for class 'adgeMatrix,matrix'
solve(a, b, ...)

# S4 method for class 'adgeMatrix,Matrix'
solve(a, b, ...)
```

## Arguments

- a:

  An `adgeMatrix` coefficient matrix.

- b:

  A matrix or vector right-hand side, or missing for matrix inversion.

- ...:

  Further arguments passed to the backend.

## Value

An `adgeMatrix` containing the solution. For vector right-hand sides,
Matrix 1.6 and later return a numeric vector and Matrix 1.5 returns a
one-column matrix. The wrapper follows that choice.

## Examples

``` r
A <- adgeMatrix(crossprod(matrix(rnorm(9), 3, 3)) + 3 * diag(3))
solve(A)
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 3 x 3 Matrix of class "adgeMatrix"
#>            [,1]       [,2]       [,3]
#> [1,] 0.24662083 0.01196571 0.01145778
#> [2,] 0.01196571 0.26298872 0.04714001
#> [3,] 0.01145778 0.04714001 0.24616162
```
