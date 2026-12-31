# Convert between wrapped and ordinary Matrix classes

Use `as(x, Class)` to choose a representation. The numeric classes
`adgeMatrix` and `adgCMatrix` store dense and compressed sparse
matrices, respectively. The corresponding logical classes are
`adlgeMatrix` and `adlgCMatrix`.

## Value

An object of the requested class.

## Details

Coercion to the parent Matrix class provides host data and retains the
wrapper settings in the `amatrix_metadata` attribute. Converting a
sparse matrix to a dense one requires space for every entry. Use
`as.matrix(x)` to obtain an ordinary R matrix.

## Examples

``` r
x <- as(matrix(1:6, 2, 3), "adgeMatrix")
s <- as(x, "adgCMatrix")
as(s, "dgCMatrix")
#> 2 x 3 sparse Matrix of class "dgCMatrix"
#>           
#> [1,] 1 3 5
#> [2,] 2 4 6
as(t(x), "adgeMatrix")
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 3 x 2 Matrix of class "adgeMatrix"
#>      [,1] [,2]
#> [1,]    1    2
#> [2,]    3    4
#> [3,]    5    6
```
