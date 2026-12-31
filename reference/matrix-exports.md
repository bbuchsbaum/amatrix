# Matrix constructors and utilities

These are the original functions from Matrix. They retain their original
arguments, storage choices and return classes. Use
[`as_adgeMatrix`](https://bbuchsbaum.github.io/amatrix/reference/as_adgeMatrix.md)
or
[`as_adgCMatrix`](https://bbuchsbaum.github.io/amatrix/reference/as_adgCMatrix.md)
to opt into backend dispatch for a particular matrix.

## Details

Downstream packages can import the installed Matrix classes and S4
methods through amatrix. The dot-prefixed helpers exported by Matrix are
also available, including `.bdiag` and `.sparseDiagonal`. Their
signatures and availability follow the installed version.

The version query, scaling, triplet aggregation, factor expansion and
permutation helpers are re-exported when supplied by the installed
Matrix version. The installed version also determines whether `qr.X` has
a sparse method and whether `uniqTsparse` is deprecated. Prefer
`asUniqueT` when available. The legacy `cBind` and `rBind` bindings
preserve Matrix's defunct diagnostics. Use `cbind` and `rbind` in
working code.

## Additional exports

The package follows the Matrix release installed alongside it. Some
releases rename or retire low-level conversions and factorization
classes. Use `getNamespaceExports("Matrix")` to check availability.

## Examples

``` r
x <- sparseMatrix(i = 1:2, j = 2:1, x = c(3, 4))
nnzero(x + Diagonal(2))
#> [1] 4
crossprod(as_adgCMatrix(x))
#> An amatrix sparse matrix [cpu|policy=auto|precision=strict]
#> 2 x 2 sparse Matrix of class "adgCMatrix"
#>          
#> [1,] 16 .
#> [2,]  . 9
```
