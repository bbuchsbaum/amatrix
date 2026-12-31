# Compile a reusable matrix-product plan

Prepares a fixed left operand for repeated products, choosing and
binding a resident accelerator backend when beneficial. The returned
object is a callable function, so repeated right-hand sides can be
applied without rethinking backend selection each time.

## Usage

``` r
amatrix_compile_product(
  x,
  op = c("matmul", "crossprod", "tcrossprod"),
  backend = "auto",
  precision = amatrix_default_precision(),
  policy = amatrix_default_policy()
)
```

## Arguments

- x:

  Fixed left operand.

- op:

  Product primitive: `"matmul"`, `"crossprod"`, or `"tcrossprod"`.

- backend:

  Backend name or `"auto"`.

- precision:

  Precision to use when wrapping base matrices.

- policy:

  Policy to use when wrapping base matrices.

## Value

A callable `am_product_plan`. Calling the plan with
`materialize = "matrix"` returns a base matrix directly, which is useful
for internal algorithms that immediately need host matrix data.

## Examples

``` r
x <- adgeMatrix(matrix(rnorm(20), 5, 4))
plan <- amatrix_compile_product(x, op = "matmul")
# Reuse the plan for several right-hand sides
plan(matrix(rnorm(8), 4, 2))
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 5 x 2 Matrix of class "adgeMatrix"
#>            [,1]       [,2]
#> [1,] -5.7465110  3.2181897
#> [2,]  2.9883245 -5.8316319
#> [3,]  0.4582432  0.6871296
#> [4,]  1.8096874  2.2196683
#> [5,] -4.0229101 -1.9188127
plan(matrix(rnorm(4), 4, 1))
#> An amatrix dense matrix [cpu|policy=auto|precision=strict]
#> 5 x 1 Matrix of class "adgeMatrix"
#>            [,1]
#> [1,] -1.0256712
#> [2,] -4.8636971
#> [3,]  2.0383365
#> [4,]  0.9982028
#> [5,] -2.6103089
```
