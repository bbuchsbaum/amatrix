# Speeding Up Existing Matrix Code

Much R code already uses the Matrix package. This article shows how to
speed it up with `amatrix` while changing as little of it as possible.

``` r

library(amatrix)
```

## Can I replace library(Matrix)?

For common dense and sparse work, yes.
[`library(amatrix)`](https://bbuchsbaum.github.io/amatrix/) re-exports
the constructors, helpers, S4 classes and methods of the Matrix version
you have installed. Used on their own, they still run Matrix’s code and
return Matrix’s classes.

``` r

X <- sparseMatrix(i = c(1, 2, 3, 3), j = c(1, 2, 1, 2), x = c(1, 2, 3, 4))
A <- crossprod(X) + Diagonal(ncol(X))
solve(A, c(1, 2))
#> [1] -0.03448276  0.11494253
```

A package can import the classes the same way, with
`importClassesFrom(amatrix, dgeMatrix, dgCMatrix)` in `NAMESPACE`. See
[`help("matrix-exports")`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
for the full list.

The compatibility checks passed with 21 Matrix releases, from 1.5-0 to
1.7-8, on Ubuntu, macOS and Windows. The [test
notes](https://github.com/bbuchsbaum/amatrix/blob/main/planning_docs/quality-tracking.md#38-compatibility-checks)
list the combinations.

## How do I speed up a calculation?

Put the whole calculation, including its loops, in one
[`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md)
block. Set `keep_classes = TRUE` to use the faster operations on
ordinary Matrix objects. Inputs and intermediate results keep their
Matrix classes. Without `keep_classes` or `wrap`, the block only changes
the default settings and Matrix code runs at its usual speed. Plain R
matrices, made with [`matrix()`](https://rdrr.io/r/base/matrix.html),
aren’t affected by `keep_classes`. Convert them with
[`Matrix()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
or [wrap them](#when-should-i-use-amatrix-objects-instead).

``` r

set.seed(1)
X <- Matrix(matrix(rnorm(200 * 20), 200), sparse = FALSE)
Y <- Matrix(matrix(rnorm(200 * 10), 200), sparse = FALSE)

result <- with_amatrix(keep_classes = TRUE, code = {
  P <- crossprod(X, Y)
  list(class = class(P)[1], totals = rowSums(P), gram = crossprod(P))
})
result$class
#> [1] "dgeMatrix"
```

This block runs on the CPU, in double precision. To let large
calculations run on a GPU, add `precision = "fast"`:

``` r

G <- with_amatrix(keep_classes = TRUE, precision = "fast", code = crossprod(X))
```

You need a GPU package for that, and single precision has to be
acceptable. A block isn’t the only way to use a GPU. You can also wrap a
matrix with `adgeMatrix(x, mode = "fast")`, or change the default for
the session.
[`vignette("gpu", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/gpu.md)
compares the three.

Some rules to know:

- **Variables stay in the block.** Return what you want to keep, as
  above.
- **Only calls written in the block are affected.** A function defined
  elsewhere keeps using the operators from the place it was defined.
- **`Matrix::crossprod(P)` always means Matrix’s own version.** So does
  any other call with the `Matrix::` prefix.
- **Anything `amatrix` has no fast version for** goes to the Matrix
  method.
- **Solves keep their factors privately.** Code that inspects
  `X@factors` after a dense solve can see a difference.

## What if I call the same function many times?

Entering a block takes a few microseconds, which matters for tiny
matrices. Define the function inside the block once, then call it
wherever you like. It keeps the settings of the block.

``` r

multiply <- with_amatrix(keep_classes = TRUE, code = function(a, b) a %*% b)

A <- Matrix(matrix(c(1, 2, 3, 4), 2), sparse = FALSE)
identical(multiply(A, A), A %*% A)
#> [1] TRUE
```

## Do factorizations keep their Matrix classes?

Inside the block, [`qr()`](https://rdrr.io/r/base/qr.html),
[`lu()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
[`chol()`](https://rdrr.io/r/base/chol.html),
[`Cholesky()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
[`BunchKaufman()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
and
[`Schur()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
return the classes of your installed Matrix version. This also works for
a matrix you already wrapped, or for a factor you saved earlier.

``` r

A <- Matrix(matrix(c(4, 1, 2, 3), 2), sparse = FALSE)
x <- adgeMatrix(A, mode = "exact")
saved <- am_qr(x)

out <- with_amatrix(keep_classes = TRUE, code = list(qr(x), qr.R(saved)))
identical(class(out[[1]]), class(Matrix::qr(A)))
#> [1] TRUE
identical(out[[2]], Matrix::qr.R(Matrix::qr(A)))
#> [1] TRUE
```

[`BunchKaufman()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
on a packed symmetric matrix needs finite entries. Some LAPACK builds
crash on a `NaN` pivot, so the block checks first and stops with an
error.
[`Matrix::BunchKaufman()`](https://rdrr.io/pkg/Matrix/man/BunchKaufman-methods.html)
skips that check.

## When should I use amatrix objects instead?

Wrap your matrices when you start from plain R matrices, when you want
to control where each one is used, or when you want to reuse a
factorization across calls. Wrapped matrices also work outside a block:

``` r

A <- adgeMatrix(matrix(rnorm(200 * 20), 200))
class(crossprod(A))[1]
#> [1] "adgeMatrix"
```

To wrap inputs just for one block, give it their names. The originals
stay as they are.

``` r

X <- matrix(rnorm(200 * 20), 200)
Y <- Matrix(matrix(rnorm(20 * 5), 20), sparse = FALSE)

run <- with_amatrix(wrap = c("X", "Y"), code = {
  plan <- amatrix_backend_plan(X, "matmul", Y)
  list(backend = plan$chosen, product = X %*% Y)
})
run$backend
#> [1] "cpu"
class(run$product)[1]
#> [1] "adgeMatrix"
class(Y)[1]
#> [1] "dgeMatrix"
```

Each named base matrix, `dgeMatrix` or `dgCMatrix` is wrapped once.
Matrices that are already wrapped keep their settings, except that a
block with `precision = "strict"` uses double-precision copies of any
fast ones.

With `wrap = TRUE`, the block also wraps new matrices made by
[`Matrix()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
[`sparseMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
[`rsparsematrix()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
[`bandSparse()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
and
[`bdiag()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md).
Structured results, such as triangular or diagonal ones, keep their
Matrix class. To wrap a matrix outside a block, use
[`as_adgeMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/as_adgeMatrix.md)
or
[`as_adgCMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/as_adgCMatrix.md).

Wrapped objects return `amatrix` classes, which can differ from
Matrix’s. For example, a dense cross-product is an `adgeMatrix`, where
Matrix can return a symmetric `dpoMatrix`.

[`amatrix_materialize_host()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_materialize_host.md)
converts back to ordinary R and Matrix objects:

| From         | To                               |
|:-------------|:---------------------------------|
| `adgeMatrix` | `dgeMatrix`                      |
| `adgCMatrix` | `dgCMatrix`                      |
| `amQR`       | `qr` or `sparseQR`               |
| `amLU`       | `denseLU`                        |
| `amChol`     | Matrix’s upper triangular factor |

``` r

class(amatrix_materialize_host(run$product))[1]
#> [1] "dgeMatrix"
```

## Where next?

- [`vignette("gpu", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/gpu.md):
  three ways to run large calculations on a GPU
- [`vignette("performance", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/performance.md):
  benchmarks against Matrix
- [`?with_amatrix`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md):
  every option of the block
