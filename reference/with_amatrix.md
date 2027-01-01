# Evaluate code with temporary amatrix defaults

Temporarily overrides the session-default dispatch policy and/or
precision mode for the duration of `code`, then restores the previous
values on exit, even when `code` errors.

## Usage

``` r
with_amatrix(
  policy = NULL,
  precision = NULL,
  code,
  wrap = FALSE,
  keep_classes = FALSE
)
```

## Arguments

- policy:

  Leave `NULL` to inherit the current policy. Choose `"auto"`, `"cpu"`,
  `"gpu"`, `"gpu-required"`, `"mlx"`, `"metal"`, `"arrayfire"` or
  `"opencl"`. `"gpu"` prefers a confirmed GPU for eligible work and
  allows CPU fallback. `"gpu-required"` applies only to a block. It
  requires fast precision and a confirmed device on entry. Participating
  drivers can skip product size thresholds. The block must complete at
  least one confirmed GPU operation with no runtime fallback, including
  when [`return()`](https://rdrr.io/r/base/function.html) or
  [`break`](https://rdrr.io/r/base/Control.html) leaves it early.
  Otherwise it stops with an error that lists the operations it traced.
  That error replaces a warning or message that a handler outside the
  block catches, unless the GPU work was already done. Planned CPU steps
  are allowed. See
  [`amatrix_trace`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md)
  for coverage. The check on exit does not undo side effects in the
  expression.

- precision:

  Optional temporary precision. Must be either `"strict"` or `"fast"`.

- code:

  Expression to evaluate under the temporary defaults.

- wrap:

  If `TRUE`, evaluate `code` in a local scope where
  [`Matrix()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
  [`sparseMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
  [`rsparsematrix()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
  [`bandSparse()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
  and
  [`bdiag()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
  automatically wrap general double dense and compressed-column results.
  Local product, margin summary and
  [`as.matrix()`](https://rdrr.io/r/base/matrix.html) functions avoid
  repeated method lookup for these objects. Local
  [`qrR()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
  and
  [`qr2rankMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
  also accept wrapped QR factors. Other storage classes and explicitly
  qualified calls such as
  [`Matrix::Matrix()`](https://rdrr.io/pkg/Matrix/man/Matrix.html)
  retain their Matrix behavior. Assignments in the block stay local.
  Return the objects you want to keep from the block. To use existing
  inputs, pass a character vector of variable names, for example
  `wrap = c("X", "Y")`. This also enables the local constructors. The
  block wraps each named numeric base matrix, `dgeMatrix` or `dgCMatrix`
  once. An explicitly strict scope takes local double snapshots of named
  fast inputs. Strict inputs stay strict in fast scopes. This cannot
  recover precision already lost. Other Matrix classes keep their
  original storage and methods.

- keep_classes:

  Use local operators on ordinary `dgeMatrix` and `dgCMatrix` inputs,
  preserving Matrix classes at intermediate steps. General products,
  cross-products, sums, means, arithmetic, transposes, diagonal and
  column extraction, dense solves, QR helpers and
  [`as.matrix()`](https://rdrr.io/r/base/matrix.html) can use
  accelerated kernels. Dense solves cache factors privately and can
  leave the input's `factors` slot unchanged. For a previously wrapped
  matrix, unqualified `qr`, `lu`, `chol`, `Cholesky`, `BunchKaufman` and
  `Schur` use the result classes of the installed Matrix version.
  Helpers such as `qr.R`, `solve` and `expand` can consume retained
  factors when the corresponding host method exists. Call
  [`amatrix_materialize_host`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_materialize_host.md)
  to obtain the host factor explicitly. The block captures the current
  device preference and precision. Large eligible operations can use a
  GPU with `precision = "fast"`. An unread dense result can feed another
  product on MLX or Metal. MLX can also reuse this result for arithmetic
  and summaries. Reading the values, editing the data or changing
  dimensions ends this reuse. Set `options(amatrix.defer_host = FALSE)`
  for eager reads. The default `BunchKaufman` method on a packed
  symmetric matrix requires finite entries in this scope. Some LAPACK
  builds can crash on a non-finite pivot. A qualified
  [`Matrix::BunchKaufman`](https://rdrr.io/pkg/Matrix/man/BunchKaufman-methods.html)
  call bypasses this check. Constructors and explicitly qualified
  functions retain their usual behavior. Use `wrap = FALSE` (the
  default). Assignments are local to the block. Functions defined
  elsewhere keep their own lexical scope.

## Value

The result of evaluating `code`.

## Details

With `wrap` or `keep_classes`, `code` is evaluated as in
[`with`](https://rdrr.io/r/base/with.html):
[`return()`](https://rdrr.io/r/base/function.html) ends the block and
not the function that contains it, and
[`break`](https://rdrr.io/r/base/Control.html) and
[`next`](https://rdrr.io/r/base/Control.html) cannot refer to a loop
outside the block.

Results are missing in the same positions as in Matrix, but a product of
a transposed matrix can hold `NaN` where Matrix holds `NA`, or the
reverse. R leaves this to the platform; see
[`NA`](https://rdrr.io/r/base/NA.html). Use
[`is.na()`](https://rdrr.io/r/base/NA.html), which is `TRUE` for both.

## See also

[`adgeMatrix`](https://bbuchsbaum.github.io/amatrix/reference/adgeMatrix.md),
[`amatrix_set_default_policy`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_set_default_policy.md),
[`amatrix_set_default_precision`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_set_default_precision.md)

## Examples

``` r
with_amatrix(policy = "auto", precision = "fast", {
  adgeMatrix(matrix(1:4, nrow = 2))
})
#> An amatrix dense matrix [cpu|policy=auto|precision=fast]
#> 2 x 2 Matrix of class "adgeMatrix"
#>      [,1] [,2]
#> [1,]    1    3
#> [2,]    2    4
product <- with_amatrix(precision = "fast", wrap = TRUE, code = {
  x <- Matrix(matrix(1:6, 3), sparse = FALSE)
  crossprod(x)
})
X <- matrix(1:6, 3)
Y <- matrix(1:4, 2)
with_amatrix(wrap = c("X", "Y"), code = as.matrix(X %*% Y))
#>      [,1] [,2]
#> [1,]    9   19
#> [2,]   12   26
#> [3,]   15   33
with_amatrix(keep_classes = TRUE, code = {
  x <- Matrix(X, sparse = FALSE)
  class(crossprod(x))
})
#> [1] "dpoMatrix"
#> attr(,"package")
#> [1] "Matrix"
```
