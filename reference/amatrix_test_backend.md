# A stand-in backend for tests

Builds a backend that satisfies the amatrix backend contract by
delegating every operation to the CPU reference implementation while
counting calls. Registered under a non-CPU name (see
[`amatrix_with_test_backend`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_with_test_backend.md))
it lets a package test, on any machine, that its code really dispatches
through a backend, without a GPU. Results are numerically identical to
the CPU path.

## Usage

``` r
amatrix_test_backend(
  ops = c("matmul", "crossprod", "tcrossprod", "ewise", "rowSums", "colSums"),
  precision_modes = c("strict", "fast")
)
```

## Arguments

- ops:

  Character vector of operations the backend claims to support.

- precision_modes:

  Precision modes the backend accepts.

## Value

A backend list suitable for
[`amatrix_register_backend`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_register_backend.md).
Its `calls` element is an environment holding one integer counter per
operation that has been invoked.

## See also

[`amatrix_with_test_backend`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_with_test_backend.md)

## Examples

``` r
backend <- amatrix_test_backend()
amatrix_with_test_backend({
  x <- adgeMatrix(matrix(1:6, 2, 3), backend = "amatrix_test")
  y <- x %*% matrix(1, 3, 2)
}, backend = backend)
backend$calls$matmul
#> [1] 1
```
