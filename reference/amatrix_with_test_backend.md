# Run code with a test backend registered

Registers `backend` under `name` for the duration of `code`, marks it
healthy, and restores the previous registry and health state afterwards
(also on error). Objects created inside `code` with `backend = name`
dispatch through it.

## Usage

``` r
amatrix_with_test_backend(
  code,
  backend = amatrix_test_backend(),
  name = "amatrix_test"
)
```

## Arguments

- code:

  Expression to evaluate.

- backend:

  A backend list; defaults to a fresh
  [`amatrix_test_backend()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_test_backend.md).

- name:

  Name to register the backend under.

## Value

The value of `code`.

## See also

[`amatrix_test_backend`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_test_backend.md),
[`amatrix_skip_if_no_accelerator`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_skip_if_no_accelerator.md)

## Examples

``` r
backend <- amatrix_test_backend()
result <- amatrix_with_test_backend({
  x <- adgeMatrix(matrix(rnorm(12), 4, 3), backend = "amatrix_test")
  as.matrix(crossprod(x))
}, backend = backend)
dim(result)
#> [1] 3 3
backend$calls$crossprod
#> [1] 1
```
