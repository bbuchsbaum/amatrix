# Skip a test when no accelerator backend is usable

For use inside `testthat` tests of packages that build on amatrix: skips
the current test unless
[`amatrix_has_accelerator()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_has_accelerator.md)
is `TRUE`. Tests of numerical results should normally *not* need this,
because amatrix falls back to the CPU; use it for expectations that only
make sense on a real device (timings, residency).

## Usage

``` r
amatrix_skip_if_no_accelerator()
```

## Value

Invisibly `TRUE` when the test may proceed; otherwise the test is
skipped.

## See also

[`amatrix_with_test_backend`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_with_test_backend.md)

## Examples

``` r
if (FALSE) { # \dontrun{
testthat::test_that("device path is faster", {
  amatrix_skip_if_no_accelerator()
  # ... timing expectations ...
})
} # }
```
