# Mote bd-01MB02AYS74EGJNJHH6FQECRW5. R 4.5.1 aarch64-apple-darwin20.
# Deterministic 2 x 2 general matrices. Nested strict CPU and fast
# recording accelerator scopes, cold inputs and a resident product.
test_that("nested ordinary scopes respect the innermost policy and local overrides", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.uncalibrated_min_elements = 0))
  record <- new.env(parent = emptyenv())
  b <- make_recording_backend(record, supported_ops = "matmul", precision_modes = "fast")
  x <- new("dgeMatrix", Dim = c(2L, 2L), x = c(1, 2, 3, -1))
  amatrix_with_test_backend({
    got <- with_amatrix(keep_classes = TRUE, policy = "cpu", code = {
      p <- with_amatrix(keep_classes = TRUE, policy = "mlx", precision = "fast",
                        code = x %*% x)
      q <- x %*% x
      `%*%` <- function(a, b) "my product"
      r <- with_amatrix(keep_classes = TRUE, policy = "mlx", precision = "fast",
                        code = x %*% x)
      list(p, q, r)
    })
    expect_identical(record$matmul_resident, 1L)
    expect_equal(got, list(x %*% x, x %*% x, "my product"))
  }, backend = b, name = "mlx")
})

test_that("the original functions match scope operators in positional lookup order", {
  bindings <- .amatrix_matrix_bindings()
  expect_identical(names(bindings$local), names(bindings$original))
})
