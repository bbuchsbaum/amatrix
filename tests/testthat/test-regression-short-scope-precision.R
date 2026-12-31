# Mote bd-01MB0HF7B6H9PM7V3DR8CPHADN. No RNG. Ordinary 2 x 2 dense
# product, fast automatic recording driver, cold. R 4.5.1 arm64 macOS,
# Matrix 1.7-3. After a fast block, the native shortcut reused its GPU
# preference for an attributed precision that R selects differently.
test_that("short scopes select the same route as full scopes for attributed defaults", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.test.force = NULL,
                            amatrix.uncalibrated_min_elements = 0))
  count <- new.env(parent = emptyenv())
  b <- make_recording_backend(count, supported_ops = "matmul", precision_modes = "fast")
  attr(b, "amatrix.fast_probe") <- list(
    available = b$available, precision_modes = b$precision_modes,
    ready = function() TRUE, override = quote(amatrix.test.force)
  )
  x <- new("dgeMatrix", x = c(2, 0, 1, 3), Dim = c(2L, 2L))
  product <- function() with_amatrix(keep_classes = TRUE, code = x %*% x)
  amatrix_with_test_backend({
    with_amatrix(policy = "auto", precision = "fast", code = {
      expect_equal(product(), x %*% x)
      expect_identical(count$matmul_resident, 1L)
      amatrix_set_default_precision(c(request = "fast"))
      expect_equal(product(), x %*% x)
      expect_identical(.amatrix_matrix_bindings()$preferred, "cpu")
      expect_identical(count$matmul_resident, 1L)
    })
  }, backend = b, name = "mlx")
})
