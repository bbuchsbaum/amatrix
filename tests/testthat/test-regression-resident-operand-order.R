# Mote bd-01MB056DTGK1347SBZMJWHAZZ7. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No seed. 4x4 general matrices, fast, cold then resident.
# MLX returned 88 for 2 - 90. The recording driver has the original
# resident interface with a matrix key on the left, scalar on the right.
test_that("the resident interface never silently reverses subtraction or division", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.defer_host = FALSE,
                            amatrix.uncalibrated_min_elements = 0))
  count <- new.env(parent = emptyenv())
  backend <- make_recording_backend(count, supported_ops = c("matmul", "ewise"),
                                    precision_modes = "fast")
  a <- new("dgeMatrix", Dim = c(4L, 4L), x = as.double(1:16))
  b <- a %*% a
  amatrix_with_test_backend({
    got <- with_amatrix(policy = "mlx", precision = "fast", keep_classes = TRUE, code = {
      x <- a %*% a
      list(2 - x, x - 2, 2 * x, 2 / x, x / 2)
    })
    ref <- list(2 - b, b - 2, 2 * b, 2 / b, b / 2)
    expect_equal(got, ref)
    expect_gt(count$ewise_resident, 0L)
    x <- adgeMatrix(b, policy = "mlx", precision = "fast")
    on.exit(amatrix_release_resident(x), add = TRUE)
    for (op in c("-", "/")) {
      for (left in list(2, as.matrix(a))) {
        value <- am_ewise(op, left, x)
        expect_equal(as.matrix(value), do.call(op, list(left, as.matrix(b))))
        amatrix_release_resident(value)
      }
    }
  }, backend = backend, name = "mlx")
})
