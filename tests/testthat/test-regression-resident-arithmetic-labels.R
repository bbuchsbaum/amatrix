# Mote bd-01MB05AC2GY0EWQY8ZFD6G1Q57. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No seed. Fast, 2x3 general dense, eager resident return.
test_that("arithmetic restores the labels omitted by an eager device result", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.defer_host = FALSE,
                            amatrix.uncalibrated_min_elements = 0))
  count <- new.env(parent = emptyenv())
  backend <- make_recording_backend(count, supported_ops = "ewise", precision_modes = "fast")
  calculate <- backend$ewise_resident
  backend$ewise_resident <- function(...) unname(calculate(...))
  a <- new("dgeMatrix", Dim = c(2L, 3L), x = as.double(1:6),
           Dimnames = list(person = letters[1:2], day = letters[3:5]))
  amatrix_with_test_backend({
    got <- with_amatrix(policy = "mlx", precision = "fast", keep_classes = TRUE,
                        code = list(a + a, 2 * a, a - 2))
    expect_identical(count$ewise_resident, 3L)
    expect_identical(lapply(got, dimnames), rep(list(dimnames(a)), 3L))
  }, backend = backend, name = "mlx")
})
