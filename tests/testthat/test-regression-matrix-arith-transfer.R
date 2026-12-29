# Mote bd-01MB05424SJN9NAEWC3PQKTZ1C. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No seed. Fast, ordinary 17x19 doubles on a cold device
# route. A pending numeric view stands in for an unread device vector.
test_that("checking the accelerator route does not force arithmetic inputs", {
  withr::local_options(list(amatrix.optional_backends = FALSE,
                            amatrix.uncalibrated_min_elements = 0))
  make <- function() {
    m <- new("dgeMatrix", Dim = c(19L, 17L), x = as.double(1:323))
    with_amatrix(keep_classes = TRUE, code = t(m))
  }
  backend <- make_recording_backend(new.env(parent = emptyenv()), supported_ops = "ewise",
                                    precision_modes = "fast")
  amatrix_with_test_backend({
    a <- make()
    b <- make()
    route <- list(preferred = "mlx", policy = "mlx", precision = "fast")
    expect_identical(.Call(am_matrix_arith, .amatrix_state, a, b, "+", route), route)
    expect_true(.Call(am_force_host, a@x))
    expect_true(.Call(am_force_host, b@x))
  }, backend = backend, name = "mlx")
})
