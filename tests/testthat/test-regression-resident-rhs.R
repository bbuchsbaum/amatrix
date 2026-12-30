# Mote bd-01MB2YCA10RY3T3DGP7FBS7QJ6. Fixed 3 x 2, 3 x 1, 2 x 3 inputs, no RNG.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. Resident, strict mock.
# Native fast MLX accepted the smaller handle and broadcast it on write.
test_that("in-place arithmetic rejects incompatible handles before dispatch", {
  calls <- 0L
  b <- make_recording_backend(new.env(parent = emptyenv()))
  b$ewise_resident <- function(lhs_key, rhs, op, out_key, defer = FALSE) {
    calls <<- calls + 1L
    stop("unexpected invocation")
  }
  with_registered_backend("rhs_check", b, {
    a <- matrix(as.double(1:6), 3L)
    x <- resident_handle(a, "rhs_check")
    original <- x$resident_key
    for (other in list(a[, 1L, drop = FALSE], t(a))) {
      y <- resident_handle(other, "rhs_check")
      expect_error(am_ewise_inplace(x, y, "+"), "dimensions")
    }
    with_registered_backend("rhs_other", make_recording_backend(new.env(parent = emptyenv())), {
      y <- resident_handle(a, "rhs_other")
      expect_error(am_ewise_inplace(x, y, "-"), "backend")
    })
    y <- resident_handle(a, "rhs_check")
    transferred <- as_adgeMatrix.resident_handle(y, defer_host = TRUE)
    expect_error(am_ewise_inplace(x, y, "*"), "no longer active")
    expect_identical(calls, 0L)
    expect_identical(x$resident_key, original)
    expect_identical(as.matrix(x), a)
    expect_identical(as.matrix(transferred), a)
  })
})
