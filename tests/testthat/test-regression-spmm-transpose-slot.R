# Mote bd-01MAZN21A99W4YPR5MBBVYHM9M. R 4.5.1 aarch64-apple-darwin20.
# No seed. Fast recording backend, 3x2 dense, 3x4 CSC, resident transpose
# of a sparse product. The reverse path returned a NaN placeholder slot.
test_that("transposing a sparse product preserves the host contract", {
  calls <- new.env(parent = emptyenv())
  ops <- c("matmul", "crossprod", "tcrossprod")
  b <- make_recording_backend(calls, supported_ops = ops, supports_sparse_ops = ops,
                              precision_modes = "fast")
  b$transpose_resident <- function(x_key, out_key) {
    b$resident_store(out_key, t(b$resident_materialize(x_key)))
  }
  b$resident_view <- function(key, dim) as.numeric(b$resident_materialize(key))
  amatrix_with_test_backend({
    s <- sparseMatrix(i = 1:3, j = c(1, 4, 3), x = c(-2, 3, 4))
    h <- matrix(1:6 + 0, 3L, dimnames = list(NULL, c("up", "down")))
    ref <- as.matrix(crossprod(h, s))
    for (eager in c(FALSE, TRUE)) {
      value <- withr::with_options(list(amatrix.defer_host = if (eager) FALSE else NULL), {
        x <- adgeMatrix(h, backend = "slot_test", precision = "fast")
        y <- adgCMatrix(s, backend = "slot_test", precision = "fast")
        crossprod(x, y)
      })
      expect_true(amatrix_residency_info(value)$live)
      expect_identical(value@x, as.numeric(ref))
      expect_identical(unserialize(serialize(value, NULL))@x, as.numeric(ref))
      amatrix_release_resident(value)
      expect_identical(as.matrix(value), ref)
    }
  }, backend = b, name = "slot_test")
})
