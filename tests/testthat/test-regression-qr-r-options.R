# Mote bd-01MB0BK77TMXN82BDWMCE4F9HK. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. Strict CPU, cold factorization, deterministic 9 x 5
# input (no RNG). Older Matrix releases reject sparse backPermute.
test_that("qr.R dispatches optional arguments to the installed sparseQR method", {
  x <- rbind(diag(5L), matrix(c(0, 1, 0, 0, 0, 2, 0, 3, 0, 0,
                               0, 4, 0, 5, 0, 6, 7, 0, 8, 0), 4L))
  dimnames(x) <- list(letters[1:9], LETTERS[1:5])
  a <- Matrix::Matrix(x, sparse = TRUE)
  f <- Matrix::qr(a)
  w <- qr(adgCMatrix(a, mode = "exact"))
  for (full in c(FALSE, TRUE)) for (permute in c(FALSE, TRUE)) {
    ref <- tryCatch(Matrix::qr.R(f, complete = full, backPermute = permute),
                    error = identity)
    if (inherits(ref, "error")) {
      expect_error(qr.R(w, complete = full, backPermute = permute))
    } else {
      expect_identical(qr.R(w, complete = full, backPermute = permute), ref)
    }
  }
})

test_that("dense qr.R leaves extra arguments lazy like the Matrix generic", {
  x <- matrix(c(3, 1, 2, 4), 2L)
  ref <- Matrix::qr(Matrix::Matrix(x, sparse = FALSE))
  w <- qr(adgeMatrix(x, mode = "exact"))
  expected <- Matrix::qr.R(ref, backPermute = stop("forced"))
  expect_equal(as.matrix(qr.R(w, backPermute = stop("forced"))), expected)
})
