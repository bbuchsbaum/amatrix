# Mote bd-01MAZTT32C3H6HH3G4XT6YZS2E. Seed 100913, 5x3 dense and CSC,
# length-five RHS. Cold strict CPU, R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. Helpers lost vector shape, ignored Dvec or rejected amQR.
test_that("wrapped QR helpers preserve vector dimensions and names", {
  set.seed(100913)
  m <- matrix(rnorm(15), 5L, dimnames = list(letters[1:5], LETTERS[1:3]))
  y <- setNames(as.double(1:5), letters[1:5])
  for (make in list(adgeMatrix, adgCMatrix)) {
    x <- make(m, mode = "exact")
    f <- qr(x)
    h <- qr(amatrix_materialize_host(x))
    for (op in list(qr.coef, qr.fitted, qr.resid, qr.qty, qr.qy)) {
      expect_equal(op(f, y), op(h, y), tolerance = 1e-10)
      expect_equal(as.matrix(op(f, cbind(y))), as.matrix(op(h, cbind(y))), tolerance = 1e-10)
    }
    if (is.qr(h)) expect_equal(qr.solve(f, y), base::qr.solve(h, y), tolerance = 1e-10)
  }
})

test_that("wrapped QR honors diagonal weights and reconstructs columns", {
  set.seed(100913)
  m <- matrix(rnorm(15), 5L, dimnames = list(letters[1:5], LETTERS[1:3]))
  for (make in list(adgeMatrix, adgCMatrix)) {
    x <- make(m, mode = "exact")
    f <- qr(x)
    h <- qr(amatrix_materialize_host(x))
    for (complete in c(FALSE, TRUE)) {
      d <- seq_len(if (complete) 5L else 3L)
      expect_equal(as.matrix(qr.Q(f, complete = complete, Dvec = d)),
                   as.matrix(qr.Q(h, complete = complete, Dvec = d)), tolerance = 1e-10)
    }
    if (is.qr(h) || "qr.X" %in% getNamespaceExports("Matrix")) {
      ref <- if (is.qr(h)) base::qr.X else qr.X
      expect_equal(qr.X(f), ref(h), tolerance = 1e-10)
      expect_equal(qr.X(f, complete = TRUE), ref(h, complete = TRUE), tolerance = 1e-10)
      expect_equal(qr.X(f, ncol = 2L), ref(h, ncol = 2L), tolerance = 1e-10)
    }
  }
})

test_that("native factor consumers can use wrapped CPU QR", {
  set.seed(100913)
  m <- matrix(rnorm(15), 5L)
  for (make in list(adgeMatrix, adgCMatrix)) {
    x <- make(m, mode = "exact")
    f <- qr(x)
    h <- qr(amatrix_materialize_host(x))
    expect_identical(amatrix_materialize_host(f), h)
    expect_identical(with_amatrix(wrap = TRUE, code = qr2rankMatrix(f)),
                     Matrix::qr2rankMatrix(h))
    if (is.qr(h)) {
      expect_true(is.qr(f))
      expect_identical(Matrix::qr2rankMatrix(f), Matrix::qr2rankMatrix(h))
      expect_equal(base::qr.X(f), base::qr.X(h), tolerance = 1e-10)
    } else {
      expect_identical(with_amatrix(wrap = TRUE, code = qrR(f, backPermute = FALSE)),
                       Matrix::qrR(h, backPermute = FALSE))
    }
  }
})
