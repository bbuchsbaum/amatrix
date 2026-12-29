# Validate the default CPU QR helpers against base, independently of the
# Matrix methods. The same factor and RHS must survive every operation.
test_that("native dense QR helpers preserve both inputs across repeated use", {
  set.seed(730229)
  for (dims in list(c(1L, 1L), c(4L, 4L), c(9L, 3L), c(64L, 32L), c(31L, 16L))) {
    n <- dims[1L]
    p <- dims[2L]
    m <- matrix(rnorm(n * p), n)
    f <- qr(adgeMatrix(m, mode = "exact"))
    h <- base::qr(m)
    original <- serialize(f, NULL)
    for (complete in c(FALSE, TRUE)) {
      for (op in list(qr.R, qr.Q)) {
        got <- op(f, complete = complete)
        expect_s4_class(got, "adgeMatrix")
        expect_true(validObject(got))
        expect_equal(as.matrix(got), op(h, complete = complete), tolerance = 1e-10)
      }
    }
    for (rhs in list(rnorm(n), matrix(rnorm(n), n), matrix(rnorm(n * 7L), n))) {
      before <- serialize(rhs, NULL)
      for (op in list(qr.qy, qr.qty, qr.resid, qr.fitted, qr.coef, qr.solve)) {
        got <- op(f, rhs)
        if (is.matrix(rhs)) {
          expect_s4_class(got, "adgeMatrix")
          expect_true(validObject(got))
          got <- as.matrix(got)
        }
        expect_equal(got, op(h, rhs), tolerance = 1e-10)
      }
      expect_identical(serialize(rhs, NULL), before)
    }
    expect_identical(serialize(f, NULL), original)
  }
})

test_that("QR helpers keep base special cases and errors", {
  set.seed(199406)
  m <- matrix(rnorm(24L), 6L)
  for (x in list(cbind(m, m[, 1L]), t(m), m)) {
    y <- 1:nrow(x)
    h <- base::qr(x)
    f <- qr(adgeMatrix(x, mode = "exact"))
    expect_equal(qr.coef(f, y), base::qr.coef(h, y), tolerance = 1e-10)
    expect_equal(qr.fitted(f, y, k = 2L), base::qr.fitted(h, y, k = 2L), tolerance = 1e-10)
    expect_error(qr.qty(f, as.double(y[-1L])), "number of rows")
    b <- as.double(y)
    b[1L] <- NaN
    expect_error(qr.qy(f, b))
    expect_equal(qr.coef(f, b), base::qr.coef(h, b), tolerance = 1e-10)
  }
})

test_that("named QR and its axes agree with base, including after pivoting", {
  set.seed(736211)
  a <- matrix(rnorm(35), 7L, dimnames = list(i = letters[1:7], j = LETTERS[1:5]))
  b <- matrix(rnorm(21), 7L, dimnames = list(y = letters[8:14], response = LETTERS[6:8]))
  for (x in list(a, a[, c(1, 1, 3, 4, 5)])) {
    f <- qr(adgeMatrix(x, mode = "exact"))
    h <- base::qr(x)
    expect_identical(amatrix_materialize_host(f), h)
    for (complete in c(TRUE, FALSE)) {
      expect_equal(as.matrix(qr.R(f, complete)), base::qr.R(h, complete))
      expect_equal(as.matrix(qr.Q(f, complete)), base::qr.Q(h, complete))
    }
    for (op in list(qr.coef, qr.qy, qr.qty, qr.fitted, qr.resid)) {
      expect_equal(op(f, b[, 1L]), op(h, b[, 1L]), tolerance = 1e-10)
      expect_equal(as.matrix(op(f, b)), op(h, b), tolerance = 1e-10)
    }
  }
})
