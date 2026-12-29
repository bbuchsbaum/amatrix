# Mote bd-01MAZVZ689N386YM7XKB0XKNG6. Seed 6201229, 11x6, named
# vector and one-column RHS. R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
# MLX fast, cold factor then resident Q, plus a host explicit factor.
qr_complete_fixture <- function() {
  set.seed(6201229)
  a <- matrix(rnorm(66), 11L, dimnames = list(i = paste0("r", 1:11), j = paste0("c", 1:6)))
  list(a = a, y = setNames(rnorm(11), paste0("y", 1:11)))
}

check_full_qr <- function(f, a) {
  q <- as.matrix(qr.Q(f, complete = TRUE))
  r <- as.matrix(qr.R(f, complete = TRUE))
  expect_identical(dim(q), c(11L, 11L))
  expect_identical(dim(r), dim(a))
  expect_identical(dimnames(r), dimnames(a))
  expect_equal(unname(crossprod(q)), diag(11L), tolerance = 1e-5)
  expect_equal(unname(q %*% r), unname(a), tolerance = 1e-5)
  expect_equal(q[, 1:6], unname(as.matrix(qr.Q(f))), tolerance = 1e-5)
  expect_equal(r[1:6, ], as.matrix(qr.R(f)), tolerance = 1e-5)
  expect_equal(as.matrix(qr.Q(f, complete = TRUE, Dvec = 1:11)),
               q %*% diag(1:11), tolerance = 1e-5)
  if ("qr.X" %in% getNamespaceExports("Matrix")) {
    expect_equal(qr.X(f), a, tolerance = 1e-5)
    expect_equal(qr.X(f, ncol = 3L), a[, 1:3], tolerance = 1e-5)
  }
  expect_equal(base::qr.X(amatrix_materialize_host(f)), a, tolerance = 1e-5)
}

test_that("explicit factors can supply a full orthogonal basis and labelled R", {
  a <- qr_complete_fixture()$a
  f <- base::qr(a)
  z <- amatrix:::.amatrix_wrap_qr(
    list(q = base::qr.Q(f), r = unname(base::qr.R(f)), rank = f$rank),
    adgeMatrix(a, mode = "exact")
  )
  check_full_qr(z, a)
})

test_that("MLX explicit and compact helpers retain dimensions, labels and QR modifiers", {
  skip_if_not_installed("amatrix.mlx")
  skip_if_not(amatrix_backend_status("mlx")$available)
  old <- options(amatrix.mlx.available = TRUE, amatrix.uncalibrated_min_elements = 0,
                 amatrix.mlx.qr_compact_method = "bridge",
                 amatrix.mlx.qr_helper_mode = "native")
  on.exit(options(old), add = TRUE)
  data <- qr_complete_fixture()
  a <- data$a
  y <- data$y
  ref <- base::qr(a)
  for (mode in c("native", "compact")) {
    options(amatrix.mlx.qr_helper_mode = mode)
    x <- adgeMatrix(a, preferred_backend = "mlx", precision = "fast")
    f <- qr(x)
    expect_identical(f$representation, if (mode == "native") "explicit_qr" else "mlx_compact_qr")
    for (op in list(qr.qty, qr.qy, qr.coef, qr.fitted, qr.resid, qr.solve)) {
      expect_equal(op(f, y), op(ref, y), tolerance = 1e-4)
      expect_equal(as.matrix(op(f, cbind(y))), op(ref, cbind(y)), tolerance = 1e-4)
    }
    expect_equal(qr.qy(f, qr.qty(f, y)), y, tolerance = 1e-4)
    check_full_qr(f, a)
    expect_identical(qr(x, LAPACK = TRUE)$pivot, base::qr(a, LAPACK = TRUE)$pivot)
    expect_identical(qr(x, tol = 2)$rank, base::qr(a, tol = 2)$rank)
  }
})
