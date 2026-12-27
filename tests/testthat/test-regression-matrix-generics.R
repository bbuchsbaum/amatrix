# Mote bd-01MAW6FV5DJ1K12N7TGB90M67P. Seed 87, 12 x 5 dense and sparse
# QR, 5 x 5 sparse Cholesky, length-six sparse vector. Matrix 1.7-3,
# R 4.5.1 aarch64-apple-darwin20, ordinary CPU double, cold dispatch.
test_that("Matrix methods are available with amatrix alone", {
  set.seed(87)
  s <- sparseMatrix(i = 1:5, j = 1:5, x = 1:5)
  v <- sparseVector(i = c(1L, 3L), x = c(1, 2), length = 6L)
  a <- crossprod(s) + Diagonal(5)
  f <- Cholesky(a)
  expect_identical(format(s), Matrix::format(s))
  expect_identical(tail(s), Matrix::tail(s))
  expect_identical(all.equal(s, s + 1e-14), Matrix::all.equal(s, s + 1e-14))
  expect_equal(toeplitz(v), Matrix::toeplitz(v))
  expect_equal(update(f, a, mult = 1), Matrix::update(f, a, mult = 1))
  if ("qr.X" %in% getNamespaceExports("Matrix")) {
    d <- Matrix(matrix(rnorm(60), 12L), sparse = TRUE)
    q <- qr(d)
    expect_equal(qr.X(q), getExportedValue("Matrix", "qr.X")(q))
  }
})

test_that("public sparse vector and dimname helpers have Matrix semantics", {
  v <- sparseVector(i = c(1L, 3L), x = c(1, 2), length = 6L)
  expect_identical(c.sparseVector(v, v), Matrix::c.sparseVector(v, v))
  expect_identical(is.null.DN(list(NULL, NULL)), Matrix::is.null.DN(list(NULL, NULL)))
  # Some releases deprecate this name. Preserve the exact binding,
  # including any warning, without triggering it in package checks.
  if ("uniqTsparse" %in% getNamespaceExports("Matrix")) {
    expect_identical(getExportedValue("amatrix", "uniqTsparse"),
                     getExportedValue("Matrix", "uniqTsparse"))
  }
})

test_that("the installed Matrix API has no missing public names", {
  api <- getNamespaceExports("Matrix")
  expect_identical(setdiff(api[!startsWith(api, ".")], getNamespaceExports("amatrix")),
                   character())
  for (name in intersect(api, c("cBind", "rBind"))) {
    expect_identical(getExportedValue("amatrix", name), getExportedValue("Matrix", name))
  }
})
