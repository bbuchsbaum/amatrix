# Mote bd-01MAV087ZNMX53FCVW0VBSB3BE
# Deterministic (no RNG), 2x3, 4x2, 3x1, 1x3 and 3x3 fixtures.
# CPU strict, cold, R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.

test_that("the standard Matrix constructors and helpers are available on attach", {
  api <- c("Matrix", "sparseMatrix", "Diagonal", "bdiag", "drop0", "nnzero",
           "rsparsematrix", "sparseVector", "bandSparse", "sparse.model.matrix",
           "forceSymmetric", "tril", "triu", "rankMatrix", "Cholesky", "lu",
           "nearPD", "readMM", "writeMM")
  expect_true(all(api %in% getNamespaceExports("amatrix")))
  for (name in api) {
    expect_identical(getExportedValue("amatrix", name), getExportedValue("Matrix", name))
  }
})

test_that("two lazy transposes multiply in the correct order", {
  a <- matrix(1:6 + 0, 2, dimnames = list(NULL, letters[1:3]))
  b <- matrix(1:8 + 0, 4, dimnames = list(LETTERS[1:4], NULL))
  out <- t(adgeMatrix(a)) %*% t(adgeMatrix(b))
  expect_s4_class(out, "adgeMatrix")
  expect_equal(as.matrix(out), t(a) %*% t(b))
  exact <- t(adgeMatrix(a, mode = "exact")) %*% t(adgeMatrix(b, backend = "cpu", precision = "fast"))
  expect_identical(exact@precision, "strict")
  expect_equal(as.matrix(exact), t(a) %*% t(b))
  expect_error(t(adgeMatrix(a)) %*% t(adgeMatrix(t(b))))
})

test_that("vector promotion follows Matrix in outer products", {
  for (make in list(adgeMatrix, adgCMatrix)) {
    x <- make(matrix(c(1, 0, 2), 3, dimnames = list(letters[1:3], NULL)))
    for (v in list(1:4, c(TRUE, FALSE), numeric(), c(a = 1, b = 2))) {
      host <- amatrix_materialize_host(x)
      expect_equal(as.matrix(x %*% v), as.matrix(host %*% v))
      expect_equal(as.matrix(crossprod(t(x), v)), as.matrix(Matrix::crossprod(t(host), v)))
    }
  }
})

test_that("row and column summaries follow Matrix's sparseResult rules", {
  m <- matrix(c(NA, 0, 0, 2, 0, 5), 2, dimnames = list(letters[1:2], LETTERS[1:3]))
  for (x in list(adgeMatrix(m), adgCMatrix(m), t(adgeMatrix(m)))) {
    for (fun in list(rowSums, colSums, rowMeans, colMeans)) {
      for (remove in c(TRUE, FALSE)) {
        # Matrix 1.5-4.1 rejects sparseResult for dense input.
        summarize <- function(z) tryCatch(fun(z, na.rm = remove, sparseResult = TRUE),
                                          error = identity)
        expected <- summarize(amatrix_materialize_host(x))
        actual <- summarize(x)
        if (inherits(expected, "error")) {
          expect_false(is(x, "adgCMatrix"))
          expect_match(conditionMessage(expected), "sparseResult")
          expect_s3_class(actual, "error")
          expect_identical(conditionMessage(actual), conditionMessage(expected))
        } else {
          expect_identical(actual, expected)
        }
      }
    }
  }
})

test_that("sparse products stay compressed and get independent identities", {
  x <- adgCMatrix(matrix(c(1, 0, 0, 2, 0, 0, 0, 0, 3), 3))
  host <- amatrix_materialize_host(x)
  for (f in list(crossprod, tcrossprod, function(z) z %*% z)) {
    out <- f(x)
    expect_s4_class(out, "adgCMatrix")
    expect_true(validObject(out))
    expect_equal(as.matrix(out), as.matrix(f(host)))
    expect_false(identical(out@object_id, x@object_id))
    expect_false(identical(out@finalizer_env, x@finalizer_env))
    expect_identical(out@preferred_backend, x@preferred_backend)
  }
})

test_that("a left vector can expand against a single row or column", {
  for (make in list(adgeMatrix, adgCMatrix)) {
    col <- make(matrix(c(3, 0, 2), 3))
    row <- make(matrix(c(3, 0, 2), 1))
    for (v in list(numeric(), 1:4)) {
      expect_equal(as.matrix(tcrossprod(v, col)),
                   as.matrix(Matrix::tcrossprod(v, amatrix_materialize_host(col))))
      expect_equal(as.matrix(v %*% row), as.matrix(v %*% amatrix_materialize_host(row)))
    }
  }
})

test_that("Matrix generics work on sparse inputs after amatrix attach", {
  x <- Matrix::sparseMatrix(i = 1:2, j = 1:2, x = c(2, 4))
  for (s in list(x, adgCMatrix(x))) {
    expect_equal(det(s), 8)
    expect_equal(determinant(s)$modulus, Matrix::determinant(x)$modulus)
    expect_equal(summary(s)$x, c(2, 4))
    expect_equal(suppressWarnings(rcond(s)), suppressWarnings(Matrix::rcond(x)))
    expect_equal(as.matrix(chol2inv(s)), as.matrix(Matrix::chol2inv(x)))
    expect_equal(as.matrix(diff(s)), as.matrix(Matrix::diff(x)))
  }
})

test_that("Gram products mirror both triangles across tile boundaries", {
  set.seed(124)
  for (shape in list(c(0, 7), c(8, 0), c(1, 1), c(31, 33), c(70, 65))) {
    m <- matrix(rnorm(prod(shape)), shape[1], shape[2],
                dimnames = list(rows = as.character(seq_len(shape[1])),
                                cols = as.character(seq_len(shape[2]))))
    x <- adgeMatrix(m, mode = "exact")
    host <- amatrix_materialize_host(x)
    for (f in list(crossprod, tcrossprod)) {
      out <- f(x)
      expect_true(validObject(out))
      expect_identical(out@precision, "strict")
      # Older Matrix calls DSYRK with an invalid leading dimension for
      # zero rows. The sum over zero rows is zero for every pair of columns.
      expected <- if (!nrow(m) && identical(f, crossprod) &&
                      utils::packageVersion("Matrix") <= "1.6-1.1") {
        matrix(0, ncol(m), ncol(m), dimnames = list(colnames(m), colnames(m)))
      } else as.matrix(f(host))
      expect_equal(as.matrix(out), expected, tolerance = 1e-10)
      expect_identical(out@x, as.double(t(as.matrix(out))))
    }
  }
  special <- matrix(c(NA_real_, 1, NaN, 0, Inf, 2), 2)
  expect_equal(as.matrix(crossprod(adgeMatrix(special))),
               as.matrix(Matrix::crossprod(amatrix_materialize_host(adgeMatrix(special)))))
})

test_that("adopting CSC storage preserves validation and copy-on-modify", {
  x <- Matrix::sparseMatrix(i = 1:2, j = 1:2, x = c(3, 7))
  a <- adgCMatrix(x)
  b <- a * 2
  b[1, 1] <- 0
  expect_equal(a[1, 1], 3)
  expect_equal(x[1, 1], 3)
  expect_true(validObject(b))
  x@i[1] <- 99L
  expect_error(adgCMatrix(x))
})

test_that("Matrix structural utilities and logical products are available", {
  a <- Matrix::sparseMatrix(i = 1:2, j = 1:2, x = c(2, 4))
  expect_equal(drop(a[, 1, drop = FALSE]), c(2, 0))
  expect_true(isDiagonal(a))
  expect_true(isTriangular(a))
  expect_equal(as.matrix(a %&% a), diag(TRUE, 2))
  expect_equal(as.matrix(band(a, 0, 0)), as.matrix(a))
})
