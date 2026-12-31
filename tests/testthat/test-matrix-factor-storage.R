# Mote bd-01MB1W4D2PZ7CK6VQB8WWVRPPV. Strict CPU, cold inputs and
# Matrix-owned caches on the second call. No random inputs.
.storage_observe <- function(expr) {
  warnings <- character()
  value <- tryCatch(withCallingHandlers(expr, warning = function(w) {
    warnings <<- c(warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  }), error = function(e) list(error = conditionMessage(e)))
  list(value = value, warnings = warnings)
}

test_that("retained sparse QR respects ordering, augmentation and cache replacement", {
  run <- with_amatrix(keep_classes = TRUE, code = function(x, ...) qr(x, ...))
  x <- new("dgCMatrix", Dim = c(4L, 2L), i = c(0L, 3L, 1L, 2L),
           p = c(0L, 2L, 4L), x = c(3, 1, 4, -2),
           Dimnames = list(rows = letters[1:4], cols = LETTERS[1:2]))
  empty_column <- new("dgCMatrix", Dim = x@Dim, i = x@i[1:2], p = c(0L, 2L, 2L),
                      x = x@x[1:2], Dimnames = x@Dimnames)
  for (object in list(x, empty_column)) {
    for (order in list(NULL, 0L, 1L, 2L, 3L)) {
      a <- unserialize(serialize(object, NULL))
      b <- unserialize(serialize(object, NULL))
      if (!is.null(order)) {
        expect_identical(.storage_observe(run(b, order = order)),
                         .storage_observe(Matrix::qr(a, order = order)))
      }
      for (i in 1:4) {
        if (i == 3L) {
          a[1L, 1L] <- -2
          b[1L, 1L] <- -2
        }
        expected <- .storage_observe(Matrix::qr(a))
        actual <- .storage_observe(run(b))
        expect_identical(actual$warnings, expected$warnings)
        expect_identical(actual$value, expected$value)
        expect_identical(b@factors, a@factors)
      }
    }
  }
})

test_that("chol2inv preserves both dense layouts, labels and the unused triangle", {
  run <- with_amatrix(keep_classes = TRUE, code = function(x) chol2inv(x))
  for (u in c("U", "L")) for (d in c("N", "U")) {
    for (pivot in c(2, 0, NA_real_)) {
      h <- new("dtrMatrix", Dim = c(2L, 2L), x = c(pivot, 6, 4, 3), uplo = u,
               diag = d, Dimnames = list(rows = letters[1:2], cols = LETTERS[1:2]))
      for (x in list(h, Matrix::pack(h))) {
        before <- serialize(x, NULL)
        b <- .storage_observe(Matrix::chol2inv(unserialize(before)))
        a <- .storage_observe(run(x))
        expect_equal(a, b, tolerance = 1e-10)
        expect_identical(class(a$value), class(b$value))
        if (isS4(a$value)) {
          expect_identical(a$value@Dimnames, b$value@Dimnames)
          expect_identical(a$value@uplo, b$value@uplo)
          expect_equal(a$value@x, b$value@x, tolerance = 1e-10)
          a$value@x[1L] <- 101
        }
        expect_identical(x, unserialize(before))
      }
    }
  }
})

test_that("Schur factors retain real, complex and symmetric storage", {
  run <- with_amatrix(keep_classes = TRUE, code = function(x) Schur(x))
  for (a in list(matrix(3, 1L), matrix(c(0, 1, -1, 0), 2L),
                 matrix(c(6, 1, 0, 2, 5, 2, 0, 4, 10), 3L),
                 matrix(c(1, 0, 3, 2, 2, 2, -3, 1, 4), 3L),
                 matrix(c(1, NA, 3, 1), 2L), matrix(1:6, 2L))) {
    h <- new("dgeMatrix", Dim = dim(a), x = as.double(a),
             Dimnames = list(rows = letters[seq_len(nrow(a))], cols = LETTERS[seq_len(ncol(a))]))
    cases <- list(h)
    if (nrow(a) == ncol(a)) {
      cases <- c(cases, list(Matrix::forceSymmetric(h, "L"), Matrix::forceSymmetric(h, "U")))
    }
    for (x in cases) {
      before <- serialize(x, NULL)
      ref <- .storage_observe(Matrix::Schur(unserialize(before)))
      ans <- .storage_observe(run(x))
      expect_identical(ans$warnings, ref$warnings)
      expect_identical(class(ans$value), class(ref$value))
      expect_equal(ans$value, ref$value, tolerance = 1e-10)
      expect_identical(x@x, unserialize(before)@x)
      if (isS4(ans$value)) {
        expect_identical(class(ans$value@Q), class(ref$value@Q))
        expect_identical(class(ans$value@T), class(ref$value@T))
        expect_identical(dimnames(ans$value), dimnames(ref$value))
      }
    }
  }
})

test_that("both stored triangles, permutations and existing caches yield Matrix factors", {
  run <- with_amatrix(keep_classes = TRUE, code = function(x) {
    list(.storage_observe(chol(x)), .storage_observe(Cholesky(x)),
         .storage_observe(lu(x)), .storage_observe(BunchKaufman(x)))
  })
  ref <- run
  environment(ref) <- environment()
  h <- new("dgeMatrix", Dim = c(3L, 3L), x = c(8, 2, 1, 2, 6, 3, 1, 3, 7),
           Dimnames = list(rows = letters[1:3], cols = LETTERS[1:3]))
  s <- as(h, "CsparseMatrix")
  cases <- list(h, s)
  for (u in c("L", "U")) {
    sym <- Matrix::forceSymmetric(h, u)
    cases <- c(cases, list(sym, Matrix::pack(sym), Matrix::forceSymmetric(s, u)))
  }
  for (x in cases) {
    a <- unserialize(serialize(x, NULL))
    b <- unserialize(serialize(x, NULL))
    for (i in 1:2) {
      expected <- ref(a)
      actual <- run(b)
      expect_equal(actual, expected, tolerance = 1e-10)
      expect_identical(lapply(actual, function(z) class(z$value)),
                       lapply(expected, function(z) class(z$value)))
      expect_identical(names(b@factors), names(a@factors))
    }
  }
  # An alternative sparse ordering can live in the same factors slot.
  # The first default call must still go through the installed method.
  seeded <- Matrix::forceSymmetric(s)
  invisible(.storage_observe(Matrix::Cholesky(seeded, perm = FALSE, LDL = FALSE, super = FALSE)))
  alt <- with_amatrix(keep_classes = TRUE, code = function(x) Cholesky(x))
  expect_equal(.storage_observe(alt(unserialize(serialize(seeded, NULL)))),
               .storage_observe(Matrix::Cholesky(seeded)), tolerance = 1e-10)
  invisible(.storage_observe(Matrix::lu(s, order = 0L)))
  alt <- with_amatrix(keep_classes = TRUE, code = function(x) lu(x))
  expect_equal(.storage_observe(alt(unserialize(serialize(s, NULL)))),
               .storage_observe(Matrix::lu(s)), tolerance = 1e-10)
})
