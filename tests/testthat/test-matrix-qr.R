test_that("ordinary QR factors and helpers retain their exact Matrix contracts", {
  exercise <- function(x, y) {
    fac <- qr(x)
    list(fac, qr.Q(fac), qr.Q(fac, complete = TRUE), qr.R(fac),
         qr.R(fac, complete = TRUE), qr.qy(fac, y), qr.qty(fac, y),
         qr.coef(fac, y), qr.solve(fac, y), qr.fitted(fac, y), qr.resid(fac, y))
  }
  local_qr <- with_amatrix(keep_classes = TRUE, code = {
    f <- exercise
    environment(f) <- environment()
    f
  })
  for (named in c(FALSE, TRUE)) for (nr in c(3L, 5L)) {
    a <- matrix(c(1, 0, -2, 1, 3, 7, 0, 1, 9, 4, 3, 2, 7, 3, 8)[seq_len(3L * nr)], nr)
    b <- matrix(seq_len(nr * 2L) + 0, nr)
    if (named) {
      dimnames(a) <- list(rows = letters[seq_len(nr)], cols = LETTERS[1:3])
      dimnames(b) <- list(person = rownames(a), score = c("score1", "score2"))
    }
    x <- new("dgeMatrix", x = as.double(a), Dim = dim(a),
             Dimnames = if (named) dimnames(a) else list(NULL, NULL))
    for (y in list(b, b[, 1L], b[, 1L, drop = FALSE])) {
      got <- local_qr(x, y)
      ref <- exercise(x, y)
      for (i in seq_along(ref)) {
        expect_identical(class(got[[i]]), class(ref[[i]]))
        expect_identical(attributes(got[[i]]), attributes(ref[[i]]))
        expect_equal(got[[i]], ref[[i]], tolerance = 1e-10)
      }
    }
  }
})

test_that("QR options, singular factors, custom bindings and sparse helpers survive the scope", {
  x <- new("dgeMatrix", x = c(1, 2, 3, 1, 2, 3), Dim = c(3L, 2L))
  special <- function(x) {
    a <- qr(x)
    q <- qr(x, LAPACK = TRUE)
    list(a, qr.coef(a, c(1, 2, 4)), qr.Q(a, Dvec = 2:3), qr.R(a),
         q, qr.Q(q), qr.Q(q, complete = TRUE), qr.R(q), qr.qty(q, 1:3 + 0))
  }
  scoped <- with_amatrix(keep_classes = TRUE, code = {
    f <- special
    environment(f) <- environment()
    f
  })
  expect_equal(scoped(x), special(x))
  expect_error(with_amatrix(keep_classes = TRUE, code = qr.solve(qr(x), 1:3)))
  s <- Matrix::sparseMatrix(i = 1:3, j = c(1, 1, 2), x = c(2, 1, 3))
  # Older Matrix versions warn about sparse permutations.
  observe <- function(expr) {
    warnings <- character()
    value <- withCallingHandlers(expr, warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
    list(value = value, warnings = warnings)
  }
  got <- observe(with_amatrix(keep_classes = TRUE, code = list(qr.Q(qr(s)), qr.R(qr(s)))))
  expect_equal(got, observe(list(qr.Q(qr(s)), qr.R(qr(s)))))
  local({
    qr.R <- function(qr) "called"
    expect_identical(with_amatrix(keep_classes = TRUE, code = qr.R(qr(x))), "called")
  })
})
