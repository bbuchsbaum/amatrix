# Mote bd-01MB1MK5NEC86KPXPG95MY4BTS. No RNG. Cold strict CPU,
# 3 x 3 and 3 x 2 dense coefficients, plus a 2 x 2 RHS failure.
# R 4.3.2 x86_64-apple-darwin20
# with Matrix 1.5-0 and R 4.5.1 aarch64-apple-darwin20 with Matrix 1.7-3.
# The class-preserving scope forced b before a. When Cholesky(a) failed,
# the diagnostic lost Matrix's argument context and b still ran.
test_that("ordinary solves force each argument once in Matrix's order", {
  a <- new("dgeMatrix", Dim = c(3L, 3L), x = c(8, 2, 1, 2, 6, 3, 1, 3, 7))
  inspect <- function(scoped, indirect) {
    trace <- integer()
    note <- function(i) {
      trace <<- c(trace, i)
      a
    }
    run <- if (scoped) function(x, y) {
      with_amatrix(keep_classes = TRUE, code = solve(x, y))
    } else function(x, y) Matrix::solve(x, y)
    value <- if (indirect) run(note(1L), note(2L)) else if (scoped) {
      with_amatrix(keep_classes = TRUE, code = solve(note(1L), note(2L)))
    } else Matrix::solve(note(1L), note(2L))
    list(trace = trace, value = value)
  }
  for (indirect in c(TRUE, FALSE)) {
    actual <- inspect(TRUE, indirect)
    expected <- inspect(FALSE, indirect)
    expect_identical(actual$trace, expected$trace)
    expect_identical(class(actual$value), class(expected$value))
    expect_equal(actual$value, expected$value, tolerance = 1e-10)
  }
})

test_that("nested factor errors retain argument context and RHS laziness", {
  a <- new("dgeMatrix", Dim = c(3L, 3L), x = c(8, 2, 1, 2, 6, 3, 1, 3, 7))
  inspect <- function(m, scoped) {
    seen <- 0L
    rhs <- function() {
      seen <<- seen + 1L
      diag(3)
    }
    value <- tryCatch(if (scoped) {
      with_amatrix(keep_classes = TRUE, code = solve(Cholesky(m), rhs()))
    } else Matrix::solve(Matrix::Cholesky(m), rhs()), error = conditionMessage)
    list(seen = seen, value = value)
  }
  for (m in list(a, a[, 1:2, drop = FALSE])) {
    expected <- inspect(m, FALSE)
    for (input in list(m, adgeMatrix(m, mode = "exact"))) {
      actual <- inspect(input, TRUE)
      expect_identical(actual$seen, expected$seen)
      expect_identical(class(actual$value), class(expected$value))
      expect_equal(actual$value, expected$value, tolerance = 1e-10)
    }
  }
})

test_that("a failing RHS is evaluated once and keeps Matrix's dispatch diagnostic", {
  a <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 1, 1, 2))
  n <- 0L
  rhs <- function() {
    n <<- n + 1L
    stop("bad right hand side")
  }
  expected <- tryCatch(Matrix::solve(a, rhs()), error = conditionMessage)
  n <- 0L
  actual <- tryCatch(with_amatrix(keep_classes = TRUE, code = solve(a, rhs())),
                     error = conditionMessage)
  expect_identical(n, 1L)
  expect_identical(actual, expected)
})

test_that("forwarded solve promises keep the generic's argument diagnostics", {
  a <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 1, 1, 2))
  ref <- function(x, y) Matrix::solve(x, y)
  run <- function(x, y) with_amatrix(keep_classes = TRUE, code = solve(x, y))
  check <- function(f) {
    list(tryCatch(f(stop("bad coefficient"), stop("unused RHS")), error = conditionMessage),
         tryCatch(f(a, stop("bad RHS")), error = conditionMessage))
  }
  expect_identical(check(run), check(ref))
})
