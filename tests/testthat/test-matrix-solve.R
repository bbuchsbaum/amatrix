test_that("ordinary dense solves keep Matrix dimensions, classes and labels", {
  local_solve <- with_amatrix(policy = "cpu", keep_classes = TRUE, code = solve)
  a <- new("dgeMatrix", Dim = c(3L, 3L), x = c(4, 2, 1, 1, 3, -1, 0, 2, 3),
           Dimnames = list(row = letters[1:3], col = letters[4:6]))
  d <- matrix(1:6 + 0, 3L, dimnames = list(lhs = LETTERS[1:3], rhs = LETTERS[4:5]))
  m <- new("dgeMatrix", Dim = dim(d), Dimnames = dimnames(d), x = as.vector(d))
  for (rhs in list(NULL, c(1, 3, 2), c(a = 2L, b = 3L, c = 4L), c(FALSE, TRUE, TRUE),
                   d, d[, 1L, drop = FALSE], m, Matrix::Diagonal(3L))) {
    ref <- if (is.null(rhs)) solve(a) else solve(a, rhs)
    got <- if (is.null(rhs)) local_solve(a) else local_solve(a, rhs)
    expect_identical(class(got), class(ref))
    expect_identical(dimnames(got), dimnames(ref))
    expect_identical(names(got), names(ref))
    expect_equal(got, ref, tolerance = 1e-10)
  }
  expect_equal(local_solve(a, d, tol = 0), solve(a, d, tol = 0))
  expect_error(local_solve(a, 1:2))
  singular <- function(fun) {
    warnings <- character()
    err <- tryCatch(withCallingHandlers(
      fun(new("dgeMatrix", Dim = c(2L, 2L), x = c(1, 1, 2, 2))),
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      }
    ), error = conditionMessage)
    list(error = err, warnings = warnings)
  }
  ref <- singular(Matrix::solve)
  expect_type(ref$error, "character")
  expect_identical(singular(local_solve), ref)
  local({
    solve <- function(a, b, ...) "user"
    expect_identical(with_amatrix(keep_classes = TRUE, code = solve(a)), "user")
  })
})

test_that("explicit dense LU solves keep Matrix pivoting and dimension labels", {
  a <- new("dgeMatrix", Dim = c(3L, 3L), x = c(0, 7, 1, 1, 2, 1, 0, 1, 1),
           Dimnames = list(row = letters[1:3], col = letters[4:6]))
  f <- Matrix::lu(a)
  y <- matrix(seq_len(6) + 0, 3, dimnames = list(R = LETTERS[1:3], C = c("B", "A")))
  fun <- with_amatrix(keep_classes = TRUE, code = solve)
  outcome <- function(op, b) tryCatch(op(f, b), error = function(e) "no method")
  for (rhs in list(y, y[, 1L, drop = FALSE], y[, 1L], unname(y), a)) {
    expected <- outcome(solve, rhs)
    actual <- outcome(fun, rhs)
    expect_identical(class(actual), class(expected))
    expect_identical(dimnames(actual), dimnames(expected))
    expect_equal(actual, expected, tolerance = 1e-10)
  }
})

test_that("ordinary Matrix solves use the selected device and release its keys", {
  withr::local_options(list(amatrix.uncalibrated_min_elements = 0))
  capture <- new.env(parent = emptyenv())
  backend <- make_recording_backend(capture, supported_ops = "solve", precision_modes = "fast")
  backend$solve_resident <- function(a_key, b_key, out_key) {
    capture$keys <- c(a_key, b_key, out_key)
    a <- backend$resident_materialize(a_key)
    b <- backend$resident_materialize(b_key)
    ans <- unname(base::solve(a, b))
    backend$resident_store(out_key, ans)
    ans
  }
  a <- new("dgeMatrix", Dim = c(2L, 2L), x = c(2, -1, 1, 3))
  amatrix_with_test_backend({
    got <- with_amatrix(policy = "mlx", precision = "fast", keep_classes = TRUE,
                        code = solve(a, a))
    expect_identical(class(got), class(a))
    expect_equal(got, solve(a, a))
    expect_length(capture$keys, 3L)
    expect_false(any(vapply(capture$keys, backend$resident_has, logical(1))))
    capture$keys <- NULL
    nested <- with_amatrix(policy = "mlx", precision = "fast", keep_classes = TRUE,
                           code = solve(identity(a), identity(a)))
    expect_identical(class(nested), class(a))
    expect_equal(nested, got)
    expect_length(capture$keys, 3L)
    expect_false(any(vapply(capture$keys, backend$resident_has, logical(1))))
  }, backend = backend, name = "mlx")
})
