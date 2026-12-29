test_that("short expressions preserve values, visibility, names and local assignment", {
  a <- new("dgeMatrix", Dim = c(2L, 2L), x = c(1, 2, 3, 7),
           Dimnames = list(rows = letters[1:2], cols = LETTERS[1:2]))
  product <- a %*% a
  result <- "outer"
  j <- 100L
  run <- function(count) with_amatrix(keep_classes = TRUE, code = {
    for (j in seq_len(count)) result <- a %*% a
    result
  })
  expect_identical(run(0L), "outer")
  expect_identical(run(1L), product)
  expect_identical(run(4L), product)
  expect_identical(result, "outer")
  expect_identical(j, 100L)
  expect_identical(withVisible(with_amatrix(keep_classes = TRUE, code = a %*% a)),
                   withVisible(product))
  expect_identical(withVisible(with_amatrix(keep_classes = TRUE, code = { result <- a %*% a })),
                   withVisible(invisible(product)))
  expect_identical(withVisible(with_amatrix(keep_classes = TRUE, code = for (j in 1:2) t(a))),
                   withVisible(invisible(NULL)))
  promised <- function(z = invisible(7L)) withVisible(with_amatrix(
    keep_classes = TRUE, code = { colSums(a); z }
  ))
  expect_identical(promised(), withVisible(invisible(7L)))
  expect_identical(with_amatrix(keep_classes = TRUE, code = t(a) %*% a), t(a) %*% a)
  expect_identical(with_amatrix(keep_classes = TRUE, code = colMeans(a)), colMeans(a))
  expect_identical(with_amatrix(keep_classes = TRUE, code = crossprod(a)), crossprod(a))
  expect_identical(with_amatrix(keep_classes = TRUE, code = a[, 2L]), a[, 2L])
  expect_true(is(with_amatrix(wrap = TRUE, code = Matrix(a)), "adgeMatrix"))
})

test_that("short scopes recheck their caller and never force unrelated variables", {
  a <- matrix(1:4, 2L)
  f <- function(qr = stop("forced"), colMeans = stop("forced")) {
    with_amatrix(keep_classes = TRUE, code = rowSums(a))
  }
  expect_identical(f(), c(4, 6))
  rowSums <- function(x) invisible(-1)
  expect_identical(f(), -1)
  expect_false(withVisible(f())$visible)
  rm(rowSums)
  expect_identical(f(), c(4, 6))
  count <- 0L
  local({
    makeActiveBinding("rowSums", function() {
      count <<- count + 1L
      function(x) count
    }, environment())
    expect_identical(with_amatrix(keep_classes = TRUE, code = rowSums(a) + rowSums(a)), 3L)
  })
  expect_identical(count, 2L)
  local({
    delayedAssign("rowSums", stop("unused"))
    lockBinding("rowSums", environment())
    expect_identical(with_amatrix(keep_classes = TRUE, code = for (i in 0L:0L) t(a)), NULL)
  })
  local({
    reads <- 0L
    makeActiveBinding("m", function() {
      reads <<- reads + 1L
      matrix(reads, 1L)
    }, environment())
    expect_identical(with_amatrix(keep_classes = TRUE, code = m %*% m), matrix(2, 1L))
    expect_identical(reads, 2L)
  })
  expect_error(with_amatrix(keep_classes = stop("forced"), wrap = NA, code = a), "wrap must")
  expect_error(with_amatrix(keep_classes = NA, code = stop("forced")), "keep_classes must")
})

test_that("forcing an operand restores defaults after success and errors", {
  old <- list(amatrix_default_policy(), amatrix_default_precision())
  on.exit({
    amatrix_set_default_policy(old[[1L]])
    amatrix_set_default_precision(old[[2L]])
  }, add = TRUE)
  amatrix_set_default_policy("auto")
  amatrix_set_default_precision("strict")
  run <- function(x) with_amatrix(keep_classes = TRUE, code = rowSums(x))
  for (fail in c(FALSE, TRUE)) {
    got <- tryCatch(run({
      amatrix_set_default_policy("cpu")
      amatrix_set_default_precision("fast")
      if (fail) stop("bad operand")
      matrix(1:4, 2L)
    }), error = conditionMessage)
    expect_identical(got, if (fail) "bad operand" else c(4, 6))
    expect_identical(amatrix_default_policy(), "auto")
    expect_identical(amatrix_default_precision(), "strict")
  }
})

test_that("dynamic code, returned functions and namespace-only calls use ordinary lookup", {
  x <- new("dgeMatrix", Dim = c(2L, 2L), x = c(1, 2, 3, 4))
  f <- with_amatrix(keep_classes = TRUE, code = function(x) get("colSums")(x))
  expect_identical(f(x), Matrix::colSums(x))
  expect_identical(with_amatrix(keep_classes = TRUE, code = get("rowSums")(x)),
                   Matrix::rowSums(x))
  expect_identical(with_amatrix(keep_classes = TRUE, code = Matrix::t(x)), Matrix::t(x))
  expect_identical(.amatrix_matrix_bindings()$original$qr.solve, qr.solve)
})
