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

test_that("automatic short blocks recheck the live driver before using a template", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.test.force = NULL,
                            amatrix.uncalibrated_min_elements = 0))
  x <- new("dgeMatrix", x = c(2, 0, 1, 3), Dim = c(2L, 2L))
  product <- function() with_amatrix(keep_classes = TRUE, code = x %*% x)
  state <- new.env(parent = emptyenv())
  state$probes <- 0L
  state$enabled <- TRUE
  b <- make_recording_backend(state, supported_ops = "matmul", precision_modes = "fast")
  b$available <- function() state$enabled
  hint <- function() {
    state$probes <- state$probes + 1L
    state$enabled
  }
  attr(b, "amatrix.fast_probe") <- list(
    available = b$available, precision_modes = b$precision_modes,
    ready = hint, override = quote(amatrix.test.force)
  )
  amatrix_with_test_backend({
    with_amatrix(policy = "auto", precision = "fast", code = {
      expect_identical(.amatrix_matrix_bindings()$preferred, "mlx")
      before <- state$probes
      expect_equal(product(), x %*% x)
      expect_identical(state$probes, before + 1L)
      expect_identical(state$matmul_resident, 1L)
      withr::with_options(list(amatrix.test.force = TRUE), {
        before <- state$probes
        expect_equal(product(), x %*% x)
        expect_identical(state$probes, before)
      })
      expect_identical(state$matmul_resident, 2L)
      state$enabled <- FALSE
      expect_false(identical(.amatrix_matrix_bindings()$preferred, "mlx"))
      expect_equal(product(), x %*% x)
      state$enabled <- TRUE
      .amatrix_backend_health_mark("mlx", "unhealthy", "disabled")
      expect_false(identical(.amatrix_default_fast_backend(), "mlx"))
      expect_equal(product(), x %*% x)
      .amatrix_backend_health_mark("mlx", "healthy")
      expect_identical(state$matmul_resident, 2L)
      for (field in c("available", "precision_modes")) {
        other <- b
        other[[field]] <- if (field == "available") function() stop("failed") else
          function() "strict"
        amatrix_with_test_backend({
          expect_null(.Call(am_first_fast, .amatrix_state))
          expect_false(identical(.amatrix_default_fast_backend(), "mlx"))
          expect_equal(product(), x %*% x)
        }, backend = other, name = "mlx")
      }
      expect_equal(product(), x %*% x)
      expect_identical(state$matmul_resident, 3L)
    })
  }, backend = b, name = "mlx")
})

test_that("prepared short expressions honor explicit settings, masks and errors", {
  withr::local_options(amatrix.optional_backends = FALSE)
  old <- list(amatrix_default_policy(), amatrix_default_precision())
  run <- function(x) with_amatrix(policy = "cpu", precision = "fast",
                                 keep_classes = TRUE, code = rowSums(x))
  mat <- new("dgeMatrix", x = c(2, 3), Dim = c(2L, 1L))
  expect_identical(run(mat), rowSums(mat))
  expect_error(run({
    expect_identical(amatrix_default_precision(), "fast")
    expect_identical(amatrix_default_policy(), "cpu")
    stop("interrupted")
  }), "interrupted")
  expect_identical(list(amatrix_default_policy(), amatrix_default_precision()), old)
  rowSums <- function(x) invisible(19)
  expect_identical(withVisible(run(mat)), withVisible(invisible(19)))
})
