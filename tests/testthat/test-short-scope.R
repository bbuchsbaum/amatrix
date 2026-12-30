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

test_that("prepared device queries are tied to the registered callback and session", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.test.force = NULL))
  session <- new.env(parent = baseenv())
  session$enabled <- TRUE
  session$probe <- quote(isTRUE(enabled))
  session$ready <- function() session$enabled
  b <- make_recording_backend(new.env(parent = emptyenv()), precision_modes = "fast")
  attr(b, "amatrix.fast_probe") <- list(
    available = b$available, precision_modes = b$precision_modes, ready = session$ready,
    session = session, override = quote(amatrix.test.force)
  )
  check <- function() .Call(am_first_fast, .amatrix_state)
  amatrix_with_test_backend({
    .amatrix_backend_health_mark("mlx", "healthy")
    expect_identical(check(), "mlx")
    session$enabled <- FALSE
    expect_null(check())
    session$enabled <- TRUE
    withr::with_options(list(amatrix.test.force = TRUE), expect_null(check()))
    .amatrix_backend_health_mark("mlx", "unhealthy")
    expect_null(check())
    .amatrix_backend_health_mark("mlx", "healthy")
    expect_identical(check(), "mlx")
    # Once unloaded, even a surviving registration cannot issue the call.
    session$probe <- NULL
    expect_null(check())
    session$probe <- quote(stop("stale query"))
    other <- b
    attr(other, "amatrix.fast_probe")$ready <- function() TRUE
    amatrix_with_test_backend({
      .amatrix_backend_health_mark("mlx", "healthy")
      expect_identical(check(), "mlx")
    }, backend = other, name = "mlx")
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

test_that("literal settings apply before operands and restore nested defaults", {
  settings <- function() list(amatrix_default_policy(), amatrix_default_precision())
  old <- settings()
  on.exit({
    amatrix_set_default_policy(old[[1L]])
    amatrix_set_default_precision(old[[2L]])
  }, add = TRUE)
  amatrix_set_default_policy("auto")
  amatrix_set_default_precision("strict")
  x <- new("dgeMatrix", Dim = c(2L, 1L), x = c(2, -3))
  run <- function(a) with_amatrix(policy = "cpu", precision = "fast",
                                 keep_classes = TRUE, code = rowSums(a))
  for (i in 1:3) {
    # Exercise both a first selection and an already built template.
    seen <- 0L
    expect_identical(run({
      seen <- seen + 1L
      expect_identical(settings(), list("cpu", "fast"))
      expect_identical(with_amatrix(policy = "auto", precision = "strict",
                                    keep_classes = TRUE, code = colSums(x)), -1)
      expect_identical(settings(), list("cpu", "fast"))
      x
    }), c(2, -3))
    expect_identical(seen, 1L)
    expect_identical(settings(), list("auto", "strict"))
    expect_error(run({
      amatrix_set_default_policy("mlx")
      stop("operand error")
    }), "operand error")
    expect_identical(settings(), list("auto", "strict"))
  }
  get_value <- function(value) with_amatrix(policy = "cpu", precision = "fast",
                                            wrap = TRUE, code = value)
  expect_identical(get_value(settings()), list("cpu", "fast"))
  expect_identical(withVisible(get_value(invisible(9L))), withVisible(invisible(9L)))
  expect_identical(settings(), list("auto", "strict"))
})

test_that("nonliteral settings and invalid arguments retain their evaluation order", {
  saved <- list(amatrix_default_policy(), amatrix_default_precision())
  history <- character()
  x <- new("dgeMatrix", x = c(2, 3), Dim = c(2L, 1L))
  value <- with_amatrix(policy = { history <- c(history, "first"); "cpu" },
                        precision = { history <- c(history, amatrix_default_policy()); "strict" },
                        keep_classes = TRUE, code = colMeans(x))
  expect_identical(value, 2.5)
  expect_identical(history, c("first", "cpu"))
  expect_error(with_amatrix(policy = "invalid", precision = stop("too early"),
                            wrap = TRUE, code = NULL), class = "amatrix_bad_arg")
  expect_error(with_amatrix(policy = "cpu", precision = "invalid",
                            keep_classes = TRUE, code = x), class = "amatrix_bad_arg")
  expect_error(with_amatrix(policy = stop("too early"), wrap = TRUE, keep_classes = TRUE,
                            code = x), "requires wrap")
  expect_error(with_amatrix(policy = "cpu", wrap = NA, keep_classes = stop("too early"),
                            code = stop("unused")), "wrap must")
  expect_error(with_amatrix(precision = "strict", wrap = stop("wrap first"),
                            keep_classes = stop("too early"), code = x), "wrap first")
  history <- character()
  observed <- with_amatrix(policy = "cpu", precision = "strict",
                           wrap = { history <- c(history, "wrap"); FALSE },
                           keep_classes = { history <- c(history, "keep"); TRUE },
                           code = rowMeans(x))
  expect_identical(history, c("wrap", "keep"))
  expect_identical(observed, Matrix::rowMeans(x))
  check <- function(keep = TRUE) {
    with_amatrix(policy = "cpu", precision = "strict", wrap = FALSE,
                 keep_classes = keep, code = colMeans(x))
  }
  expect_identical(check(), 2.5)
  expect_error(check(NA), "keep_classes must")
  expect_identical(list(amatrix_default_policy(), amatrix_default_precision()), saved)
  expect_identical(withVisible(with_amatrix(wrap = TRUE, code = NULL)), withVisible(NULL))
  expect_identical(with_amatrix(keep_classes = TRUE, code = x), x)
  expect_identical(with_amatrix(policy = "cpu", wrap = TRUE, code = 17L), 17L)
  expect_true(is.function(with_amatrix(keep_classes = TRUE, code = rowSums)))
  expect_identical(with_amatrix(keep_classes = TRUE, code = rowSums)(x), c(2, 3))
})

test_that("short named blocks retain input identities, storage and lookup order", {
  h <- matrix(c(1L, 2L, NA_integer_, -4L, 5L, 6L), 2L,
              dimnames = list(rows = c("a", "b"), cols = LETTERS[1:3]))
  a <- new("dgeMatrix", Dim = dim(h), Dimnames = dimnames(h), x = as.double(h))
  s <- as(a, "CsparseMatrix")
  w <- adgeMatrix(a, mode = "exact")
  for (value in list(h, h + .5, a, s, w, matrix(0, 0L, 4L),
                     matrix(seq_len(2047L), 1L), matrix(as.double(seq_len(2048L)), 2L))) {
    obj <- with_amatrix(policy = "cpu", wrap = "value", code = value)
    expect_true(validObject(obj))
    expect_identical(as.matrix(obj), as.matrix(value) * 1.0)
    expect_identical(rowSums(obj), with_amatrix(policy = "cpu", wrap = "value",
                                               code = rowSums(value)))
    if (is(value, "adgeMatrix")) expect_identical(obj, value)
    if (length(obj@x)) {
      first <- as.matrix(value)[1L]
      obj@x[1L] <- 1e3
      expect_identical(as.matrix(value)[1L], first)
    }
  }
  reads <- character()
  makeActiveBinding("chosen", function() {
    reads <<- c(reads, amatrix_default_policy())
    h
  }, environment())
  makeActiveBinding("second", function() {
    reads <<- c(reads, "second")
    s
  }, environment())
  result <- with_amatrix(policy = "cpu", wrap = c("chosen", "second", "w"),
                         code = colMeans(chosen))
  expect_identical(reads, c("cpu", "second"))
  expect_identical(result, colMeans(a))
  expect_error(with_amatrix(wrap = c("chosen", "chosen"), code = chosen), "input names")
  expect_error(with_amatrix(wrap = c("chosen", ""), code = NULL), "input names")
  expect_identical(reads, c("cpu", "second"))
  expect_identical(with_amatrix(wrap = "w", code = w), w)
  `input one` <- h
  expect_identical(with_amatrix(wrap = "input one", code = rowSums(`input one`)), rowSums(a))
  expect_identical(with_amatrix(wrap = c(label = "input one"), code = `input one`)@Dimnames,
                   dimnames(h))
  wrong <- matrix(TRUE)
  expect_error(with_amatrix(wrap = c("a", "wrong"), code = a), "wrap input 'wrong'")
  expect_error(with_amatrix(wrap = "absent_matrix", code = a), "absent_matrix")
})
