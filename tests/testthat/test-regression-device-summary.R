# Mote bd-01MB2RBN1XE21TZPZ1QT1BQ9GF. Literal 2 x 3, 8 x 9, 16 x 16 and column matrices, no RNG.
# R 4.5.1 aarch64-apple-darwin20 / Matrix 1.7-3. Strict recording
# backend. Direct S4 calls on deferred, updated and released residents.
.summary_observe <- function(expr) {
  warnings <- character()
  value <- tryCatch(withCallingHandlers(expr, warning = function(w) {
    warnings <<- c(warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  }), error = conditionMessage)
  list(value = value, warnings = warnings)
}

.summary_compare <- function(x, h) {
  for (op in c("sum", "prod", "min", "max", "range", "all", "any")) {
    f <- get(op, baseenv())
    expect_identical(.summary_observe(f(x)), .summary_observe(f(h)), info = op)
    expect_identical(.summary_observe(f(x, na.rm = TRUE)),
                     .summary_observe(f(h, na.rm = TRUE)), info = op)
    expect_identical(.summary_observe(f(x, 1, na.rm = TRUE)),
                     .summary_observe(f(h, 1, na.rm = TRUE)), info = op)
  }
  # Matrix versions differ in the supported tests and result classes.
  ops <- list(mean = mean, trimmed = function(x) mean(x, trim = 0.2, na.rm = TRUE),
              is.na = is.na, is.nan = is.nan, is.finite = is.finite,
              is.infinite = is.infinite, anyNA = anyNA,
              recursive = function(x) anyNA(x, recursive = TRUE),
              as.integer = as.integer, as.logical = as.logical,
              rep = function(x) rep(x, each = 2),
              nnzero = Matrix::nnzero,
              counted = function(x) Matrix::nnzero(x, na.counted = TRUE),
              omitted = function(x) Matrix::nnzero(x, na.counted = FALSE))
  for (op in names(ops)) {
    f <- ops[[op]]
    expect_identical(.summary_observe(f(x)), .summary_observe(f(h)), info = op)
  }
}

test_that("warm scalar calls preserve overflow, missing values and mask classes", {
  for (data in list(c(0, 1), c(NaN, NA_real_), c(NA_real_, NaN),
                    c(-Inf, Inf), c(1e308, 1e308, 0), c(2^54, 1, -2^54),
                    c(-0, +0), numeric())) {
    h <- new("dgeMatrix", Dim = c(length(data), 1L), x = data,
             Dimnames = list(rows = NULL, columns = "a"))
    x <- adgeMatrix(h, mode = "exact")
    .summary_compare(x, h)
  }
})

test_that("dense repetition and coercion preserve warnings and non-vector argument errors", {
  for (shape in list(c(8L, 9L), c(16L, 16L))) {
    h <- new("dgeMatrix", Dim = shape, x = seq_len(prod(shape)) + 0.25)
    x <- adgeMatrix(h, mode = "exact")
    for (times in list(2L, 3, 0, 1.5, NULL, quote(q), quote(f()), identity, new.env())) {
      expect_identical(.summary_observe(rep(x, times)), .summary_observe(rep(h, times)))
    }
    expect_identical(rep(x, each = 3), rep(h, each = 3))
    expect_identical(rep(x, length.out = 11L), rep(h, length.out = 11L))
    for (value in c(-2147483648, -2147483647.9, 2147483647.5, 2147483648, NA, NaN, Inf)) {
      h@x[2L] <- x@x[2L] <- value
      expect_identical(.summary_observe(as.integer(x)), .summary_observe(as.integer(h)))
    }
  }
})

test_that("scalar summaries and predicates see current device data", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()), inplace = TRUE)
  with_registered_backend("summary_values", b, {
    for (values in list(c(0, -1, 2, 0, 1, 3), c(1, NA, NaN, 0, -Inf, Inf))) {
      m <- matrix(values, 2L, dimnames = list(letters[1:2], LETTERS[1:3]))
      x <- as_adgeMatrix.resident_handle(resident_handle(m, "summary_values"),
                                        defer_host = TRUE)
      expect_true(x@finalizer_env$host_deferred)
      ref <- new("dgeMatrix", Dim = dim(m), Dimnames = dimnames(m), x = values)
      .summary_compare(x, ref)
      expect_true(amatrix_release_resident(x))
      .summary_compare(x, ref)
    }
  })
})

test_that("summary calls follow writes through an alias of an eager matrix", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()), inplace = TRUE)
  with_registered_backend("summary_write", b, {
    m <- matrix(1:6 + 0, 2L)
    x <- amatrix_bind_resident(adgeMatrix(m, mode = "exact"), "summary_write")
    h <- resident_handle(x, "summary_write")
    for (delta in c(0, -2, -4)) {
      if (delta) am_ewise_inplace(h, -2, "+")
      ref <- new("dgeMatrix", Dim = dim(m), x = as.vector(m + delta))
      .summary_compare(x, ref)
    }
    expect_true(amatrix_release_resident(x))
    expect_identical(sum(x), sum(m - 4))
  })
})
