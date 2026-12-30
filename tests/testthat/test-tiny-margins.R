test_that("tiny summaries survive R replacement, reuse, serialization and collection", {
  a <- new("dgeMatrix", x = c(1, 2, -3, 4, 5, 6), Dim = c(2L, 3L))
  x <- adgeMatrix(a, mode = "exact")
  for (op in list(rowSums, colSums, rowMeans, colMeans)) {
    reference <- op(a)
    for (i in seq_len(40L)) v <- op(x)
    expect_identical(v, reference)
    v[1] <- 1e10
    names(v) <- seq_along(v)
    expect_identical(op(x), reference)
    # These copies share the same object id and finalizer environment.
    changed <- x
    changed@x[2L] <- 100
    reshaped <- x
    reshaped@Dim <- rev(x@Dim)
    titled <- x
    titled@Dimnames <- list(rows = letters[1:2], cols = LETTERS[1:3])
    roundtrip <- unserialize(serialize(x, NULL))
    for (other in list(changed, reshaped, titled, roundtrip)) {
      expect_identical(op(other), op(amatrix_materialize_host(other)))
      expect_identical(op(x), reference)
    }
    expect_identical(op(x, na.rm = TRUE), op(a, na.rm = TRUE))
  }
  # Weak records must not retain a discarded input in a long R session.
  collected <- FALSE
  exercise <- function() {
    z <- adgeMatrix(a, mode = "exact")
    reg.finalizer(z@finalizer_env, function(e) collected <<- TRUE)
    for (i in seq_len(40L)) invisible(rowSums(z))
    invisible(NULL)
  }
  exercise()
  gc()
  gc()
  expect_true(collected)
})

test_that("tiny eager copies stop supplying answers when the live driver takes over", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.test.force = NULL))
  counter <- new.env(parent = emptyenv())
  b <- make_recording_backend(counter)
  b$supports_resident <- function(...) TRUE
  attr(b$supports, "amatrix.dense_min_dim") <- list(override = quote(amatrix.test.force))
  attr(b$supports_resident, "amatrix.cached_margin_max") <- 64L
  b$rowSums_resident <- function(...) c(41, 42)
  a <- matrix(c(1, NA, 3, 2, 4, 8), 2L)
  amatrix_with_test_backend(local({
    x <- amatrix_bind_resident(adgeMatrix(a, backend = "amatrix_test", precision = "fast",
                                          policy = "auto"), "amatrix_test")
    on.exit(amatrix_release_resident(x), add = TRUE)
    warm <- function() {
      for (i in seq_len(40L)) result <- rowSums(x, na.rm = TRUE)
      expect_identical(result, base::rowSums(a, na.rm = TRUE))
      result[1L] <- -100
      expect_identical(rowSums(x, na.rm = TRUE), base::rowSums(a, na.rm = TRUE))
    }
    warm()
    withr::with_options(list(amatrix.test.force = TRUE),
      expect_identical(rowSums(x, na.rm = TRUE), c(41, 42)))
    cache <- x@finalizer_env$cache_state
    warm()
    cache$host_cache_valid <- FALSE
    expect_identical(rowSums(x, na.rm = TRUE), c(41, 42))
    cache$host_cache_valid <- TRUE
    warm()
    cache$modified <- TRUE
    expect_identical(rowSums(x, na.rm = TRUE), c(41, 42))
    cache$modified <- NULL
    warm()
    x@finalizer_env$host_view <- TRUE
    expect_identical(rowSums(x, na.rm = TRUE), c(41, 42))
    x@finalizer_env$host_view <- NULL
    warm()
    b$supports_resident <- function(...) TRUE
    b$rowSums_resident <- function(...) c(51, 52)
    amatrix_register_backend("amatrix_test", b, overwrite = TRUE)
    expect_identical(rowSums(x, na.rm = TRUE), c(51, 52))
  }), backend = b, name = "amatrix_test")
})

test_that("a write through another handle invalidates every warm eager margin", {
  skip_if_not_installed("amatrix.mlx")
  withr::local_options(amatrix.mlx.available = NULL, amatrix.defer_host = FALSE)
  skip_if_not(isTRUE(try(amatrix.mlx::amatrix_mlx_is_available(), silent = TRUE)),
              "mlx backend not available")
  old <- amatrix_default_policy()
  on.exit(amatrix_set_default_policy(old), add = TRUE)
  amatrix_set_default_policy("auto")
  expect_identical(amatrix_backend_health_probe("mlx")$status, "healthy")
  margins <- function(x) {
    list(rowSums(x), colSums(x), rowMeans(x), colMeans(x),
         rowSums(x, TRUE), colSums(x, TRUE), rowMeans(x, TRUE), colMeans(x, TRUE))
  }
  for (n in c(4L, 32L, 33L)) {
    m <- matrix((seq_len(n * 32L) %% 59L - 27) / 8, n)
    m[1L, 1L] <- NA_real_
    m[2L, 2L] <- NaN
    ref <- new("dgeMatrix", Dim = dim(m), x = as.vector(m))
    x <- amatrix_bind_resident(adgeMatrix(ref, mode = "fast", policy = "auto"), "mlx")
    h <- resident_handle(x, "mlx")
    for (i in seq_len(24L)) result <- margins(x)
    expect_identical(result, margins(ref))
    am_sweep_inplace(h, 1L, 2, "+")
    ref@x <- ref@x + 2
    expect_identical(margins(x), margins(ref))
    expect_true(amatrix_release_resident(x))
    expect_identical(margins(x), margins(ref))
  }
})

test_that("interleaved margins and scalar totals keep their inputs and flags separate", {
  summarize <- function(x) {
    list(rowSums(x), colSums(x), rowMeans(x), colMeans(x),
         rowSums(x, TRUE), colSums(x, TRUE), rowMeans(x, TRUE), colMeans(x, TRUE),
         sum(x), prod(x), sum(x, na.rm = TRUE), prod(x, na.rm = TRUE))
  }
  matrices <- lapply(seq_len(19L), function(i) {
    n <- c(16L, 32L, 64L)[1L + i %% 3L]
    v <- rep_len(c(1, 0.5, 2, 1), n * 64L)
    v[i] <- if (i %% 2L) NA_real_ else i
    new("dgeMatrix", Dim = c(n, 64L), x = v)
  })
  inputs <- lapply(matrices, adgeMatrix, mode = "exact")
  expected <- lapply(matrices, summarize)
  for (i in 1:5) actual <- lapply(inputs, summarize)
  expect_identical(actual, expected)
  actual[[2L]][[1L]][1L] <- -100
  actual[[2L]][[9L]][1L] <- 42
  gc()
  expect_identical(lapply(inputs, summarize), expected)
  edited <- inputs[[2L]]
  edited@x[2L] <- 17
  expect_identical(summarize(edited), summarize(amatrix_materialize_host(edited)))
  expect_identical(summarize(inputs[[2L]]), expected[[2L]])
})

test_that("changing lengths of reduction bursts preserve the current values and axes", {
  reps <- c(1L, 4L, 8L, 17L, 40L, 8L, 40L)
  for (op in list(rowSums, colSums, rowMeans, colMeans)) {
    for (i in seq_along(reps)) {
      nr <- c(3L, 31L, 32L, 33L, 32L, 32L, 32L)[i]
      m <- matrix(as.double(seq_len(nr * 32L)) - i, nr)
      x <- adgeMatrix(m, mode = "exact")
      for (j in seq_len(reps[i])) y <- op(x)
      expect_identical(y, op(m))
      y[1L] <- -1000
      expect_identical(op(x), op(m))
      changed <- x
      changed@x[length(m)] <- m[length(m)] <- -2000
      expect_identical(op(changed), op(m))
      dimnames(m) <- list(paste0("r", seq_len(nr)), paste0("c", 1:32))
      changed@Dimnames <- dimnames(m)
      expect_identical(op(changed), op(m))
    }
  }
})

test_that("warm summaries recheck live device overrides, drivers and residency", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.test.force = NULL,
                            amatrix.uncalibrated_min_elements = 0))
  count <- new.env(parent = emptyenv())
  backend <- make_recording_backend(count, supported_ops = c("rowSums", "colSums"),
                                    precision_modes = "fast")
  backend$supports <- function(op, x, y = NULL) isTRUE(getOption("amatrix.test.force"))
  attr(backend$supports, "amatrix.dense_min_dim") <-
    list(override = quote(amatrix.test.force), rowSums = 32L, colSums = 32L)
  h <- matrix(c(1, 2, -3, 4, 5, 6), 2L)
  ops <- function(x) list(rowSums(x), colSums(x), rowMeans(x), colMeans(x))
  amatrix_with_test_backend({
    x <- adgeMatrix(h, precision = "fast", backend = "mlx")
    for (i in 1:40) result <- ops(x)
    expect_identical(result, ops(h))
    expect_null(count$rowSums)
    unrelated <- amatrix_bind_resident(adgeMatrix(h + 1, precision = "fast",
                                                 backend = "mlx"), "mlx")
    on.exit(amatrix_release_resident(unrelated), add = TRUE)
    for (i in 1:40) result <- ops(x)
    expect_identical(result, ops(h))
    expect_null(count$rowSums)
    withr::with_options(list(amatrix.test.force = TRUE), {
      expect_identical(ops(x), ops(h))
      expect_identical(count$rowSums, 2L)
      expect_identical(count$colSums, 2L)
    })
    expect_identical(ops(x), ops(h))
    other <- new.env(parent = emptyenv())
    replacement <- make_recording_backend(other, supported_ops = c("rowSums", "colSums"))
    amatrix_with_test_backend({
      expect_identical(ops(x), ops(h))
      expect_identical(other$rowSums, 2L)
      expect_identical(other$colSums, 2L)
    }, backend = replacement, name = "mlx")
    withr::with_options(list(amatrix.test.force = TRUE), {
      x <- amatrix_bind_resident(x, "mlx")
      on.exit(amatrix_release_resident(x), add = TRUE)
      expect_identical(ops(x), ops(h))
      expect_true(amatrix_residency_info(x)$live)
    })
  }, backend = backend, name = "mlx")
})

test_that("repeated summaries distinguish explicit, omitted and nonstandard na.rm", {
  m <- matrix(c(3, NA, NA, NA, 1, -5, 4, NA, 2), 3L)
  x <- adgeMatrix(m, mode = "exact")
  h <- amatrix_materialize_host(x)
  outcome <- function(expr) tryCatch(suppressWarnings(expr), error = function(e) "error")
  for (op in list(rowSums, colSums, rowMeans, colMeans)) {
    for (flag in c(TRUE, FALSE, TRUE)) {
      for (i in seq_len(40L)) answer <- op(x, na.rm = flag)
      expect_identical(answer, op(h, na.rm = flag))
      expect_identical(op(x, na.rm = !flag), op(h, na.rm = !flag))
      expect_identical(op(x), op(h))
    }
    counter <- new.env(parent = emptyenv())
    counter$calls <- 0L
    flag <- function() {
      counter$calls <- counter$calls + 1L
      TRUE
    }
    expect_identical(op(x, na.rm = flag()), op(h, TRUE))
    expect_identical(counter$calls, 1L)
    for (argument in list(NULL, NA, 1L, quote(flag()))) {
      expect_identical(outcome(op(x, argument)), outcome(op(h, argument)))
    }
    expect_identical(counter$calls, 1L)
  }
})

test_that("single cell margins follow the installed Matrix missing-value convention", {
  for (value in c(NA_real_, NaN, Inf, -Inf, -0.0, 3.5)) {
    x <- adgeMatrix(matrix(value, 1L), mode = "exact")
    h <- amatrix_materialize_host(x)
    for (f in list(rowSums, colSums, rowMeans, colMeans)) {
      expect_identical(f(x), f(h))
      expect_identical(f(x, TRUE), f(h, TRUE))
      for (i in 1:20) out <- f(x, TRUE)
      expect_identical(out, f(h, TRUE))
    }
  }
})

test_that("warm summaries keep means, integer, logical and repeated results separate", {
  skip_if(packageVersion("Matrix") < "1.6-5", "uses modern dense vector methods")
  for (n in c(128L, 512L, 4096L, 4097L)) {
    vals <- rep_len(c(1.25, 0, -1.25, 0.75), n)
    h <- new("dgeMatrix", Dim = c(n, 1L), x = vals)
    x <- adgeMatrix(h, mode = "exact")
    ops <- list(as.logical, as.integer, function(x) rep(x, 3L), function(x) rep(x, 2),
                function(x) rep(x, 1L), sum, prod, mean, function(x) mean(x, na.rm = TRUE))
    for (op in ops) {
      for (i in 1:24) y <- op(x)
      expect_identical(y, op(h))
      y[1L] <- NA
      expect_identical(op(x), op(h))
    }
    for (op in rev(ops)) expect_identical(op(x), op(h))
    x@x[c(1L, n)] <- h@x[c(1L, n)] <- c(NA_real_, NaN)
    for (op in ops) expect_identical(op(x), op(h))
    for (i in 1:24) y <- mean(x, na.rm = TRUE)
    expect_identical(y, mean(h, na.rm = TRUE))
    expect_identical(mean(x), mean(h))
    expect_identical(sum(x, na.rm = TRUE), sum(h, na.rm = TRUE))
    expect_identical(prod(x, na.rm = TRUE), prod(h, na.rm = TRUE))
  }
})

test_that("masked means preserve the order of cancellation and missing values", {
  for (n in c(127L, 128L, 4097L, 65536L, 65537L)) {
    for (pattern in list(c(2^54, 1, NA_real_, NaN, -2^54, 0.25),
                         c(1, Inf, NA_real_, -Inf), c(NA_real_, NaN))) {
      h <- new("dgeMatrix", Dim = c(n, 1L), x = rep_len(pattern, n))
      x <- adgeMatrix(h, mode = "exact")
      expect_identical(mean(x, na.rm = TRUE), mean(h, na.rm = TRUE))
    }
  }
})

test_that("out-of-range conversion still warns on every call after reuse", {
  skip_if(packageVersion("Matrix") < "1.6-5", "uses modern dense vector methods")
  h <- new("dgeMatrix", Dim = c(16L, 16L), x = rep(1, 256L))
  x <- adgeMatrix(h, mode = "exact")
  for (i in 1:24) as.integer(x)
  h@x[4L] <- x@x[4L] <- 2^31
  for (i in 1:24) {
    expect_warning(actual <- as.integer(x))
    expect_identical(actual, suppressWarnings(as.integer(h)))
  }
})

test_that("omission preserves row order across isolated and widespread non-finite data", {
  for (nr in c(1L, 4L, 16L, 32L, 128L)) {
    for (k in unique(pmin(nr, c(1L, nr %/% 8L + 1L, 8L, 9L, nr)))) {
      m <- matrix(rep_len(c(1e26, 1, -1e26, 3, -2, 4), nr * 19L), nr,
                  dimnames = list(rows = paste0("r", seq_len(nr)), cols = LETTERS[1:19]))
      ix <- seq_len(k)
      m[ix, 2] <- NA_real_
      m[nr, ] <- rep_len(c(1e26, 1, -1e26, 3, NA_real_, 2), ncol(m))
      if (k > 1L) m[1L, ] <- rep(c(NA_real_, NaN), length.out = ncol(m))
      if (k > 2L) m[2L, 3:4] <- c(Inf, -Inf)
      if (k > 3L) m[3L, 3] <- Inf
      x <- adgeMatrix(m, mode = "exact")
      h <- amatrix_materialize_host(x)
      for (op in list(rowSums, rowMeans)) expect_identical(op(x, TRUE), op(h, TRUE))
      answer <- with_amatrix(keep_classes = TRUE, code = {
        tr <- t(h)
        list(rowSums(h, TRUE), rowMeans(h, TRUE), colMeans(tr, TRUE))
      })
      expect_identical(answer, list(rowSums(h, TRUE), rowMeans(h, TRUE), colMeans(t(h), TRUE)))
    }
  }
})
