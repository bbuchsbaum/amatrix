# Compare public dispatch with the installed Matrix implementation. Shapes
# straddle BLAS vector promotions, sparse panel widths and bitset boundaries.
test_that("plain Matrix results keep storage, metadata and independent slots", {
  for (m in list(matrix(numeric(), 0L, 3L),
                 matrix(as.double(1:6), 3L,
                        dimnames = list(rows = letters[1:3], columns = c("a", "b"))),
                 matrix(c(NA, 2, 0, 5, 0, -1), 3L,
                        dimnames = list(letters[1:3], c("a", "b"))))) {
    d <- new("dgeMatrix", Dim = dim(m), Dimnames = if (is.null(dimnames(m)))
      list(NULL, NULL) else dimnames(m), x = as.double(m))
    for (original in list(d, methods::as(d, "CsparseMatrix"))) {
      x <- if (is(original, "dgCMatrix")) adgCMatrix(original, mode = "exact") else
        adgeMatrix(original, mode = "exact")
      host <- amatrix_materialize_host(x)
      expect_identical(host, original)
      out <- methods::as(x, class(original)[[1L]])
      expect_identical(.Call(am_cpu_materialize, .amatrix_state, x, TRUE), original)
      expect_identical(attr(out, "amatrix_metadata"), .amatrix_extract_metadata(x))
      attr(out, "amatrix_metadata") <- NULL
      expect_identical(out, original)
      expect_true(validObject(out))
      if (length(out@x)) {
        out@x[1L] <- -33
        host@x[1L] <- 22
        host@Dimnames[[1L]][1L] <- "changed"
        expect_identical(as.matrix(x), m)
        expect_identical(as.matrix(original), m)
        expect_identical(out@x[1L], -33)
      }
      x@factors <- list(retained = 3)
      expect_identical(amatrix_materialize_host(x)@factors, x@factors)
    }
  }
})

test_that("explicit Matrix coercion still validates malformed slots", {
  x <- adgeMatrix(matrix(as.double(1:6), 2L), mode = "exact")
  s <- adgCMatrix(matrix(as.double(1:6), 2L), mode = "exact")
  x@Dimnames <- list(NULL, "short")
  expect_error(methods::as(x, "dgeMatrix"))
  s@i[2L] <- 0L
  expect_error(methods::as(s, "dgCMatrix"))
})

test_that("dense and compressed products preserve labels, shape and storage", {
  set.seed(932L)
  input <- function(m, n, label) {
    x <- matrix(rnorm(m * n), m, n)
    x[abs(x) < 1.4] <- 0
    dimnames(x) <- list(paste0(label, seq_len(m))[seq_len(m)], NULL)
    x
  }
  host <- amatrix_materialize_host
  for (shape in list(c(0, 3, 4), c(2, 0, 3), c(3, 4, 0), c(1, 1, 1),
                     c(3, 2, 7), c(63, 7, 8), c(64, 9, 9), c(65, 5, 17),
                     c(257, 21, 33))) {
    a <- input(shape[1], shape[2], "a")
    b <- input(shape[2], shape[3], "b")
    for (left in list(adgeMatrix, adgCMatrix)) {
      x <- left(a, mode = "exact")
      for (right in list(adgeMatrix, adgCMatrix)) {
        y <- right(b, mode = "exact")
        z <- x %*% y
        ref <- host(x) %*% host(y)
        expect_true(validObject(z))
        expect_equal(as.matrix(z), as.matrix(ref), tolerance = 1e-10)
        expect_identical(is(z, "sparseMatrix"), is(ref, "sparseMatrix"))
      }
      for (f in list(crossprod, tcrossprod)) {
        z <- f(x)
        expect_true(validObject(z))
        # Older Matrix calls DSYRK with lda = 0 on a zero-row dgeMatrix.
        ref <- if (!nrow(x) && is(x, "adgeMatrix") && identical(f, crossprod)) {
          base::crossprod(a)
        } else as.matrix(f(host(x)))
        expect_equal(as.matrix(z), ref, tolerance = 1e-10)
      }
      for (f in list(rowSums, colSums, rowMeans, colMeans)) {
        expect_equal(f(x), f(host(x)), tolerance = 1e-10)
      }
    }
  }
})

test_that("native result identifiers keep the session prefix and full decimal counter", {
  state <- new.env(parent = emptyenv())
  state$session_id <- "session-17"
  # Literal digits: sprintf() on Windows arm64 rounds 2^53 - 1 up to 2^53.
  counters <- c(
    "1" = 0, "9" = 8, "10" = 9, "100" = 99, "1000000" = 999999,
    "2147483648" = 2^31 - 1, "9007199254740991" = 2^53 - 2
  )
  for (digits in names(counters)) {
    counter <- counters[[digits]]
    state$object_counter <- counter
    expect_identical(.Call(am_object_id, state), paste0("session-17:am:", digits))
    expect_identical(state$object_counter, counter + 1)
  }
  expect_error(.Call(am_object_id, state), "counter exhausted")
  state$object_counter <- 0L
  state$session_id <- strrep("s", 155L)
  expect_error(.Call(am_object_id, state), "session id")
  expect_identical(state$object_counter, 0L)
})

test_that("unread identifiers survive copies and serialization in any order", {
  state <- new.env(parent = emptyenv())
  state$session_id <- "old"
  state$object_counter <- 0
  ids <- lapply(1:8, function(i) .Call(am_object_id, state))
  expect_identical(state$object_counter, 8)
  state$session_id[1] <- "new"
  state$object_counter[1] <- 0
  expect_identical(.Call(am_object_id, state), "new:am:1")
  changed <- ids[[8]]
  changed[1] <- "local"
  expect_identical(changed, "local")
  for (v in 2:3) {
    restored <- unserialize(serialize(ids, NULL, version = v))
    expect_identical(rev(restored), as.list(paste0("old:am:", 8:1)))
  }
  expect_identical(vapply(ids, identity, ""), paste0("old:am:", 1:8))
  state$session_id <- strrep("s", 141L)
  expect_identical(.Call(am_object_id, state), paste0(state$session_id, ":am:2"))

  x <- adgeMatrix(matrix(1:4, 2L), mode = "exact")
  y <- x %*% x
  copy <- unserialize(serialize(y, NULL))
  expect_true(validObject(copy))
  expect_identical(y@object_id, copy@object_id)
  expect_identical(copy@finalizer_env$object_id, copy@object_id)
  expect_false(identical(y@object_id, x@object_id))
})

test_that("short double products retain names and the installed BLAS's exceptional values", {
  set.seed(23441)
  for (shape in list(c(4L, 1L, 8L), c(8L, 7L, 12L), c(12L, 9L, 4L),
                     c(16L, 16L, 16L), c(16L, 17L, 16L), c(5L, 8L, 7L))) {
    m <- shape[1L]
    k <- shape[2L]
    n <- shape[3L]
    x <- new("dgeMatrix", Dim = c(m, k), x = rnorm(m * k),
             Dimnames = list(paste0("r", seq_len(m)), NULL))
    y <- new("dgeMatrix", Dim = c(k, n), x = rnorm(k * n),
             Dimnames = list(NULL, paste0("c", seq_len(n))))
    check <- function(x, y) {
      ref <- x %*% y
      z <- adgeMatrix(x, mode = "exact") %*% adgeMatrix(y, mode = "exact")
      expect_identical(z@Dimnames, ref@Dimnames)
      expect_true(validObject(z))
      # Whether NA or NaN survives a sum is up to the BLAS in use.
      expect_identical(is.nan(z@x), is.nan(linked_blas_product(x, y)@x))
      expect_identical(is.na(z@x), is.na(ref@x))
      expect_equal(z@x, ref@x, tolerance = 1e-10)
      out <- with_amatrix(keep_classes = TRUE, code = x %*% y)
      expect_identical(class(out), class(ref))
      expect_equal(out, ref, tolerance = 1e-10)
    }
    check(x, y)
    x@x[1:4] <- c(NA_real_, NaN, Inf, -Inf)
    y@x[1L + (0:2) * k] <- c(0, 1, -2)
    check(x, y)
    x@x[1:4] <- .Machine$double.xmax
    check(x, y)
  }
})

test_that("column totals keep left-to-right cancellation through odd rows and tails", {
  for (m in c(4L, 5L, 33L)) {
    a <- matrix(rep_len(c(1e16, 1, -1e16, 2, -5), m * 35L), m,
                dimnames = list(NULL, paste0("x", 1:35)))
    x <- adgeMatrix(a, mode = "exact")
    sums <- a[1L, ]
    for (i in 2:m) sums <- sums + a[i, ]
    expect_identical(colSums(x), sums)
    expect_identical(colMeans(x), sums / m)
  }
})

test_that("narrow dense products preserve full dot products and output orientation", {
  # Exercise the same portable BLAS calls on hosts without Accelerate.
  state <- .amatrix_state
  old <- state$accelerate_narrow
  on.exit(state$accelerate_narrow <- old, add = TRUE)
  state$accelerate_narrow <- TRUE
  set.seed(20194L)
  m <- 1031L
  k <- 1037L
  a <- matrix(rnorm(m * k), m, dimnames = list(paste0("r", seq_len(m)), NULL))
  b <- matrix(rnorm(k * 9L), k, dimnames = list(NULL, letters[1:9]))
  x <- adgeMatrix(a, mode = "exact")
  for (width in c(1L, 2L, 7L, 8L, 9L)) {
    rhs <- b[, seq_len(width), drop = FALSE]
    y <- adgeMatrix(rhs, mode = "exact")
    z <- .Call(am_cpu_product, state, x, y, 0L)
    expect_true(validObject(z))
    expect_equal(as.matrix(z), a %*% rhs, tolerance = 1e-10)
  }
  rhs <- b[, 1:3]
  expect_equal(as.matrix(tcrossprod(x, adgeMatrix(t(rhs), mode = "exact"))),
               a %*% rhs, tolerance = 1e-10)
  expect_equal(as.matrix(crossprod(adgeMatrix(t(a), mode = "exact"),
                                   adgeMatrix(rhs, mode = "exact"))),
               a %*% rhs, tolerance = 1e-10)

  a[c(1L, 128L, 129L, m), k] <- c(NA_real_, NaN, Inf, -Inf)
  expect_equal(as.matrix(adgeMatrix(a, mode = "exact") %*% adgeMatrix(rhs, mode = "exact")),
               as.matrix(Matrix::Matrix(a, sparse = FALSE) %*% Matrix::Matrix(rhs, sparse = FALSE)),
               tolerance = 1e-10)
})

test_that("compressed input validation checks full columns and empty intervals", {
  s <- Matrix::sparseMatrix(i = c(1:65, 66L), j = c(rep(2L, 65), 4L),
                            x = as.double(1:66), dims = c(66L, 5L))
  expect_identical(amatrix_materialize_host(adgCMatrix(s, mode = "exact")), s)
  for (k in c(1L, 2L, 4L, 8L, 16L, 32L, 33L, 64L, 65L, 66L)) {
    for (v in c(-1L, NA_integer_, 66L, if (k > 1L && k < 66L) s@i[k - 1L])) {
      invalid <- s
      invalid@i[k] <- v
      expect_error(adgCMatrix(invalid, mode = "exact"))
    }
  }
  for (v in c(-1L, 67L, NA_integer_)) {
    invalid <- s
    invalid@p[3L] <- v
    expect_error(adgCMatrix(invalid, mode = "exact"))
  }
})

test_that("checked CSC adoption rejects every disordered pair, including tails", {
  widths <- c(0:6, 8:10, 23:26, 47:50, 71:74, 0L)
  p <- c(0L, cumsum(widths))
  i <- sequence(widths) - 1L
  adopt <- function(rows) {
    .Call(am_adopt_checked, .amatrix_state, rep(1, length(i)),
          c(74L, length(widths)), list(NULL, NULL), list(), rows, p,
          "cpu", "cpu", "strict", "")
  }
  expect_identical(adopt(i)@i, i)
  # Repeating a row changes a single adjacent comparison in this column.
  nonfirst <- which(sequence(widths) > 1L)
  accepted <- vapply(nonfirst, function(k) {
    bad <- i
    bad[k] <- bad[k-1L]
    !is.null(adopt(bad))
  }, logical(1))
  expect_identical(nonfirst[accepted], integer())
})

test_that("sparse cancellation preserves explicit zeros and canonical CSC slots", {
  a <- sparseMatrix(i = c(1, 2, 1, 3), j = c(1, 1, 2, 2), x = c(2, 0, -2, 1))
  b <- sparseMatrix(i = c(1, 2, 1), j = c(1, 1, 2), x = c(1, 1, 0))
  x <- adgCMatrix(a, mode = "exact")
  y <- adgCMatrix(b, mode = "exact")
  z <- x %*% y
  expected <- a %*% b
  expect_identical(z@p, expected@p)
  expect_identical(z@i, expected@i)
  expect_equal(z@x, expected@x)
  expect_true(validObject(z))
  scaled <- x * 0
  expect_identical(scaled@p, x@p)
  expect_identical(scaled@i, x@i)
  scaled@x[1L] <- 99
  expect_equal(x@x, a@x)
  expect_equal(rowSums(x, sparseResult = TRUE), rowSums(a, sparseResult = TRUE))
})

test_that("summary and scalar operations keep missing-value and recycling rules", {
  x <- matrix(c(NA_real_, NaN, 1, 2, Inf, -Inf, 0, 4), 4, 2,
              dimnames = list(letters[1:4], LETTERS[1:2]))
  for (make in list(adgeMatrix, adgCMatrix)) {
    a <- make(x, mode = "exact")
    h <- amatrix_materialize_host(a)
    for (fun in list(rowSums, colSums, rowMeans, colMeans)) {
      # An omitted na.rm takes the one-argument native entry, including
      # the fallback for non-finite values.
      expect_identical(fun(a), fun(h))
      for (remove in c(FALSE, TRUE)) {
        z <- fun(a, na.rm = remove)
        ref <- fun(h, na.rm = remove)
        expect_equal(z, ref)
        expect_identical(is.nan(z), is.nan(ref))
      }
    }
    for (f in list(function(m) 2 * m, function(m) m / 2, function(m) m * Inf,
                   function(m) 3 - m, function(m) m + 1:4)) {
      expect_equal(as.matrix(f(a)), as.matrix(f(h)))
    }
  }
})

test_that("results own distinct identities and never borrow input factors", {
  a <- adgeMatrix(matrix(1:12, 3L), mode = "exact")
  a@factors <- list(test = diag(1))
  attr(a, "user_attribute") <- "private"
  results <- list(a * 2, 2 / a, a + a, a - a, a %*% rep(1, 4),
                  crossprod(a), tcrossprod(a), a[, c(2L, 2L, 1L)])
  ids <- vapply(c(list(a), results), function(z) z@object_id, character(1))
  expect_false(anyDuplicated(ids) > 0L)
  for (z in results) {
    expect_true(validObject(z))
    expect_identical(z@factors, list())
    expect_null(attr(z, "user_attribute"))
    expect_identical(z@finalizer_env$object_id, z@object_id)
    expect_false(identical(z@finalizer_env, a@finalizer_env))
    expect_identical(z@precision, "strict")
  }
  expect_equal(as.matrix(results[[8L]]), as.matrix(a)[, c(2, 2, 1)])
  expect_equal(a[, 3L], as.matrix(a)[, 3L])
  expect_equal(as.matrix(a[, integer()]), as.matrix(a)[, integer()])
})

test_that("only the matrix owning a cached weighted QR is retained for cleanup", {
  key <- local({
    x <- adgeMatrix(cbind(1, 1:6), mode = "exact") * 2
    expect_null(x@finalizer_env$cleanup_token)
    y <- matrix(c(1, 1, 3, 4, 6, 9), ncol = 1)
    fit <- am_wls_fit(x, y, 1:6, method = "qr", cache = TRUE)
    expect_identical(x@finalizer_env$cleanup_token, .amatrix_cleanup_token)
    gc()
    expect_false(is.null(.amatrix_cache_get(fit$cache_key)))
    fit$cache_key
  })
  gc()
  gc()
  expect_null(.amatrix_cache_get(key))
})

test_that("wrapping host storage preserves validation, metadata and copy safety", {
  s <- sparseMatrix(i = c(1, 3, 2), j = c(1, 1, 3), x = c(1, 2, 3))
  for (bad in list(c(2L, 0L, 1L), c(0L, 0L, 1L), c(0L, 3L, 1L),
                   c(0L, NA_integer_, 1L))) {
    tmp <- s
    tmp@i <- bad
    expect_error(adgCMatrix(tmp, mode = "exact"), "dgCMatrix")
  }
  for (bad in list(c(1L, 2L, 2L, 3L), c(0L, 2L, 1L, 3L),
                   c(0L, 2L, 2L, 4L), c(0L, 2L, 2L))) {
    tmp <- s
    tmp@p <- bad
    expect_error(adgCMatrix(tmp, mode = "exact"), "dgCMatrix")
  }
  h <- new("dgeMatrix", x = as.double(1:9), Dim = c(3L, 3L))
  for (m in list(h, s)) {
    make <- if (is(m, "dgCMatrix")) adgCMatrix else adgeMatrix
    expect_error(make(m, precision = "unknown"))
    expect_error(make(m, policy = "unknown"))
    expect_error(make(m, preferred_backend = NA_character_))
    a <- make(m, mode = "exact")
    b <- make(m, mode = "exact")
    expect_true(validObject(a))
    expect_false(identical(a@object_id, b@object_id))
    expect_false(identical(a@finalizer_env, b@finalizer_env))
    a@x[1] <- 99
    expect_identical(m@x, b@x)
    expect_equal(b@x[1], 1)
    m@Dimnames <- list(rows = letters[1:3], cols = LETTERS[1:3])
    m@factors <- list(example = diag(3L))
    named <- make(m)
    expect_true(validObject(named))
    expect_identical(named@Dimnames, m@Dimnames)
    expect_identical(named@factors, m@factors)
  }
  expect_identical(new_adgeMatrix(h, src_id = "origin")@src_id, "origin")
})

test_that("sparse vector blocks handle complete runs, tails, and cancellation", {
  for (m in c(8L, 9L, 15L, 16L, 17L)) {
    a <- sparseMatrix(i = rep(seq_len(m), 4L), j = rep(c(1L, 2L, 4L, 6L), each = m),
                      x = rep(c(2^53, 1, -(2^53), 3), each = m), dims = c(m, 6L))
    s <- adgCMatrix(a, mode = "exact")
    v <- rep(1, 6)
    expect_identical((s %*% v)@x, (a %*% v)@x)
    for (k in seq_len(m)) {
      bad <- s
      bad@i[m + k] <- if (k %% 2L) NA_integer_ else m
      expect_null(.Call(am_cpu_product, .amatrix_state, bad, v, 0L))
    }
    a@x[c(1L, 8L, m + 1L, 2L * m)] <- c(NA, NaN, -Inf, Inf)
    expect_equal((adgCMatrix(a, mode = "exact") %*% v)@x, (a %*% v)@x)
  }
})

test_that("sparse vector products check every offset and row before use", {
  a <- sparseMatrix(i = c(1:7, 1:5, 1, 3, 6), j = rep(c(1, 3, 5), c(7, 5, 3)),
                    x = seq_len(15) + 0, dims = c(7L, 6L),
                    dimnames = list(letters[1:7], NULL))
  s <- adgCMatrix(a, mode = "exact")
  v <- c(1.1, 2, -2.2, 0, 0.9, 0)
  for (rhs in list(v, adgeMatrix(matrix(v), mode = "exact"))) {
    direct <- function(x) .Call(am_cpu_product, .amatrix_state, x, rhs, 0L)
    got <- direct(s)
    expect_true(validObject(got))
    expect_equal(as.matrix(got), as.matrix(a %*% v), tolerance = 1e-10)
    for (k in seq_along(s@i)) {
      invalid <- s
      invalid@i[k] <- if (k %% 2L) NA_integer_ else 7L
      expect_null(direct(invalid))
    }
    for (value in c(NA_integer_, -1L, 6L, 16L)) {
      invalid <- s
      invalid@p[3L] <- value
      expect_null(direct(invalid))
    }
  }
  expect_equal(as.matrix(s %*% replace(v, 3, NA_real_)),
               as.matrix(a %*% replace(v, 3, NA_real_)))
})

test_that("default multiplication passes evaluated operands once to the live planner", {
  h <- matrix(c(1, 2, 3, -4, 5, 6), 2L, dimnames = list(c("p", "q"), NULL))
  b <- matrix(c(1, 3, 7, 0, 0, 1), 3L, dimnames = list(NULL, c("u", "v")))
  x <- adgeMatrix(h, mode = "exact")
  y <- adgeMatrix(b, mode = "exact")
  expect_identical(as.matrix(x %*% y), h %*% b)

  state <- .amatrix_state
  fallback <- state$matmul_fallback
  on.exit(state$matmul_fallback <- fallback, add = TRUE)
  state$matmul_fallback <- function(x, y) list(x, y)
  reads <- integer(2L)
  # Language objects are data here. Evaluating one of them during
  # fallback would look it up in an unrelated environment.
  lhs <- quote(stop("evaluated left operand"))
  rhs <- quote(unknown_variable)
  out <- am_matmul({ reads[1L] <- reads[1L] + 1L; lhs },
                   { reads[2L] <- reads[2L] + 1L; rhs })
  expect_identical(out, list(lhs, rhs))
  expect_identical(reads, c(1L, 1L))
  state$matmul_fallback <- fallback
  expect_error(x %*% x)
  expect_identical(as.matrix(am_matmul(unserialize(serialize(x, NULL)), y)), h %*% b)
})
