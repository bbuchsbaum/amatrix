test_that("ordinary Matrix intermediates keep classes, labels and stored triangles", {
  check <- function(x, y) {
    list(x %*% t(y), crossprod(x), tcrossprod(x), crossprod(x, y), tcrossprod(x, y),
         x %*% rep(1, ncol(x)), x + x, 2 * x, x[, 1:2, drop = FALSE],
         rowSums(x), colSums(x, na.rm = TRUE), rowMeans(x), colMeans(x, na.rm = TRUE),
         as.matrix(x))
  }
  accelerated <- with_amatrix(policy = "cpu", keep_classes = TRUE, code = {
    local_check <- check
    environment(local_check) <- environment()
    local_check
  })
  for (nr in c(3L, 97L)) {
    nc <- if (nr == 3L) 5L else 101L
    data <- rep(c(1, 0, 2, 0, -1), length.out = nr * nc)
    dn <- list(rows = paste0("r", seq_len(nr)), cols = paste0("c", seq_len(nc)))
    a <- new("dgeMatrix", x = data, Dim = c(nr, nc), Dimnames = dn)
    b <- as(a, "CsparseMatrix")
    for (x in list(a, b)) for (y in list(a, b)) {
      ref <- check(x, y)
      obs <- accelerated(x, y)
      for (i in seq_along(ref)) {
        expect_identical(class(obs[[i]]), class(ref[[i]]))
        expect_identical(dimnames(obs[[i]]), dimnames(ref[[i]]))
        if (isS4(obs[[i]])) {
          expect_true(validObject(obs[[i]]))
          expect_identical(obs[[i]]@x, ref[[i]]@x)
        }
        if (is(ref[[i]], "CsparseMatrix")) {
          expect_identical(obs[[i]]@i, ref[[i]]@i)
          expect_identical(obs[[i]]@p, ref[[i]]@p)
        }
        expect_equal(obs[[i]], ref[[i]])
      }
    }
  }
})

test_that("class-preserving operators keep the caller and specialized helpers intact", {
  a <- new("dgeMatrix", x = c(1, 0, 3, 0, 5, 6), Dim = c(3L, 2L))
  s <- as(a, "CsparseMatrix")
  d <- Matrix::Diagonal(3L)
  original <- a
  before <- search()
  ans <- with_amatrix(keep_classes = TRUE, code = {
    copy <- Matrix(matrix(c(1, 2, 3, 4), 2), sparse = FALSE)
    g <- crossprod(a)
    w <- tcrossprod(s)
    a <- a * 3
    list(copy, g, w, solve(g), w + d, s[, 1L], rowSums(s, sparseResult = TRUE),
         a[, 1:2], a[, 1L], a[1:3], +a, -a, dim(a), qr.R(qr(a)), g %*% t(a))
  })
  expect_identical(a, original)
  expect_identical(search(), before)
  expect_identical(class(ans[[1L]]), class(Matrix::Matrix(matrix(c(1, 2, 3, 4), 2), sparse = FALSE)))
  g <- crossprod(a)
  w <- tcrossprod(s)
  scaled <- 3 * a
  expected <- list(g, w, solve(g), w + d, s[, 1L], rowSums(s, sparseResult = TRUE),
                   scaled[, 1:2], scaled[, 1L], scaled[1:3], +scaled, -scaled, dim(scaled),
                   qr.R(qr(scaled)), g %*% t(scaled))
  expect_equal(ans[-1L], expected)
  expect_identical(lapply(ans[-1L], class), lapply(expected, class))
  local({
    `%*%` <- function(x, y) "local product"
    rowSums <- function(x) "local total"
    `[` <- function(x, ...) "local subset"
    expect_identical(with_amatrix(keep_classes = TRUE, code = {
      c(a %*% a, rowSums(a), a[, 1L])
    }), c("local product", "local total", "local subset"))
  })
  expect_error(with_amatrix(keep_classes = TRUE, wrap = TRUE, code = 1L), "keep_classes")
  expect_error(with_amatrix(keep_classes = NA, code = 1L), "keep_classes")
})

test_that("ordinary Matrix operators recheck live device overrides and release temporary keys", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.test.force = NULL,
                            amatrix.uncalibrated_min_elements = 0))
  count <- new.env(parent = emptyenv())
  ops <- c("matmul", "crossprod", "tcrossprod", "ewise", "rowSums", "colSums")
  backend <- make_recording_backend(count, supported_ops = ops, precision_modes = "fast")
  backend$supports <- function(op, x, y = NULL) {
    count$probed <- TRUE
    isTRUE(getOption("amatrix.test.force"))
  }
  attr(backend$supports, "amatrix.dense_min_dim") <-
    list(override = quote(amatrix.test.force), matmul = 8L, crossprod = 8L, tcrossprod = 8L,
         ewise = 8L, rowSums = 8L, colSums = 8L)
  x <- new("dgeMatrix", x = c(1, 2, -1, 3), Dim = c(2L, 2L))
  y <- t(x)
  amatrix_with_test_backend({
    run <- with_amatrix(policy = "auto", precision = "fast", keep_classes = TRUE, code = {
      function() list(x %*% y, crossprod(x), tcrossprod(y), rowSums(y), colMeans(x), x + y)
    })
    ref <- list(x %*% y, crossprod(x), tcrossprod(y), rowSums(y), colMeans(x), x + y)
    expect_equal(run(), ref)
    expect_null(count$probed)
    for (defer in c(FALSE, TRUE)) {
      got <- withr::with_options(list(amatrix.test.force = TRUE, amatrix.defer_host = defer), run())
      expect_equal(got, ref)
      expect_identical(lapply(got, class), lapply(ref, class))
      expect_identical(got[[2L]]@x, ref[[2L]]@x)
      expect_identical(unserialize(serialize(got, NULL)), got)
      expect_false(any(vapply(as.list(amatrix:::.amatrix_state$residency), function(entry) {
        identical(entry$backend, "mlx") && backend$resident_has(entry$resident_key)
      }, logical(1))))
    }
    expect_identical(count$matmul_resident, 2L)
    expect_identical(count$crossprod_resident, 2L)
    expect_identical(count$tcrossprod_resident, 2L)
    expect_identical(count$rowSums, 2L)
    expect_identical(count$colSums, 2L)
    expect_identical(count$ewise, 2L)
    expect_equal(run(), ref)
    expect_identical(count$matmul_resident, 2L)
  }, backend = backend, name = "mlx")
})

test_that("strict scope reuse does not pin a fast device or mask the caller", {
  withr::local_options(list(amatrix.optional_backends = FALSE))
  device <- function(precision, policy = "auto") {
    with_amatrix(policy = policy, precision = precision,
                 code = .amatrix_matrix_bindings()$preferred)
  }
  enabled <- TRUE
  backend <- amatrix_test_backend(precision_modes = "fast")
  backend$available <- function() enabled
  amatrix_with_test_backend({
    expect_identical(device("strict"), "cpu")
    expect_identical(device("fast"), "mlx")
    expect_identical(device("strict", "cpu"), "cpu")
    expect_identical(device("strict", "mlx"), "mlx")
    enabled <- FALSE
    expect_false(identical(device("fast"), "mlx"))
    expect_identical(device("strict"), "cpu")
    enabled <- TRUE
    expect_identical(device("fast"), "mlx")
    x <- methods::new("dgeMatrix", Dim = c(1L, 1L), x = 1)
    ordinary <- function() with_amatrix(keep_classes = TRUE, precision = "strict",
                                         code = x %*% x)
    expect_identical(ordinary(), x %*% x)
    `%*%` <- function(x, y) "masked"
    expect_identical(ordinary(), "masked")
  }, backend = backend, name = "mlx")
})
