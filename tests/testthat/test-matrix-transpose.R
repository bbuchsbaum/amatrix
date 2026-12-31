test_that("ordinary transposes preserve the Matrix class, labels and cache rules", {
  tx <- with_amatrix(policy = "cpu", keep_classes = TRUE, code = function(x) t(x))
  for (nr in c(0L, 1L, 15L, 16L, 17L, 513L)) {
    nc <- if (nr == 513L) 517L else 16L
    x <- new("dgeMatrix", Dim = c(nr, nc), x = as.double(seq_len(nr * nc)),
             Dimnames = list(rows = if (nr) as.character(seq_len(nr)), cols = NULL))
    x@factors <- list(ignored = 1L)
    ref <- Matrix::t(x)
    y <- tx(x)
    expect_true(validObject(y))
    expect_identical(class(y), class(ref))
    expect_identical(y@Dimnames, ref@Dimnames)
    expect_identical(y@factors, ref@factors)
    expect_identical(tx(y), Matrix::t(ref))
    expect_identical(as.matrix(y), as.matrix(ref))
    expect_identical(y@x, ref@x)
  }
  s <- as(x, "CsparseMatrix")
  expect_identical(tx(s), Matrix::t(s))
  expect_identical(tx(Matrix::Diagonal(7L)), Matrix::t(Matrix::Diagonal(7L)))
  t <- function(x) "local transpose"
  expect_identical(with_amatrix(keep_classes = TRUE, code = t(x)), "local transpose")
})

test_that("products use the logical shape on either side of an unread transpose", {
  set.seed(4286)
  make <- function(n, p) new("dgeMatrix", Dim = c(n, p), x = rnorm(n * p),
                             Dimnames = list(rows = as.character(seq_len(n)),
                                             cols = as.character(seq_len(p))))
  a <- make(17L, 37L)
  b <- make(17L, 24L)
  c <- make(24L, 37L)
  v <- rnorm(17L)
  calc <- function(a, b, c, v) {
    y <- t(a)
    d <- Matrix::t(b)
    ans <- list(y %*% b, a %*% t(c), y %*% t(d), t(b) %*% t(y), y %*% v,
                crossprod(y), tcrossprod(y), crossprod(y, t(c)), tcrossprod(y, t(b)))
    list(ans, y)
  }
  target <- calc(a, b, c, v)
  fast <- with_amatrix(policy = "cpu", keep_classes = TRUE, code = {
    f <- calc
    environment(f) <- environment()
    f(a, b, c, v)
  })
  back <- .Call(am_matrix_transpose, .amatrix_state, fast[[2L]], TRUE)
  expect_identical(back, a)
  for (i in seq_along(target[[1L]])) {
    ref <- target[[1L]][[i]]
    got <- fast[[1L]][[i]]
    expect_identical(class(got), class(ref))
    expect_identical(dimnames(got), dimnames(ref))
    expect_equal(got, ref, tolerance = 1e-10)
  }
})

test_that("transpose storage survives copies, writes, serialization and shape changes", {
  tx <- with_amatrix(keep_classes = TRUE, code = function(x) t(x))
  m <- new("dgeMatrix", Dim = c(30L, 40L), x = as.double(seq_len(1200L)))
  ref <- Matrix::t(m)
  y <- tx(m)
  m@x[2] <- -10
  expect_identical(y@x[1:5], ref@x[1:5])
  expect_identical(tx(y), Matrix::t(ref))
  z <- y
  z@x[41L] <- 99
  expect_identical(tx(z)@x[2L], 99)
  expect_identical(m@x[2L], -10)
  expect_identical(y, ref)
  expect_identical(unserialize(serialize(tx(m), NULL)), Matrix::t(m))
  z <- tx(m)
  z@Dim <- c(20L, 60L)
  ref <- Matrix::t(m)
  ref@Dim <- z@Dim
  expect_null(.Call(am_matrix_transpose, .amatrix_state, z, TRUE))
  expect_identical(tx(z), Matrix::t(ref))
  expect_equal(with_amatrix(keep_classes = TRUE, code = crossprod(z)), crossprod(ref))
})

test_that("a full transpose read keeps its storage until the last alias is gone", {
  withr::local_options(list(amatrix.cpu_workspace_mb = 4))
  gc()
  amatrix_gc()
  on.exit(amatrix_gc(), add = TRUE)
  read <- with_amatrix(keep_classes = TRUE, code = function(x) t(x))
  x <- new("dgeMatrix", Dim = c(128L, 127L), x = as.double(seq_len(128L * 127L)))
  y <- read(x)
  expected <- Matrix::t(x)
  expect_true(.Call(am_force_host, y@x))
  data <- y@x
  rm(y)
  gc()
  expect_identical(amatrix_memory_stats()$cpu_workspace$buffers, 0L)
  x@x[1L] <- -12
  z <- read(x)
  expect_true(.Call(am_force_host, z@x))
  expect_identical(data, expected@x)
  expect_identical(unserialize(serialize(z, NULL)), Matrix::t(x))
  rm(data)
  gc()
  before <- amatrix_memory_stats()$cpu_workspace$reuses
  x@x[1L] <- -17
  a <- read(x)
  expect_true(.Call(am_force_host, a@x))
  expect_gt(amatrix_memory_stats()$cpu_workspace$reuses, before)
  expect_identical(z@x[1L], -12)
  expect_identical(a, Matrix::t(x))
})

test_that("reductions on an unread transpose keep the logical labels", {
  x <- new("dgeMatrix", Dim = c(16L, 29L), x = as.double(seq_len(16L * 29L)),
           Dimnames = list(letters[1:16], paste0("c", seq_len(29L))))
  x@x[c(2L, 7L, 31L)] <- c(NA_real_, NaN, 0)
  x@x[seq.int(1L, length(x@x), by = 16L)] <- NA_real_
  result <- with_amatrix(keep_classes = TRUE, code = {
    y <- t(x)
    list(y, rowSums(y, na.rm = TRUE), colSums(y, na.rm = TRUE),
         rowMeans(y, na.rm = TRUE), colMeans(y, na.rm = TRUE))
  })
  expect_identical(.Call(am_matrix_transpose, .amatrix_state, result[[1L]], TRUE), x)
  y <- Matrix::t(x)
  expected <- list(rowSums(y, na.rm = TRUE), colSums(y, na.rm = TRUE),
                   rowMeans(y, na.rm = TRUE), colMeans(y, na.rm = TRUE))
  expect_identical(result[-1L], expected)
})

test_that("an unread transpose in a sparse slot follows the sparse storage order", {
  a <- new("dgeMatrix", Dim = c(17L, 31L), x = as.double(seq_len(17L * 31L)))
  ref <- as(Matrix::t(a), "CsparseMatrix")
  s <- ref
  s@x <- with_amatrix(keep_classes = TRUE, code = t(a))@x
  expect_identical(with_amatrix(keep_classes = TRUE, code = rowSums(s)), rowSums(ref))
  s@x <- with_amatrix(keep_classes = TRUE, code = t(a))@x
  expect_identical(with_amatrix(keep_classes = TRUE, code = colMeans(s)), colMeans(ref))
})

test_that("wrapped t() has an independent identity without changing policy", {
  x <- adgeMatrix(matrix(1:6, 2L, dimnames = list(r = letters[1:2], c = letters[3:5])),
                  mode = "exact")
  y <- t(x)
  expect_true(validObject(y))
  expect_identical(y@Dimnames, rev(x@Dimnames))
  expect_identical(y@src_id, x@object_id)
  expect_false(identical(y@object_id, x@object_id))
  expect_identical(y@finalizer_env$object_id, y@object_id)
  expect_identical(y@policy, x@policy)
  expect_identical(y@precision, x@precision)
  expect_identical(t(y), x)
  expect_equal(as.matrix(y), t(as.matrix(x)))
})

test_that("striped transpose reads preserve values at a worker split", {
  tx <- with_amatrix(policy = "cpu", keep_classes = TRUE, code = function(x) t(x))
  for (nr in c(127L, 509L, 512L)) {
    nc <- nr - 1L
    x <- new("dgeMatrix", Dim = c(nr, nc),
             x = rep_len(c(-0, 1, 2, Inf, NA_real_, 4, NaN, -Inf, 9), nr * nc))
    ref <- Matrix::t(x)
    for (cap in c(1L, 2L, 4L)) {
      withr::with_options(list(amatrix.cpu_threads = cap), {
        result <- tx(x)
        .Call(am_force_host, result@x)
        expect_identical(result@x, ref@x)
      })
    }
  }
})
