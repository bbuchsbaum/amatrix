# Mote bd-01MB21W9RDFMW6GZHS5MES6WTN. No RNG. Dense and CSC 2 x 2, strict CPU.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. After warmup the retained
# scope still produced qr and sparseQR after new S4 methods took precedence.
test_that("a class-preserving function observes replacement factor methods", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  seen <- callr::r(function(lib) {
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    h <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 1, 1, 2))
    inputs <- list(h, as(h, "CsparseMatrix"))
    run <- with_amatrix(keep_classes = TRUE, code = function(x) {
      list(qr(x), lu(x), chol(x))
    })
    for (x in inputs) invisible(run(x))
    # Install the overrides only in this disposable process.
    for (x in inputs) {
      cls <- class(x)[1L]
      setMethod("qr", cls, function(x, ...) 101L, where = globalenv())
      setMethod("lu", cls, function(x, ...) 102L, where = globalenv())
      setMethod("chol", cls, function(x, ...) 103L, where = globalenv())
    }
    vapply(inputs, function(x) {
      ref <- list(Matrix::qr(x), Matrix::lu(x), Matrix::chol(x))
      stopifnot(identical(ref, list(101L, 102L, 103L)))
      identical(run(x), ref)
    }, logical(1L))
  }, args = list(dirname(pkg)))
  expect_identical(seen, c(TRUE, TRUE))
})

test_that("default dense QR respects S3 methods in the caller and in the registry", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  seen <- callr::r(function(lib) {
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    h <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 1, 1, 2))
    run <- with_amatrix(keep_classes = TRUE, code = function(x) qr(x))
    invisible(run(h))
    local_method <- local({
      qr.dgeMatrix <- function(x, ...) 101L
      f <- with_amatrix(keep_classes = TRUE, code = function(x) {
        count <- 0L
        next_x <- function() {
          count <<- count + 1L
          x
        }
        list(qr(x), qr(next_x(), unused = stop("forced")), count)
      })
      stopifnot(identical(Matrix::qr(h), 101L))
      identical(f(h), list(101L, 101L, 1L))
    })
    registerS3method("qr", "default", function(x, ...) 103L, envir = asNamespace("base"))
    stopifnot(identical(Matrix::qr(h), 103L))
    replacement <- identical(run(h), Matrix::qr(h))
    registerS3method("qr", "dgeMatrix", function(x, ...) 102L, envir = asNamespace("base"))
    stopifnot(identical(Matrix::qr(h), 102L))
    c(local_method, replacement, identical(run(h), Matrix::qr(h)))
  }, args = list(dirname(pkg)))
  expect_identical(seen, c(TRUE, TRUE, TRUE))
})

test_that("scoped qr honors S3 methods on every superclass of dgeMatrix", {
  # Fails on a Matrix version with a superclass missing from qr_class_names
  # in src/cpu_fast.c.
  D <- Matrix::Matrix(matrix(c(4, 1, 2, 1, 5, 3, 2, 3, 6.5), 3), sparse = FALSE)
  D <- as(as(D, "generalMatrix"), "unpackedMatrix")
  classes <- setdiff(methods::extends("dgeMatrix"), "ANY")
  for (cls in classes) {
    frame <- new.env(parent = environment())
    frame$D <- D
    assign(paste0("qr.", cls), function(x, ...) "user", envir = frame)
    expect_identical(
      eval(quote(with_amatrix(keep_classes = TRUE, code = qr(D))), frame), "user", info = cls
    )
  }
  expect_s3_class(with_amatrix(keep_classes = TRUE, code = qr(D)), "qr")
})
