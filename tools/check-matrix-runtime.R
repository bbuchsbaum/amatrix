#!/usr/bin/env Rscript
# Run in a new R process. Load Matrix from a different library without
# reinstalling amatrix. The default checks the copy bundled with R.
args <- commandArgs(trailingOnly = TRUE)
lib <- if (length(args)) args[[1L]] else dirname(find.package("amatrix"))
other <- if (length(args) > 1L) args[[2L]] else .Library
if (!length(args) && !file.exists(file.path(other, "Matrix", "DESCRIPTION"))) {
  message("This R installation has no bundled Matrix")
  quit(status = 0L)
}
options(warn = 2, amatrix.optional_backends = FALSE)
matrix_ns <- loadNamespace("Matrix", lib.loc = other)
x <- Matrix::Matrix(matrix(1:6 + 0, 2L), sparse = FALSE)
s <- Matrix::sparseMatrix(i = 1:2, j = 1:2, x = c(2, 3))
probe <- function() {
  list(Matrix::colSums(x), Matrix::rowMeans(x), Matrix::colSums(s),
       as.matrix(Matrix::crossprod(x)), as.matrix(s %*% x))
}
expected <- probe()
ext <- loadNamespace("amatrix", lib.loc = lib)
stopifnot(identical(probe(), expected))
# The class graph is also cached at install time. A stale indirect
# superclass can break validObject even when every generic still works.
check_wrappers <- function() {
  incomplete <- matrix(c(NA, NaN, NA, 3), 2L)
  for (wrap in list(ext$adgeMatrix, ext$adgCMatrix)) {
    z <- wrap(incomplete, mode = "exact")
    host <- ext$amatrix_materialize_host(z)
    stopifnot(identical(Matrix::rowMeans(z, na.rm = TRUE), Matrix::rowMeans(host, na.rm = TRUE)),
              identical(Matrix::colMeans(z, na.rm = TRUE), Matrix::colMeans(host, na.rm = TRUE)))
  }
  m <- matrix(c(2, 0, 1, 0, 0, 3), 3)
  objects <- list(dgeMatrix = ext$adgeMatrix(m, mode = "exact"),
                  dgCMatrix = ext$adgCMatrix(m, mode = "exact"),
                  lgeMatrix = ext$new_adlgeMatrix(m > 0, preferred_backend = "cpu"),
                  lgCMatrix = ext$new_adlgCMatrix(m > 0, preferred_backend = "cpu"))
  for (parent in names(objects)) {
    object <- objects[[parent]]
    cls <- class(object)[[1L]]
    stopifnot(methods::validObject(object), methods::is(object, parent),
              setequal(methods::extends(cls), c(cls, "aMatrix", methods::extends(parent))))
  }
  # Cross the 1.5/1.6 boundary in either direction without reinstalling.
  for (z in objects[c("dgeMatrix", "dgCMatrix")]) {
    f <- Matrix::qr(z)
    h <- Matrix::qr(ext$amatrix_materialize_host(z))
    stopifnot(identical(ext$amatrix_materialize_host(f), h),
              identical(Matrix::qr.coef(f, 1:3), Matrix::qr.coef(h, 1:3)))
    if ("qr.X" %in% getNamespaceExports(matrix_ns)) {
      reconstruct <- getExportedValue(matrix_ns, "qr.X")
      ref <- if (is.qr(h)) base::qr.X(h) else reconstruct(h)
      stopifnot(isTRUE(all.equal(reconstruct(f), ref, tolerance = 1e-10)))
    } else if (is.qr(h)) {
      stopifnot(isTRUE(all.equal(base::qr.X(f), base::qr.X(h), tolerance = 1e-10)))
    }
  }
  rhs <- c(1, 2)
  for (x in objects[c("dgeMatrix", "dgCMatrix")]) {
    product <- x %*% rhs
    stopifnot(methods::validObject(product), methods::is(product, "adgeMatrix"),
              identical(product@x, as.numeric(m %*% rhs)))
  }
  a <- methods::new("dgeMatrix", Dim = c(2L, 2L), x = c(4, 2, 1, 5),
                    Dimnames = list(rows = c("u", "v"), cols = c("a", "b")))
  x <- ext$adgeMatrix(a, mode = "exact")
  b <- matrix(1:4 + 0, 2L, dimnames = list(index = c("u", "v"), out = c("X", "Y")))
  same <- function(x, y) isTRUE(all.equal(as.matrix(x), as.matrix(y), tolerance = 1e-10))
  v <- c(i = TRUE, j = FALSE)
  actual <- Matrix::solve(x, v)
  expected <- Matrix::solve(a, v)
  stopifnot(same(rhs %*% x, rhs %*% a),
            methods::is(actual, "adgeMatrix") == methods::is(expected, "dgeMatrix"),
            same(actual, expected),
            same(Matrix::solve(x), Matrix::solve(a)),
            same(Matrix::solve(x, b), Matrix::solve(a, b)))
}
check_wrappers()
message("Wrapped double and logical class hierarchies matched Matrix")
named <- ext$with_amatrix(policy = "cpu", wrap = c("x", "s"), code = {
  stopifnot(methods::validObject(x), methods::validObject(s),
            methods::is(x, "adgeMatrix"), methods::is(s, "adgCMatrix"))
  as.matrix(s %*% x)
})
stopifnot(identical(named, expected[[5L]]), identical(probe(), expected))
message("Named inputs matched the live Matrix product")
before <- ext[[".__T__colSums:base"]]
ext$.onLoad(lib, "amatrix")
stopifnot(identical(before, ext[[".__T__colSums:base"]]))
api <- getNamespaceExports(matrix_ns)
exports <- getNamespaceExports(ext)
stopifnot(!length(setdiff(api, exports)))
# Older Matrix releases lack some conversions, scaling functions and the
# is.nan method table. Downgrading must also remove their stale bindings.
optional <- c(".CR2RC", ".diagN2U", ".dense2m", ".sparse2v", "rowScale",
              "colScale", "dimScale", ".__T__is.nan:base", "Matrix.Version", "expand2")
stopifnot(identical(intersect(optional, exports), intersect(optional, api)))
for (name in api[!startsWith(api, ".__T__")]) {
  if (!identical(getExportedValue(ext, name), getExportedValue(matrix_ns, name))) stop(name)
}
# A saved generic can reference a removed native symbol even when the
# class names, exports and the method signatures all match.
for (key in grep("^[.]__T__", getNamespaceExports(matrix_ns), value = TRUE)) {
  original <- getExportedValue(matrix_ns, key)
  imported <- getExportedValue(ext, key)
  for (sig in ls(original, all.names = TRUE)) {
    if (!identical(imported[[sig]], original[[sig]])) stop(key, " / ", sig)
  }
}
unloadNamespace("amatrix")
stopifnot(identical(probe(), expected))
message("Live Matrix ", getNamespaceVersion("Matrix"), " methods and unload passed")
