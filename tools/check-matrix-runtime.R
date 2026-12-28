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
before <- ext[[".__T__colSums:base"]]
ext$.onLoad(lib, "amatrix")
stopifnot(identical(before, ext[[".__T__colSums:base"]]))
api <- getNamespaceExports(matrix_ns)
stopifnot(!length(setdiff(api, getNamespaceExports(ext))))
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
