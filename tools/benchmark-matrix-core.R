#!/usr/bin/env Rscript
# Run with R_LIBS pointing at an installed amatrix. Compare versions in
# separate processes. The optional bench package measures time and R memory.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

measure <- function(n, kind, dense, sparse) {
  x <- if (kind == "Matrix") dense else adgeMatrix(dense, mode = "exact")
  s <- if (kind == "Matrix") sparse else adgCMatrix(sparse, mode = "exact")
  v <- rep(1, n)
  cases <- list(
    dense_product = function() x %*% x,
    matrix_vector = function() x %*% v,
    dense_gram = function() crossprod(x),
    addition = function() x + x,
    scaling = function() x * 2,
    row_sums = function() rowSums(x),
    column_means = function() colMeans(x),
    sparse_product = function() s %*% s,
    sparse_gram = function() crossprod(s),
    sparse_sums = function() rowSums(s),
    sparse_dense = function() s %*% x,
    dense_sparse = function() x %*% s,
    sparse_scaling = function() s * 2,
    subset = function() x[, 1:3]
  )
  do.call(rbind, lapply(names(cases), function(op) {
    f <- cases[[op]]
    f() # exclude first dispatch and class initialization
    timing <- bench::mark(f(), iterations = if (n == 32L) 250L else 40L, check = FALSE)
    data.frame(n, kind, op, median_us = as.numeric(timing$median) * 1e6,
               allocated_bytes = as.numeric(timing$mem_alloc))
  }))
}

set.seed(42)
message("R ", getRversion(), ", Matrix ", packageVersion("Matrix"),
        ", amatrix ", find.package("amatrix"), ", BLAS ", extSoftVersion()[["BLAS"]])
results <- lapply(c(32L, 512L), function(n) {
  dense <- Matrix::Matrix(matrix(rnorm(n*n), n), sparse = FALSE)
  sparse <- Matrix::rsparsematrix(n, n, 0.01)
  rbind(measure(n, "Matrix", dense, sparse), measure(n, "amatrix", dense, sparse))
})
write.csv(do.call(rbind, results), row.names = FALSE)
