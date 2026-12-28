#!/usr/bin/env Rscript
# Compare installed versions with R_LIBS pointing at each library in turn.
# Includes scope entry, construction and cleanup in each timed expression.
# Use --inputs to include large conversions, reductions and a first write.
options(amatrix.optional_backends = FALSE)
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

set.seed(4501)
m <- matrix(rnorm(16), 4L)
r <- matrix(rnorm(20), 4L)
x <- as_adgeMatrix(m)
inside <- with_amatrix(wrap = TRUE, code = function(x) colMeans(x))

for (data in list(m, r)) {
  ref <- colMeans(Matrix::Matrix(data, sparse = FALSE))
  wrapped <- with_amatrix(wrap = TRUE, code = colMeans(Matrix(data, sparse = FALSE)))
  stopifnot(isTRUE(all.equal(ref, wrapped, tolerance = 1e-10)))
}

measure_setup <- function(i) {
  timing <- bench::mark(
    scope_only = with_amatrix(wrap = TRUE, code = NULL),
    scope_both = with_amatrix(policy = "cpu", precision = "strict", wrap = TRUE, code = NULL),
    plain = with_amatrix(code = NULL),
    wrapped = with_amatrix(wrap = TRUE, code = colMeans(x)),
    inside = inside(x),
    full = with_amatrix(wrap = TRUE, code = colMeans(Matrix(m, sparse = FALSE))),
    original = colMeans(Matrix::Matrix(m, sparse = FALSE)),
    rectangle = with_amatrix(wrap = TRUE, code = colMeans(Matrix(r, sparse = FALSE))),
    reference = colMeans(Matrix::Matrix(r, sparse = FALSE)),
    iterations = 700L, check = FALSE
  )
  data.frame(round = i, name = names(timing$expression),
             time_us = 1e6 * as.numeric(timing$median), bytes = as.numeric(timing$mem_alloc))
}
measure_inputs <- function(i) {
  timing <- bench::mark(
    wrap_base = as_adgeMatrix(X),
    wrap_dense = as_adgeMatrix(D),
    wrap_sparse = as_adgCMatrix(S),
    named_base = with_amatrix(wrap = "X", code = X),
    named_means = with_amatrix(wrap = "X", code = colMeans(X)),
    base_means = base::colMeans(X),
    Matrix_means = colMeans(Matrix::Matrix(X, sparse = FALSE)),
    wrap_and_write = change_first(X),
    iterations = 20L, check = FALSE
  )
  data.frame(round = i, name = names(timing$expression),
             time_us = 1e6 * as.numeric(timing$median), bytes = as.numeric(timing$mem_alloc))
}

measure <- measure_setup
if ("--inputs" %in% commandArgs(trailingOnly = TRUE)) {
  X <- matrix(rnorm(1024L^2), 1024L)
  D <- Matrix::Matrix(X, sparse = FALSE)
  S <- Matrix::rsparsematrix(4096L, 4096L, nnz = 1000000L)
  change_first <- function(source) {
    a <- as_adgeMatrix(source)
    a@x[1L] <- 999
    a
  }
  written <- change_first(X)
  stopifnot(written@x[1L] == 999, identical(X, as.matrix(D)),
            identical(as.matrix(as_adgeMatrix(X)), X),
            identical(amatrix_materialize_host(as_adgCMatrix(S)), S),
            isTRUE(all.equal(with_amatrix(wrap = "X", code = colMeans(X)),
                             base::colMeans(X), tolerance = 1e-10)))
  measure <- measure_inputs
}
write.csv(do.call(rbind, lapply(1:7, measure)), row.names = FALSE)
