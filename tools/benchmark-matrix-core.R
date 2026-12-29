#!/usr/bin/env Rscript
# Run with R_LIBS pointing at an installed amatrix. Compare versions in
# separate processes. The optional bench package measures time and R memory.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

cases_for <- function(n, kind, dense, sparse, mode = "exact") {
  x <- if (kind == "Matrix") dense else adgeMatrix(dense, mode = mode)
  s <- if (kind == "Matrix") sparse else adgCMatrix(sparse, mode = mode)
  v <- rep(1, n)
  list(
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
    subset = if (n >= 3L) function() x[, 1:3] else function() x[, 1:n, drop = FALSE]
  )
}

measure <- function(n, kind, dense, sparse) {
  cases <- cases_for(n, kind, dense, sparse)
  do.call(rbind, lapply(names(cases), function(op) {
    f <- cases[[op]]
    f() # exclude first dispatch and class initialization
    timing <- bench::mark(f(), iterations = if (n <= 32L) 250L else 40L, check = FALSE)
    data.frame(n, kind, op, median_us = as.numeric(timing$median) * 1e6,
               allocated_bytes = as.numeric(timing$mem_alloc))
  }))
}

# --paired alternates the order within each operation and retains all
# repetitions. Report the median paired ratio and the number of wins.
# --tiny adds sizes 1 through 16. Keep the original inputs and timings
# available with the original no-argument invocation. --scoped defines the
# same wrapped expressions inside a single with_amatrix(wrap = TRUE) block.
# --keep-classes uses the same ordinary inputs as the Matrix reference and
# verifies exact result classes, dimension labels and compressed structure.
# --auto permits float32 and lets amatrix choose a backend. Keep final
# outputs eager so timing includes downloads when a device is selected.
paired <- function(n, dense, sparse, rounds, scoped = FALSE, auto = FALSE, keep = FALSE) {
  mode <- if (auto) "fast" else "exact"
  if (auto) {
    old <- options(amatrix.defer_host = FALSE)
    on.exit(options(old))
    amatrix_fallback_log_reset()
  }
  ref <- cases_for(n, "Matrix", dense, sparse)
  wrapped <- if (scoped || keep) {
    with_amatrix(policy = if (auto) "auto" else "cpu",
                 precision = if (auto) "fast" else "strict", wrap = scoped, keep_classes = keep, code = {
      make_cases <- cases_for
      environment(make_cases) <- environment()
      make_cases(n, if (keep) "Matrix" else "amatrix", dense, sparse, mode)
    })
  } else cases_for(n, "amatrix", dense, sparse, mode)
  if (auto) {
    x <- environment(wrapped$dense_product)$x
    if (keep) {
      stopifnot(identical(class(x), class(dense)))
      route <- environment(get("%*%", envir = environment(wrapped$dense_product)))$route
      preferred <- route$preferred
      precision <- route$precision
    } else {
      preferred <- x@preferred_backend
      precision <- x@precision
    }
    stopifnot(length(preferred) == 1L, identical(precision, "fast"))
    message("n = ", n, ", preferred ", preferred, ", precision ", precision)
  }
  results <- do.call(rbind, lapply(names(ref), function(op) {
    a <- ref[[op]]
    b <- wrapped[[op]]
    ordinary <- function(z) if (isS4(z)) as.matrix(z) else z
    expected <- a()
    observed <- b()
    if (keep) {
      stopifnot(identical(class(expected), class(observed)),
                identical(dimnames(expected), dimnames(observed)))
      if (isS4(observed)) stopifnot(validObject(observed))
      if (is(expected, "CsparseMatrix"))
        stopifnot(identical(expected@i, observed@i), identical(expected@p, observed@p))
    }
    stopifnot(isTRUE(all.equal(ordinary(expected), ordinary(observed),
                               tolerance = if (auto) 1e-4 else 1e-10)))
    rm(expected, observed)
    iterations <- if (n <= 32L) 500L else 40L
    do.call(rbind, lapply(seq_len(rounds), function(round) {
      # Both expressions go through one identical zero-argument closure.
      if (round %% 2L) {
        first <- a
        second <- b
      } else {
        first <- b
        second <- a
      }
      times <- bench::mark(first(), second(), iterations = iterations, check = FALSE)
      if (!(round %% 2L)) times <- times[2:1, ]
      us <- as.numeric(times$median) * 1e6
      bytes <- as.numeric(times$mem_alloc)
      data.frame(n, op, round, Matrix_us = us[1], amatrix_us = us[2],
                 speedup = us[1] / us[2], Matrix_bytes = bytes[1], amatrix_bytes = bytes[2])
    }))
  }))
  if (auto) {
    results$preferred <- preferred
    results$precision <- precision
    results$size_fallbacks <- nrow(amatrix_fallback_log())
  }
  results
}

args <- commandArgs(trailingOnly = TRUE)
scoped <- "--scoped" %in% args
keep <- "--keep-classes" %in% args
auto <- "--auto" %in% args
if (scoped && keep) stop("Choose either --scoped or --keep-classes")
if ((scoped || auto || keep) && !"--paired" %in% args)
  stop("--scoped, --keep-classes and --auto require --paired")
sizes <- c(32L, 512L)
if ("--tiny" %in% args) sizes <- c(sizes, 1L, 2L, 4L, 8L, 16L)
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "6"))
stopifnot(rounds > 0L)
set.seed(42)
message("R ", getRversion(), ", Matrix ", packageVersion("Matrix"),
        ", amatrix ", find.package("amatrix"), ", BLAS ", extSoftVersion()[["BLAS"]])
results <- lapply(sizes, function(n) {
  dense <- Matrix::Matrix(matrix(rnorm(n*n), n), sparse = FALSE)
  if (!inherits(dense, "dgeMatrix")) {
    dense <- new("dgeMatrix", x = as.double(as.matrix(dense)), Dim = c(n, n))
  }
  sparse <- Matrix::rsparsematrix(n, n, if (n < 32L) 1 / n else 0.01)
  if ("--paired" %in% args) return(paired(n, dense, sparse, rounds, scoped, auto, keep))
  rbind(measure(n, "Matrix", dense, sparse), measure(n, "amatrix", dense, sparse))
})
results <- do.call(rbind, results)
if (scoped) results$scope <- "with_amatrix(wrap = TRUE)"
if (keep) results$scope <- "with_amatrix(keep_classes = TRUE)"
write.csv(results, row.names = FALSE)
