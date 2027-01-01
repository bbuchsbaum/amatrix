#!/usr/bin/env Rscript
# Compare installed versions with R_LIBS pointing at each library in turn.
# The default comparison times both scope entry and repeated calls inside a scope.
# Use --inputs to include large conversions, reductions and a first write.
# Use --outputs to time conversion to plain Matrix classes.
# Use --blocks to include scope entry and cleanup for short product loops.
# Use --prepared to define both functions once, then time the same loops.
# Use --single for one expression, including block setup and cleanup.
# Add --literal to --single to pass policy and precision on every call.
# Use --grouped to include block setup in a calculation with several results.
# Add --auto to --single, --grouped, --blocks or --prepared for the cost of
# live device selection. On Apple Silicon use Rscript -e 'source(...)'.
args <- commandArgs(trailingOnly = TRUE)
auto <- "--auto" %in% args
literal <- "--literal" %in% args
if (literal && !"--single" %in% args) stop("Use --literal with --single")
if (!auto) options(amatrix.optional_backends = FALSE)
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")
if (auto) {
  if (!any(c("--single", "--grouped", "--blocks", "--prepared") %in% args))
    stop("Use --auto with --single, --grouped, --blocks or --prepared")
  device <- amatrix_use_gpu(quiet = TRUE, precision = "fast")
  if (identical(device, FALSE)) stop("No accelerator enabled")
  message("Enabled ", device, " in ", amatrix_default_precision(), " precision")
}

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
  d <- new("dgeMatrix", Dim = dim(m), x = as.double(m))
  s <- methods::as(d, "CsparseMatrix")
  stopifnot(identical(with_amatrix(policy = "cpu", precision = "strict",
                                    keep_classes = TRUE, code = d %*% d), d %*% d),
            identical(with_amatrix(keep_classes = TRUE, code = d), d),
            identical(with_amatrix(wrap = "x", code = x), x),
            identical(as.matrix(with_amatrix(wrap = "m", code = m)), m),
            identical(amatrix_materialize_host(with_amatrix(wrap = "d", code = d)), d),
            identical(amatrix_materialize_host(with_amatrix(wrap = "s", code = s)), s),
            identical(with_amatrix(wrap = "d", code = colMeans(d)), colMeans(d)),
            isTRUE(all.equal(as.matrix(with_amatrix(wrap = c("d", "s"), code = d %*% s)),
                             as.matrix(d %*% s), tolerance = 1e-10)))
  timing <- bench::mark(
    scope_only = with_amatrix(wrap = TRUE, code = NULL),
    scope_both = with_amatrix(policy = "cpu", precision = "strict", wrap = TRUE, code = NULL),
    plain = with_amatrix(code = NULL),
    read = with_amatrix(keep_classes = TRUE, code = d),
    explicit = with_amatrix(policy = "cpu", precision = "strict",
                            keep_classes = TRUE, code = d %*% d),
    product = d %*% d,
    named_base = with_amatrix(wrap = "m", code = m),
    named_dense = with_amatrix(wrap = "d", code = d),
    named_sparse = with_amatrix(wrap = "s", code = s),
    named_reuse = with_amatrix(wrap = "x", code = x),
    named_means = with_amatrix(wrap = "d", code = colMeans(d)),
    named_product = with_amatrix(wrap = c("d", "s"), code = d %*% s),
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

measure_outputs <- function(i) {
  timing <- bench::mark(
    dense_host = amatrix_materialize_host(dense),
    sparse_host = amatrix_materialize_host(sparse),
    dense_as = methods::as(dense, "dgeMatrix"),
    sparse_as = methods::as(sparse, "dgCMatrix"),
    dense_labelled = methods::as(labelled_dense, "dgeMatrix"),
    sparse_labelled = methods::as(labelled_sparse, "dgCMatrix"),
    sparse_named_summary = rowSums(sparse, sparseResult = TRUE),
    iterations = 300L, check = FALSE
  )
  data.frame(round = i, name = names(timing$expression),
             time_us = 1e6 * as.numeric(timing$median), bytes = as.numeric(timing$mem_alloc))
}

measure_blocks <- function(i, prepared = FALSE) {
  reference <- function(a, count) {
    for (j in seq_len(count)) result <- a %*% a
    result
  }
  scoped <- if (prepared) {
    with_amatrix(keep_classes = TRUE, code = function(a, count) {
      for (j in seq_len(count)) result <- a %*% a
      result
    })
  } else {
    function(a, count) with_amatrix(keep_classes = TRUE, code = {
      for (j in seq_len(count)) result <- a %*% a
      result
    })
  }
  grid <- expand.grid(n = c(1L, 4L, 16L), count = c(1L, 2L, 4L, 8L, 16L, 32L))
  do.call(rbind, lapply(seq_len(nrow(grid)), function(k) {
    n <- grid$n[k]
    count <- grid$count[k]
    a <- new("dgeMatrix", Dim = c(n, n), x = rnorm(n * n))
    stopifnot(identical(reference(a, count), scoped(a, count)))
    first <- if (i %% 2L) reference else scoped
    second <- if (i %% 2L) scoped else reference
    timing <- bench::mark(first(a, count), second(a, count),
                          iterations = if (count <= 4L) 300L else 80L, check = FALSE)
    us <- 1e6 * as.numeric(timing$median)
    if (!(i %% 2L)) us <- rev(us)
    data.frame(round = i, n, count, Matrix_us = us[1L], amatrix_us = us[2L],
               speedup = us[1L] / us[2L])
  }))
}

measure <- measure_setup
measure_single <- function(i) {
  # Both sides use identical arguments. Check exact classes as well as
  # numeric values before alternating which expression is measured first.
  reference <- list(product = function(x) x %*% x, gram = function(x) crossprod(x),
                    tgram = function(x) tcrossprod(x), rows = function(x) rowSums(x),
                    cols = function(x) colSums(x), row_means = function(x) rowMeans(x),
                    col_means = function(x) colMeans(x))
  scoped <- list(
    product = function(x) with_amatrix(keep_classes = TRUE, code = x %*% x),
    gram = function(x) with_amatrix(keep_classes = TRUE, code = crossprod(x)),
    tgram = function(x) with_amatrix(keep_classes = TRUE, code = tcrossprod(x)),
    rows = function(x) with_amatrix(keep_classes = TRUE, code = rowSums(x)),
    cols = function(x) with_amatrix(keep_classes = TRUE, code = colSums(x)),
    row_means = function(x) with_amatrix(keep_classes = TRUE, code = rowMeans(x)),
    col_means = function(x) with_amatrix(keep_classes = TRUE, code = colMeans(x))
  )
  if (literal) {
    # Build the actual literal calls outside the timed loop. Passing
    # symbols would instead measure the general policy evaluation path.
    scoped <- lapply(scoped, function(f) {
      call <- body(f)
      stopifnot(identical(call[[1L]], quote(with_amatrix)))
      call$policy <- if (auto) "auto" else "cpu"
      call$precision <- if (auto) "fast" else "strict"
      body(f) <- call
      f
    })
  }
  do.call(rbind, lapply(c(1L, 4L, 16L, 32L), function(n) {
    a <- new("dgeMatrix", Dim = c(n, n), x = rnorm(n * n))
    do.call(rbind, lapply(names(scoped), function(op) {
      ref <- reference[[op]]
      candidate <- scoped[[op]]
      expected <- ref(a)
      got <- candidate(a)
      stopifnot(identical(class(got), class(expected)),
                isTRUE(all.equal(got, expected, tolerance = 1e-10)))
      first <- if (i %% 2L) ref else candidate
      second <- if (i %% 2L) candidate else ref
      times <- bench::mark(first(a), second(a), iterations = 500L, check = FALSE)
      us <- as.numeric(times$median) * 1e6
      if (!(i %% 2L)) us <- rev(us)
      data.frame(round = i, n, op, Matrix_us = us[1L], amatrix_us = us[2L],
                 speedup = us[1L] / us[2L])
    }))
  }))
}

measure_grouped <- function(i) {
  # Time the whole expression, including entry and cleanup, once on
  # preconstructed data. Use matching R functions on both sides.
  reference <- list(
    sums = function(x, y) list(rows = rowSums(x), cols = colSums(x)),
    margins = function(x, y) list(rowSums(x), colSums(x), rowMeans(x), colMeans(x)),
    summary = function(x, y) c(total = sum(rowSums(x)), peak = max(abs(colMeans(x)))),
    products = function(x, y) list(x %*% y, crossprod(x, y), tcrossprod(x, y)),
    product_means = function(x, y) {
      z <- x %*% y
      list(values = z, means = colMeans(z))
    },
    qr = function(x, y) {
      f <- qr(x)
      list(Q = qr.Q(f), R = qr.R(f))
    }
  )
  scoped <- lapply(reference, function(f) {
    body(f) <- substitute(with_amatrix(keep_classes = TRUE, code = computation),
                          list(computation = body(f)))
    f
  })
  do.call(rbind, lapply(c(1L, 4L, 16L, 32L), function(n) {
    a <- new("dgeMatrix", Dim = c(n, n), x = rnorm(n * n))
    b <- new("dgeMatrix", Dim = c(n, n), x = rnorm(n * n))
    do.call(rbind, lapply(names(scoped), function(op) {
      ref <- reference[[op]]
      candidate <- scoped[[op]]
      expected <- ref(a, b)
      got <- candidate(a, b)
      stopifnot(identical(class(got), class(expected)),
                identical(lapply(got, class), lapply(expected, class)),
                isTRUE(all.equal(got, expected, tolerance = 1e-10)))
      first <- if (i %% 2L) ref else candidate
      second <- if (i %% 2L) candidate else ref
      times <- bench::mark(first(a, b), second(a, b), iterations = 180L, check = FALSE)
      us <- as.numeric(times$median) * 1e6
      if (!(i %% 2L)) us <- rev(us)
      data.frame(round = i, n, op, Matrix_us = us[1L], amatrix_us = us[2L],
                 speedup = us[1L] / us[2L])
    }))
  }))
}

if (sum(c("--inputs", "--outputs", "--blocks", "--prepared", "--single", "--grouped") %in% args) > 1L)
  stop("Run one comparison at a time")
if ("--single" %in% args) measure <- measure_single
if ("--grouped" %in% args) measure <- measure_grouped
if ("--blocks" %in% args) measure <- measure_blocks
if ("--prepared" %in% args)
  measure <- function(i) measure_blocks(i, prepared = TRUE)
if ("--outputs" %in% args) {
  rownames(m) <- letters[1:4]
  m[abs(m) < 0.7] <- 0
  D <- new("dgeMatrix", x = as.double(m), Dim = dim(m), Dimnames = dimnames(m))
  S <- methods::as(D, "CsparseMatrix")
  dense <- as_adgeMatrix(D)
  sparse <- as_adgCMatrix(S)
  labelled_dense <- dense
  labelled_sparse <- sparse
  names(labelled_dense@Dimnames) <- names(labelled_sparse@Dimnames) <- c("rows", "cols")
  stopifnot(identical(amatrix_materialize_host(dense), D),
            identical(amatrix_materialize_host(sparse), S),
            identical(methods::as(labelled_dense, "dgeMatrix")@Dimnames, labelled_dense@Dimnames),
            identical(methods::as(labelled_sparse, "dgCMatrix")@Dimnames, labelled_sparse@Dimnames),
            identical(as.matrix(methods::as(dense, "dgeMatrix")), m),
            identical(as.matrix(methods::as(sparse, "dgCMatrix")), m),
            identical(rowSums(sparse, sparseResult = TRUE), rowSums(S, sparseResult = TRUE)))
  measure <- measure_outputs
}
if ("--inputs" %in% args) {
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
results <- do.call(rbind, lapply(1:7, measure))
if ("--single" %in% args) results$settings <- if (literal) "literal" else "default"
if ("--prepared" %in% args) results$prepared <- TRUE
if (auto) results$enabled <- device
write.csv(results, row.names = FALSE)
