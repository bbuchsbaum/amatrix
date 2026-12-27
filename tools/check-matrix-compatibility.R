#!/usr/bin/env Rscript
# Run from the repository root with amatrix installed in R_LIBS. Each
# attachment order needs a clean S4 method table and a fresh search path.
args <- commandArgs(trailingOnly = TRUE)
if (!length(args)) {
  message(R.version.string, " / ", R.version$platform,
          " / Matrix ", packageDescription("Matrix")$Version,
          " / amatrix ", find.package("amatrix"))
  reference <- tempfile(fileext = ".rds")
  for (packages in list("Matrix", "amatrix", c("Matrix", "amatrix"), c("amatrix", "Matrix"))) {
    status <- system2(file.path(R.home("bin"), "Rscript"),
                      c("--vanilla", "tools/check-matrix-compatibility.R",
                        shQuote(reference), packages))
    if (status != 0L) stop("Compatibility failure loading ", paste(packages, collapse = " then "))
  }
  quit(save = "no")
}

options(amatrix.quiet_startup = TRUE, warn = 2)
reference <- args[[1L]]
packages <- args[-1L]
for (pkg in packages) library(pkg, character.only = TRUE)
stopifnot(("package:Matrix" %in% search()) == ("Matrix" %in% packages),
          ("package:amatrix" %in% search()) == ("amatrix" %in% packages))

# Deliberately unqualified. Matrix alone supplies the independent reference.
set.seed(99)
M <- Matrix(matrix(rnorm(30), 10, 3), sparse = FALSE)
S <- sparseMatrix(i = c(1, 2, 2, 3), j = c(1, 1, 2, 3), x = c(2, 4, 1, 3))
A <- crossprod(S) + Diagonal(3)
b <- matrix(1:6, 3, 2)
Z <- sparse.model.matrix(~ 0 + f, data.frame(f = factor(rep(letters[1:3], 2))))
v <- sparseVector(i = c(1L, 3L), x = c(1, 2), length = 6L)
results <- list(
  dense = crossprod(M), sparse = A, solve = solve(A, b),
  factor_solve = solve(Cholesky(A), b), det = det(A), norm = norm(A, "F"),
  scaled = 2 * S, product = M %*% S, inner = t(M) %*% M,
  design = Z, bind = cbind(Z, Z), subset = Z[, 1:2],
  bool = S %&% S, nnz = nnzero(A), row = rowSums(Z), mean = colMeans(M),
  triangle = triu(A), sparse_summary = summary(S), rank = rankMatrix(M),
  difference = diff(S), inverse = chol2inv(chol(A)), drop = drop(S[, 1, drop = FALSE]),
  diagonal = isDiagonal(Diagonal(3)), combined = bdiag(S, S), determinant = determinant(A),
  row_scale = rowScale(S, c(1, 2, 3)), col_scale = colScale(M, c(1, 2, 3)),
  both_scale = dimScale(S, c(1, 2, 3), c(3, 2, 1)), triplets = mat2triplet(S),
  perm = invPerm(c(3L, 1L, 2L)), sparse_format = formatSparseM(S),
  sequence = abIseq1(2L, 5L),
  head = head(S, 2L), tail = tail(S), format = format(S),
  prints = capture.output(print(S)), unname = unname(M), zap = zapsmall(M),
  compare = all.equal(S, S + 1e-14), toeplitz = toeplitz(v),
  factor_update = update(Cholesky(A), A, mult = 1),
  combined_vector = c.sparseVector(v, v), null_names = is.null.DN(S@Dimnames),
  replace_diagonal = { tmp <- S; diag(tmp) <- 5; tmp }
)
api <- getNamespaceExports("Matrix")
if ("Matrix.Version" %in% api) results$version <- Matrix.Version()
if ("aggregateT" %in% api) results$aggregated <- aggregateT(as(S, "TsparseMatrix"))
if ("signPerm" %in% api) results$sign <- signPerm(c(3L, 1L, 2L))
if ("qr.X" %in% api) results$qr_reconstruct <- qr.X(qr(as(M, "CsparseMatrix")))
if (identical(packages, "Matrix")) {
  saveRDS(results, reference)
} else {
  expected <- readRDS(reference)
  for (name in names(expected)) {
    stopifnot(identical(class(results[[name]]), class(expected[[name]])))
    check <- all.equal(results[[name]], expected[[name]], tolerance = 1e-10)
    if (!isTRUE(check)) stop(name, " differs from Matrix alone: ", paste(check, collapse = ", "))
  }
}
message(paste(packages, collapse = " then "), " passed ", length(results), " workflows")
if (!identical(packages, "amatrix")) quit(save = "no")

public <- api[!startsWith(api, ".")]
missing_exports <- setdiff(public, getNamespaceExports("amatrix"))
if (length(missing_exports)) stop("Missing Matrix exports: ", paste(missing_exports, collapse = ", "))
message("All ", length(public), " public Matrix names are available")

helpers <- c("rowScale", "colScale", "dimScale", "fac2Sparse", "facmul",
             "mat2triplet", "anyDuplicatedT", "qr2rankMatrix", "invPerm",
             "MatrixClass", "T2graph", "graph2T", "formatSparseM", "formatSpMatrix",
             "printSpMatrix", "printSpMatrix2", "abIseq", "abIseq1", "rep2abI",
             "Matrix.Version", "aggregateT", "asUniqueT", "isUniqueT", "expand1",
             "expand2", "asPerm", "invertPerm", "isPerm", "signPerm")
for (name in intersect(helpers, api)) {
  stopifnot(identical(getExportedValue("amatrix", name), getExportedValue("Matrix", name)))
}
message(length(intersect(helpers, api)), " specialized helper bindings matched Matrix")

# Retain the installed generic and method tables. Some Matrix versions
# export qr.X or uniqTsparse only during part of their support window.
generics <- c("all.equal", "format", "head", "tail", "image", "print", "toeplitz",
              "unname", "update", "zapsmall", "diag<-", "qr.X", "is.null.DN",
              "c.sparseVector", "uniqTsparse", "Arith", "Compare", "Logic",
              "Math", "Math2", "Ops", "Summary", "cbind2", "rbind2", "coerce",
              "show", "crossprod", "tcrossprod", "cBind", "rBind")
for (name in intersect(generics, api)) {
  stopifnot(identical(getExportedValue("amatrix", name), getExportedValue("Matrix", name)))
}

wrapped <- with_amatrix(policy = "cpu", precision = "strict", wrap = TRUE, code = {
  # Check the installed version's tolerances, triangular expansion, default
  # density choice and named general inputs before comparing operations.
  for (input in list(matrix(c(1, 2, 2 + 1e-15, 3), 2L), diag(4),
                     matrix(c(1, 2, 0, 3), 2L), matrix(c(0, 1, 0, 0, 0, 0), 2L),
                     matrix(1:6, 2L, dimnames = list(r = letters[1:2], c = LETTERS[1:3])))) {
    stopifnot(identical(amatrix_materialize_host(Matrix(input)), Matrix::Matrix(input)),
              identical(amatrix_materialize_host(Matrix(input, sparse = FALSE)),
                        Matrix::Matrix(input, sparse = FALSE)))
  }
  x <- Matrix(as.matrix(M), sparse = FALSE)
  y <- sparseMatrix(i = c(1, 2, 2, 3), j = c(1, 1, 2, 3), x = c(2, 4, 1, 3))
  stopifnot(is(x, "adgeMatrix"), is(y, "adgCMatrix"),
            identical(class(Diagonal(3)), class(Matrix::Diagonal(3))),
            identical(class(Matrix::Matrix(as.matrix(M), sparse = FALSE)), class(M)),
            isTRUE(all.equal(rowSums(x), Matrix::rowSums(M), tolerance = 1e-10)),
            isTRUE(all.equal(colMeans(y), Matrix::colMeans(amatrix_materialize_host(y)),
                             tolerance = 1e-10)),
            isTRUE(all.equal(as.matrix(crossprod(x)), as.matrix(Matrix::crossprod(M)),
                             tolerance = 1e-10)))
  x %*% y
})
stopifnot(is(wrapped, "adgeMatrix"), validObject(wrapped),
          isTRUE(all.equal(as.matrix(wrapped), as.matrix(results$product), tolerance = 1e-10)),
          identical(class(Matrix(as.matrix(M), sparse = FALSE)), class(M)))
message("Scoped dense and sparse constructors matched Matrix")

# The placeholder must stay compact through a version-3 RDS round-trip
# even on hosts with no device backend installed.
deferred <- getFromNamespace("new_adgeMatrix_deferred", "amatrix")
slot_data <- deferred(c(257L, 129L), preferred_backend = "cpu")@x
wire <- serialize(slot_data, NULL, version = 3L)
stopifnot(length(wire) < 4096L, identical(unserialize(wire), rep(NaN, 257L * 129L)))
message("Compact deferred storage survived serialization")

# Wrapped results have distinct classes. Check validity, values, dimensions,
# names and error behavior against the same Matrix installation.
product <- function(f, x, y) {
  value <- tryCatch(f(x, y), error = identity)
  if (inherits(value, "error")) return(list(error = TRUE))
  if (isS4(value)) validObject(value)
  list(error = FALSE, value = as.matrix(value))
}
ops <- list(matmul = `%*%`, crossprod = crossprod, tcrossprod = tcrossprod)
checked <- 0L
for (make in list(adgeMatrix, adgCMatrix)) {
  for (n in 0:3) for (p in 0:3) {
    m <- matrix(seq_len(n * p) + 0, n, p,
                dimnames = list(letters[seq_len(n)], LETTERS[seq_len(p)]))
    x <- make(m, mode = "exact")
    h <- amatrix_materialize_host(x)
    for (op in names(ops)) for (k in 0:4) for (left in c(TRUE, FALSE)) {
      v <- seq_len(k)
      run <- function(z) {
        if (left) product(ops[[op]], v, z) else product(ops[[op]], z, v)
      }
      check <- all.equal(run(x), run(h), tolerance = 1e-10)
      if (!isTRUE(check)) {
        stop(sprintf("%s %dx%d %s vector length %d, left %s: %s",
                     class(x), n, p, op, k, left, paste(check, collapse = ", ")))
      }
      checked <- checked + 1L
    }
  }
}
message(checked, " wrapped vector products matched Matrix")

# Exercise compiled paths on the target platform, including odd panel
# widths, empty dimensions, both mixed products and multiword CSC output.
compare <- function(actual, expected) {
  if (isS4(actual)) validObject(actual)
  if (isS4(expected)) {
    stopifnot(is(actual, "sparseMatrix") == is(expected, "sparseMatrix"))
    actual <- as.matrix(actual)
    expected <- as.matrix(expected)
  }
  check <- all.equal(actual, expected, tolerance = 1e-10)
  if (!isTRUE(check)) stop(paste(check, collapse = ", "))
}
host <- amatrix_materialize_host
for (dims in list(c(0L, 2L, 3L), c(3L, 0L, 2L), c(1L, 1L, 1L),
                  c(3L, 4L, 7L), c(65L, 31L, 17L), c(257L, 9L, 33L))) {
  m <- dims[1L]
  k <- dims[2L]
  n <- dims[3L]
  u <- matrix(rnorm(m * k), m, k)
  v <- matrix(rnorm(k * n), k, n)
  u[abs(u) < 1] <- 0
  v[abs(v) < 1] <- 0
  for (left in list(adgeMatrix, adgCMatrix)) {
    x <- left(u, mode = "exact")
    h <- host(x)
    for (right in list(adgeMatrix, adgCMatrix)) {
      y <- right(v, mode = "exact")
      compare(x %*% y, h %*% host(y))
    }
    compare(x %*% rep(1, k), h %*% rep(1, k))
    compare(x * 2, h * 2)
    compare(2 * x, 2 * h)
    # Matrix 1.5-4.1 and 1.6-1.1 call DSYRK with an invalid leading
    # dimension for a zero-row dense input. Check the mathematical result
    # directly as well as checking Matrix on all other shapes.
    if (!m && is(x, "adgeMatrix")) {
      compare(as.matrix(crossprod(x)), base::crossprod(u))
    } else {
      compare(crossprod(x), crossprod(h))
    }
    for (f in list(tcrossprod, rowSums, colSums, rowMeans, colMeans)) {
      compare(f(x), f(h))
    }
    if (is(x, "adgeMatrix")) {
      compare(x + x, h + h)
      if (k) compare(x[, c(1L, k), drop = FALSE], h[, c(1L, k), drop = FALSE])
    }
  }
}
message("Dense, mixed and compressed operations matched Matrix")

for (n in c(1L, 2L, 31L, 32L, 33L, 65L, 95L, 96L, 129L, 257L)) {
  m <- matrix(rnorm(n * 17L), n, 17L)
  a <- adgeMatrix(m, mode = "exact")
  for (f in list(crossprod, tcrossprod)) {
    g <- f(a)
    ref <- f(m)
    if (nrow(g) >= 96L) {
      v <- rnorm(nrow(g))
      compare(g@x[[nrow(g)]], ref[nrow(g), 1L])
      compare(diag(g), diag(ref))
      compare(as.matrix(g[, 1:3]), ref[, 1:3])
      compare(as.matrix(g %*% v), ref %*% v)
      compare(rowSums(g), rowSums(ref))
      compare(colMeans(g), colMeans(ref))
      copy <- g
      copy@x[2L] <- -10
      stopifnot(copy@x[[2L]] == -10)
      compare(copy@x[[nrow(g) + 1L]], ref[1L, 2L])
      compare(as.matrix(unserialize(serialize(g, NULL))), ref)
    }
    result <- as.matrix(g)
    stopifnot(identical(result, t(result)), isTRUE(all.equal(result, ref, tolerance = 1e-10)))
  }
}
n <- 100000L
x <- adgCMatrix(sparseMatrix(i = seq_len(n), j = seq_len(n), x = rep(c(2, 3), n / 2)),
                 mode = "exact")
for (f in list(crossprod, tcrossprod, function(x) x %*% x, function(x) crossprod(x, x))) {
  y <- f(x)
  stopifnot(validObject(y), is(y, "adgCMatrix"), identical(y@p, x@p),
            identical(y@i, x@i), identical(y@x, x@x^2))
}
message("Dense Gram and 100000-by-100000 compressed sparse checks passed")

# Exercise workspace reuse even on platforms where it is opt-in. Holding
# only a numeric slot must prevent the next operation from overwriting it.
local({
  old <- options(amatrix.cpu_workspace_mb = 2, amatrix.optional_backends = FALSE)
  on.exit(options(old))
  gc()
  amatrix_gc()
  h <- matrix(rnorm(256L^2), 256L)
  x <- adgeMatrix(h, mode = "exact")
  keep <- (x %*% x)@x
  base_copy <- as.matrix(x * 2)
  view <- as.matrix(x)
  view[1L] <- -900
  stopifnot(identical(as.matrix(x), h))
  other <- as.matrix(x)
  changed <- x
  changed@x[2L] <- 900
  stopifnot(identical(other, h), identical(unserialize(serialize(view, NULL)), view))
  g <- crossprod(x)
  saved <- serialize(g, NULL)
  rm(g)
  gc()
  stats <- amatrix_memory_stats()$cpu_workspace
  stopifnot(stats$buffers > 0L, stats$bytes <= stats$max_bytes)
  z <- x * 3
  stopifnot(amatrix_memory_stats()$cpu_workspace$reuses > stats$reuses)
  compare(keep, as.vector(h %*% h))
  stopifnot(identical(base_copy, h * 2))
  compare(as.matrix(unserialize(saved)), crossprod(h))
  amatrix_gc()
  stopifnot(amatrix_memory_stats()$cpu_workspace$bytes == 0)
  compare(as.matrix(z), h * 3)
})
message("CPU buffer reuse, aliases and serialization passed")

for (make in list(adgeMatrix, adgCMatrix)) {
  a <- make(matrix(1:6 + 0, 2, dimnames = list(rows = letters[1:2], cols = LETTERS[1:3])),
            mode = "exact")
  b <- make(matrix(1:6 + 0, 3), mode = "exact")
  compare(a %*% b, host(a) %*% host(b))
  compare(b %*% a, host(b) %*% host(a))
  compare(crossprod(a), crossprod(host(a)))
  compare(tcrossprod(a), tcrossprod(host(a)))
}
message("Product axis labels matched the installed Matrix")

# On Windows, tools::R_user_dir() defaults to LOCALAPPDATA. A new cache
# location must invalidate both the R and native negative lookup.
if (.Platform$OS.type == "windows") local({
  Sys.unsetenv(c("R_USER_CACHE_DIR", "XDG_CACHE_HOME"))
  Sys.setenv(LOCALAPPDATA = tempfile("empty"))
  options(amatrix.optional_backends = FALSE)
  b <- amatrix_test_backend(precision_modes = "fast")
  amatrix_with_test_backend({
    x <- adgeMatrix(matrix(1:4, 2L), backend = "mlx", precision = "fast")
    stopifnot(identical(rowSums(x), c(4, 6)), is.null(b$calls$rowSums))
    Sys.setenv(LOCALAPPDATA = tempfile("calibrated"))
    path <- file.path(tools::R_user_dir("amatrix", "cache"), "calibration.rds")
    stopifnot(startsWith(path, Sys.getenv("LOCALAPPDATA")))
    dir.create(dirname(path), recursive = TRUE)
    saveRDS(list(version = "1", thresholds = list(mlx = list(rowSums = 0))), path)
    stopifnot(identical(rowSums(x), c(4, 6)), identical(b$calls$rowSums, 1L))
  }, backend = b, name = "mlx")
  message("Windows cache location changes honored")
})
