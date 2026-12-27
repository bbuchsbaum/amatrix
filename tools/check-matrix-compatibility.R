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
results <- list(
  dense = crossprod(M), sparse = A, solve = solve(A, b),
  factor_solve = solve(Cholesky(A), b), det = det(A), norm = norm(A, "F"),
  scaled = 2 * S, product = M %*% S, inner = t(M) %*% M,
  design = Z, bind = cbind(Z, Z), subset = Z[, 1:2],
  bool = S %&% S, nnz = nnzero(A), row = rowSums(Z), mean = colMeans(M),
  triangle = triu(A), sparse_summary = summary(S), rank = rankMatrix(M),
  difference = diff(S), inverse = chol2inv(chol(A)), drop = drop(S[, 1, drop = FALSE]),
  diagonal = isDiagonal(Diagonal(3)), combined = bdiag(S, S), determinant = determinant(A)
)
if (identical(packages, "Matrix")) {
  saveRDS(results, reference)
} else {
  expected <- readRDS(reference)
  for (name in names(expected)) {
    check <- all.equal(results[[name]], expected[[name]], tolerance = 1e-10)
    if (!isTRUE(check)) stop(name, " differs from Matrix alone: ", paste(check, collapse = ", "))
  }
}
message(paste(packages, collapse = " then "), " passed ", length(results), " workflows")
if (!identical(packages, "amatrix")) quit(save = "no")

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

for (n in c(1L, 2L, 31L, 32L, 33L, 65L)) {
  m <- matrix(rnorm(n * 17L), n, 17L)
  a <- adgeMatrix(m, mode = "exact")
  for (f in list(crossprod, tcrossprod)) {
    result <- as.matrix(f(a))
    stopifnot(identical(result, t(result)), isTRUE(all.equal(result, f(m), tolerance = 1e-10)))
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
