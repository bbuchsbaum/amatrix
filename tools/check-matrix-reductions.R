#!/usr/bin/env Rscript
# Rscript --vanilla tools/check-matrix-reductions.R
# Compare the installed Matrix release with three ways to run the same
# summaries. Include the cache admission boundary, empty margins and
# argument combinations whose diagnostics differ between releases.
options(amatrix.optional_backends = FALSE)
suppressPackageStartupMessages(library(amatrix))
set.seed(8328101L)

# A trailing NA and one followed by another addition may behave differently
# in NaN + x even when identical(x, y) succeeds. Compare just the NA bits,
# allowing the hardware to choose its own ordinary NaN for Inf - Inf.
missing_bits_match <- function(x, y) {
  if (!is.double(y) || !anyNA(y)) return(TRUE)
  missing <- is.na(y) & !is.nan(y)
  identical(x[missing], y[missing], single.NA = FALSE)
}

observe <- function(expr) {
  warnings <- character()
  answer <- tryCatch(withCallingHandlers(withVisible(expr), warning = function(w) {
    warnings <<- c(warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  }), error = function(e) list(error = conditionMessage(e), class = class(e)))
  list(answer = answer, warnings = warnings)
}

run <- function(op, x, flag, dims) {
  if (identical(flag, "omitted")) return(observe(op(x)))
  if (dims) return(observe(op(x, na.rm = flag, dims = stop("forced dims"))))
  observe(op(x, na.rm = flag))
}

reference <- list(rowSums = Matrix::rowSums, colSums = Matrix::colSums,
                  rowMeans = Matrix::rowMeans, colMeans = Matrix::colMeans)
paths <- list(
  direct = list(rowSums, colSums, rowMeans, colMeans),
  wrapped = with_amatrix(wrap = TRUE, code = list(rowSums, colSums, rowMeans, colMeans)),
  ordinary = with_amatrix(keep_classes = TRUE, code = list(rowSums, colSums, rowMeans, colMeans))
)
for (i in seq_along(reference)) {
  stopifnot(!identical(paths$wrapped[[i]], reference[[i]]),
            !identical(paths$ordinary[[i]], reference[[i]]))
}

check <- function(host, wrap, sample_id) {
  inputs <- list(direct = wrap(host, mode = "exact"), wrapped = wrap(host, mode = "exact"),
                 ordinary = host)
  checked <- 0L
  for (i in seq_along(reference)) {
    for (prime in c(TRUE, FALSE)) {
      # Warm the tiny-input path, then change the removal flag or supply
      # a nonstandard argument. Both the result and any warnings matter.
      for (j in seq_len(20L)) paths$direct[[i]](inputs$direct, na.rm = prime)
      flags <- list(prime, !prime, "omitted", 1L, c(FALSE, TRUE), NA, NULL,
                    logical(0), matrix(TRUE, 1L), c(value = TRUE))
      for (flag in flags) for (dims in c(FALSE, TRUE)) {
        if (dims && identical(flag, "omitted")) next
        expected <- run(reference[[i]], host, flag, dims)
        for (path in names(paths)) {
          got <- run(paths[[path]][[i]], inputs[[path]], flag, dims)
          if (!identical(got, expected) || !missing_bits_match(got$answer$value, expected$answer$value)) {
            stop(sprintf(paste("Matrix %s, %s, %d x %d, sample %d, %s, %s,",
                               "primed with %s, na.rm = %s, dims supplied = %s\n%s"),
                         packageDescription("Matrix")$Version, class(host)[1L],
                         nrow(host), ncol(host), sample_id, path, names(reference)[i],
                         prime, deparse1(flag), dims,
                         if (identical(got, expected)) "different NA payload" else
                           paste(all.equal(expected, got, tolerance = 0), collapse = "\n")),
                 call. = FALSE)
          }
          checked <- checked + 1L
        }
      }
    }
  }
  checked
}

grid <- rbind(c(0L, 2L), c(1L, 1L), c(2L, 0L), c(2L, 3L), c(5L, 3L),
              c(7L, 6L), c(16L, 16L), c(32L, 32L), c(33L, 32L), c(4L, 80L))
count <- 0L
for (i in seq_len(nrow(grid))) for (sample_id in 1:4) {
  n <- grid[i, 1L]
  p <- grid[i, 2L]
  values <- if (sample_id < 3L) c(-5, -3, -1, 1, 0, 0, 0, 2, 33, 4) else
    c(NA_real_, NaN, Inf, -Inf, 0, 0, 1, 2, -4, 7)
  data <- sample(values, n * p, replace = TRUE)
  if (sample_id == 1L && length(data)) data[1L] <- NA_real_
  dn <- if (sample_id == 4L) list(R = as.character(seq_len(n)), C = as.character(seq_len(p))) else
    list(NULL, NULL)
  dense <- new("dgeMatrix", Dim = c(n, p), x = data, Dimnames = dn)
  count <- count + check(dense, adgeMatrix, sample_id)
  count <- count + check(as(dense, "CsparseMatrix"), adgCMatrix, sample_id)
}
stopifnot(count == 36480L)
message("Matrix ", packageDescription("Matrix")$Version, " matched ", count,
        " dense and sparse reduction comparisons")

# Split independent outputs across workers. Check odd boundaries, counts
# at the end of a row block, and missing values outside the initial sample.
bulk <- 0L
for (shape in list(c(2053L, 129L), c(1027L, 1023L), c(129L, 2053L))) {
  m <- shape[1L]
  n <- shape[2L]
  values <- (seq_len(m * n) %% 257L - 128L) / 128
  for (pattern in c("finite", "first", "late", "scattered")) {
    v <- values
    if (pattern == "first") v[1L] <- NA_real_
    if (pattern == "late") v[seq.int(m * n %/% 2L, m * n, by = 37L)] <- NaN
    if (pattern == "scattered") {
      v[seq.int(1L, m * n, by = 5L)] <- NA_real_
      v[seq.int(m, m * n, by = m)] <- NaN
      v[(m * (n - 1L) + 1L):(m * n)] <- NA_real_
      v[2:3] <- c(Inf, -Inf)
    }
    host <- new("dgeMatrix", Dim = shape, x = v,
                Dimnames = list(as.character(seq_len(m)), as.character(seq_len(n))))
    wrapped <- adgeMatrix(host, mode = "exact")
    for (cap in c(1L, 4L)) {
      options(amatrix.cpu_threads = cap)
      for (i in seq_along(reference)) {
        for (remove in c(FALSE, TRUE)) {
          expected <- reference[[i]](host, na.rm = remove)
          for (path in names(paths)) {
            x <- if (path == "ordinary") host else wrapped
            got <- paths[[path]][[i]](x, na.rm = remove)
            if (!identical(got, expected) || !missing_bits_match(got, expected))
              stop(sprintf("%s %s (%d x %d), pattern %s, na.rm = %s, cap %d",
                           path, names(reference)[i], m, n, pattern, remove, cap))
            bulk <- bulk + 1L
          }
        }
      }
    }
  }
}
stopifnot(bulk == 576L)
message(bulk, " large dense reduction comparisons matched Matrix")
