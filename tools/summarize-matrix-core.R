#!/usr/bin/env Rscript
# One --paired CSV per fresh process, all from the same mode and grid.
# Keep this list independent of the producer so removing a case is visible.
summarize_core <- function(files, tiny, rounds) {
  sizes <- if (tiny) c(1, 2, 4, 8, 16, 32, 512) else c(32, 512)
  ops <- c("dense_product", "matrix_vector", "dense_gram", "addition",
           "scaling", "row_sums", "column_means", "sparse_product",
           "sparse_gram", "sparse_sums", "sparse_dense", "dense_sparse",
           "sparse_scaling", "subset")
  keys <- c("n", "op", "round")
  measures <- c("Matrix_us", "amatrix_us", "speedup", "Matrix_bytes", "amatrix_bytes")
  if (!length(files) || anyDuplicated(normalizePath(files, mustWork = TRUE)))
    stop("Supply each paired file exactly once")
  if (!is.finite(rounds) || rounds < 1 || rounds != floor(rounds))
    stop("AMATRIX_BENCH_ROUNDS must be a positive integer")
  read_run <- function(i) {
    path <- files[i]
    d <- read.csv(path, stringsAsFactors = FALSE)
    if (!all(c(keys, measures) %in% names(d)) ||
        nrow(d) != length(ops) * length(sizes) * rounds ||
        anyDuplicated(d[keys]) || !all(d$n %in% sizes) ||
        !all(d$op %in% ops) || !all(d$round %in% seq_len(rounds)))
      stop("Incomplete or duplicated grid in ", path, ". Check --tiny and AMATRIX_BENCH_ROUNDS")
    if (!all(is.finite(d$Matrix_us) & d$Matrix_us > 0 &
             is.finite(d$amatrix_us) & d$amatrix_us > 0))
      stop("Invalid timing in ", path)
    ratio <- d$Matrix_us / d$amatrix_us
    if (!all(is.finite(ratio)) || !isTRUE(all.equal(ratio, d$speedup, tolerance = 1e-10)))
      stop("Invalid paired speedup in ", path)
    d$speedup <- ratio
    scoped <- "scope" %in% names(d)
    auto <- "precision" %in% names(d)
    keep <- scoped && identical(unique(d$scope), "with_amatrix(keep_classes = TRUE)")
    if (scoped && !keep && !identical(unique(d$scope), "with_amatrix(wrap = TRUE)"))
      stop("Invalid scope in ", path)
    if (auto && !identical(unique(d$precision), "fast"))
      stop("Invalid precision in ", path)
    if (auto && any(d$size_fallbacks > 0)) warning("Backend fallbacks in ", path)
    d$mode <- if (keep) {
      if (auto) "auto-matrix" else "matrix"
    } else if (scoped) {
      if (auto) "auto" else "scoped"
    } else if (auto) "auto-s4" else "s4"
    # This preference describes dispatch policy. It does not establish
    # which kernel ran. Older automatic files may lack the field.
    if (!auto) d$preferred <- "cpu" else if (!"preferred" %in% names(d)) {
      d$preferred <- NA_character_
    } else if (!is.character(d$preferred) || anyNA(d$preferred) || any(!nzchar(d$preferred))) {
      stop("Invalid device preference in ", path)
    }
    d$process <- i
    d[c("mode", "preferred", "process", keys, measures)]
  }
  data <- do.call(rbind, lapply(seq_along(files), read_run))
  if (length(unique(data$mode)) != 1L) stop("Cannot combine different dispatch modes")
  preferences <- unique(data[c("n", "preferred")])
  if (anyDuplicated(preferences$n)) stop("Cannot combine different device preferences for one size")
  groups <- split(data, list(data$n, data$op), drop = TRUE)
  rows <- lapply(groups, function(g) {
    per_process <- tapply(g$speedup, g$process, median)
    data.frame(mode = g$mode[1], n = g$n[1], op = g$op[1],
               as.list(vapply(g[measures], median, numeric(1))),
               wins = sum(g$speedup > 1), rounds = nrow(g),
               process_wins = sum(per_process > 1), processes = length(files),
               minimum_process_speedup = min(per_process),
               maximum_process_speedup = max(per_process), preferred = g$preferred[1])
  })
  result <- do.call(rbind, rows)
  result[order(result$n, result$op), ]
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  flags <- startsWith(args, "--")
  if (!all(args[flags] %in% c("--tiny", "--require-faster", "--require-every-process")) || all(flags))
    stop("Usage: summarize-matrix-core.R [--tiny] [--require-faster] [--require-every-process] run1.csv [run2.csv ...]")
  results <- summarize_core(args[!flags], "--tiny" %in% args,
                            as.numeric(Sys.getenv("AMATRIX_BENCH_ROUNDS", "6")))
  write.csv(results, row.names = FALSE)
  slow <- results[results$speedup <= 1, ]
  label <- switch(results$mode[1], matrix = "keep_classes", `auto-matrix` = "auto, keep_classes",
                  results$mode[1])
  message(sprintf(paste("amatrix was faster than Matrix in %d/%d cases (%s).",
                        "Median %.3fx, minimum %.3fx. %d/%d rounds won."),
                  nrow(results) - nrow(slow), nrow(results), label,
                  median(results$speedup), min(results$speedup), sum(results$wins), sum(results$rounds)))
  misses <- results[results$process_wins < results$processes, ]
  if (results$processes[1] > 1L)
    message(sprintf("%d/%d cases won in all %d processes.",
                    nrow(results) - nrow(misses), nrow(results), results$processes[1]))
  if ("--require-every-process" %in% args && nrow(misses))
    stop("A process tied or lost in ",
         paste(paste0(misses$op, "(", misses$n, ")"), collapse = ", "), call. = FALSE)
  if ("--require-faster" %in% args && nrow(slow))
    stop("Ties or losses in ", paste(paste0(slow$op, "(", slow$n, ")"), collapse = ", "), call. = FALSE)
}
