#!/usr/bin/env Rscript
# Validate one of the complete routing comparisons in quality-tracking.md.
# Supply every CSV for one output mode, with each group run in three fresh
# processes. Matrix_ms and amatrix_ms are medians, not a raw timing pair.
routing_grid <- function(mode) {
  named <- mode %in% c("named", "keep")
  square <- if (named) c(32, 512, 1024, 1280, 1536, 2048) else
    c(32, 512, 1024, 1152, 1280, 1408, 1536, 2048, 3072)
  scenarios <- if (named) c("cold", "chain", "gram") else c("cold", "reuse", "chain", "gram")
  dense <- expand.grid(n = square, scenario = scenarios, stringsAsFactors = FALSE)
  dense$width <- dense$n
  if (!named) {
    narrow <- expand.grid(n = c(1536, 2048, 3072), scenario = "cold",
                          width = c(1, 8, 64, 192, 256, 320, 384, 448, 512, 1024),
                          stringsAsFactors = FALSE)
    dense <- rbind(dense, narrow)
  }
  dense$sparse_nnz <- 0
  sparse <- expand.grid(n = 4096, scenario = if (named) "cold" else c("cold", "reuse"),
                        width = c(1, 16, 64, 128, 256, 512), sparse_nnz = 1000000,
                        stringsAsFactors = FALSE)
  grid <- rbind(dense, sparse)
  if (named) grid$scenario <- paste0(mode, "-", grid$scenario)
  grid
}

summarize_routes <- function(files, mode = "matrix") {
  if (!mode %in% c("matrix", "slot", "named", "keep", "solve", "keep-solve"))
    stop("Unknown output mode")
  if (!length(files) || anyDuplicated(normalizePath(files, mustWork = TRUE)))
    stop("Supply each routing file exactly once")
  output <- if (mode == "slot") "slot" else "matrix"
  key <- function(d) sprintf("%d/%d/%d/%s", d$n, d$width, d$sparse_nnz, d$scenario)
  grid <- if (mode %in% c("solve", "keep-solve")) {
    expand.grid(n = c(256, 512, 768, 1024, 1536, 2048),
                width = c(1, 128, 4096, 8192), sparse_nnz = 0,
                scenario = if (mode == "solve") c("solve", "solve-reuse") else "keep-solve",
                stringsAsFactors = FALSE)
  } else routing_grid(mode)
  measures <- c("Matrix_ms", "amatrix_ms", "speedup")
  required <- c(names(grid), "precision", "output", "result_device", "fallbacks",
                "relative_error", "repetitions", "wins", measures)
  read_run <- function(file) {
    d <- read.csv(file, stringsAsFactors = FALSE)
    if (!nrow(d) || !all(required %in% names(d)) || anyDuplicated(key(d)) ||
        !all(d$output %in% output) || !all(d$precision %in% c("strict", "fast")))
      stop("Missing fields, duplicate case or mixed modes in ", file)
    d$result_device[is.na(d$result_device)] <- "cpu"
    if (!all(nzchar(d$result_device)) || !isTRUE(all(d$fallbacks == 0)))
      stop("Unknown device or fallback in ", file)
    tol <- ifelse(d$result_device == "cpu" | d$precision == "strict", 1e-10, 1e-4)
    if (!isTRUE(all(is.finite(d$relative_error) & d$relative_error >= 0 & d$relative_error < tol)))
      stop("Invalid numerical result in ", file)
    if (!all(vapply(d[measures], function(x) all(is.finite(x) & x > 0), logical(1))) ||
        !isTRUE(all(d$repetitions == ifelse(d$n == 32, 101, 9) &
                    d$wins >= 0 & d$wins <= d$repetitions & d$wins == floor(d$wins) &
                    (d$speedup > 1) == (2 * d$wins > d$repetitions))))
      stop("Invalid timing or repetition count in ", file)
    d[required]
  }
  d <- do.call(rbind, lapply(files, read_run))
  groups <- split(d, key(d))
  if (!setequal(names(groups), key(grid)) || !all(vapply(groups, nrow, integer(1)) == 3L))
    stop("Incomplete routing grid. Supply three runs of each case")
  if (length(unique(d$precision)) != 1L) stop("Cannot combine different precision settings")
  summary <- do.call(rbind, lapply(groups, function(g) {
    if (length(unique(g$result_device)) != 1L) stop("Device changed between runs for ", key(g)[1L])
    data.frame(n = g$n[1L], width = g$width[1L], sparse_nnz = g$sparse_nnz[1L],
               scenario = g$scenario[1L], device = g$result_device[1L], output = output,
               as.list(vapply(g[measures], median, numeric(1))),
               wins = sum(g$wins), repetitions = sum(g$repetitions),
               fallbacks = sum(g$fallbacks), max_error = max(g$relative_error))
  }))
  summary[order(summary$n, summary$width, summary$scenario), ]
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  flags <- startsWith(args, "--")
  if (sum(flags) != sum(args == "--require-faster") || sum(!flags) < 2L)
    stop("Usage: summarize-matrix-routing.R [--require-faster] matrix|slot|named|keep|solve|keep-solve run1.csv ...")
  inputs <- args[!flags]
  results <- summarize_routes(inputs[-1L], inputs[1L])
  write.csv(results, row.names = FALSE)
  report <- function(g, label) {
    message(sprintf(paste("amatrix was faster than Matrix in %d/%d cases (%s).",
                          "Median %.3fx, minimum %.3fx. %d/%d repetitions won."),
                    sum(g$speedup > 1), nrow(g), label, median(g$speedup), min(g$speedup),
                    sum(g$wins), sum(g$repetitions)))
  }
  report(results, if (inputs[1L] == "matrix") "as.matrix" else inputs[1L])
  for (dev in unique(results$device)) report(results[results$device == dev, ], dev)
  slow <- results[results$speedup <= 1, ]
  if ("--require-faster" %in% args && nrow(slow))
    stop("Ties or losses in ", paste(sprintf("%s(%d x %d)", slow$scenario, slow$n, slow$width),
                                    collapse = ", "), call. = FALSE)
}
