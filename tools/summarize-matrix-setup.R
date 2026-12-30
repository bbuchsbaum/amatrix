#!/usr/bin/env Rscript
# Summarize independent repetitions of one setup or reduction benchmark.
# For example, Rscript tools/summarize-matrix-setup.R --single run{1,2,3}.csv
summarize_setup <- function(files, suite, rounds = 7L, single_pass = FALSE) {
  reductions <- c("sum", "prod", "min", "max", "range", "mean")
  grids <- list(
    scalars = list(n = c(2L, 4L, 16L, 32L, 64L),
                   op = c(reductions, paste0(reductions, ".na.rm"), "anyNA", "nnzero",
                          "is.na", "is.nan", "is.finite", "is.infinite", "as.integer",
                          "as.logical", "rep")),
    single = list(n = c(1L, 4L, 16L, 32L),
                  op = c("product", "gram", "tgram", "rows", "cols", "row_means", "col_means")),
    grouped = list(n = c(1L, 4L, 16L, 32L),
                   op = c("sums", "margins", "summary", "products", "product_means", "qr")),
    blocks = list(n = c(1L, 4L, 16L), count = c(1L, 2L, 4L, 8L, 16L, 32L)),
    margins = list(n = c(1L, 4L, 16L, 32L), op = c("rowSums", "colSums", "rowMeans", "colMeans"),
                   series = c("1", "2", "8", "32", "repeated"))
  )
  if (!suite %in% names(grids)) stop("Choose single, grouped, blocks, margins or scalars")
  if (!length(files) || anyDuplicated(normalizePath(files, mustWork = TRUE)))
    stop("Supply each paired file exactly once")
  if (!is.finite(rounds) || rounds < 1 || rounds != floor(rounds))
    stop("The number of rounds must be a positive integer")
  grid <- grids[[suite]]
  if (single_pass) {
    if (!suite %in% c("margins", "scalars")) stop("--single-pass requires --margins or --scalars")
    grid$series <- "single-pass"
  }
  by <- names(grid)
  grid$round <- seq_len(rounds)
  metrics <- c("Matrix_us", "amatrix_us", "speedup")
  variant <- if (suite == "margins") c("storage", "na_rm", "scope")
  if (suite == "single") variant <- "settings"
  read_run <- function(i) {
    path <- files[i]
    d <- read.csv(path, stringsAsFactors = FALSE)
    if (!all(c(names(grid), metrics) %in% names(d)) ||
        nrow(d) != prod(lengths(grid)) || anyDuplicated(d[names(grid)]) ||
        !all(vapply(names(grid), function(k) all(d[[k]] %in% grid[[k]]), logical(1))))
      stop("Incomplete or duplicated grid in ", path)
    if (!all(vapply(d[metrics], function(x) is.numeric(x) && all(is.finite(x) & x > 0), logical(1))))
      stop("Invalid timing in ", path)
    ratio <- d$Matrix_us / d$amatrix_us
    if (!all(is.finite(ratio)) || !isTRUE(all.equal(d$speedup, ratio, tolerance = 1e-10)))
      stop("Invalid paired speedup in ", path)
    d$speedup <- ratio
    if (suite == "margins" && !"preferred" %in% names(d)) stop("Missing device in ", path)
    if (suite == "scalars") {
      expected <- if (single_pass) 257L else ifelse(startsWith(d$op, "is."), 48L, 512L)
      if (!all(c("enabled", "calls") %in% names(d)) || anyNA(d$calls) ||
          any(d$calls != expected) || (!single_pass && "series" %in% names(d) &&
                                      !all(d$series %in% "repeated")))
        stop("Invalid scalar batch settings in ", path)
    }
    d$device <- if (suite == "margins") d$preferred else if ("enabled" %in% names(d)) d$enabled else "cpu"
    if (anyNA(d$device) || !is.character(d$device) || any(!nzchar(d$device)))
      stop("Invalid device in ", path)
    if ("prepared" %in% names(d)) stop("Prepared functions exclude setup in ", path)
    if (suite == "single") {
      if (!"settings" %in% names(d)) d$settings <- "default"
      if (!all(d$settings %in% c("default", "literal"))) stop("Invalid block settings in ", path)
    }
    if (suite == "margins") {
      # Before these fields were recorded, the only inputs were dense
      # with no explicit removal. Never pool them with another workload.
      if (!any(variant %in% names(d))) {
        d$storage <- "dense"
        d$na_rm <- FALSE
      }
      # All files without a scope field used direct S4 methods.
      if (!"scope" %in% names(d)) d$scope <- "s4"
      if (!all(variant %in% names(d)) || !all(d$scope %in% c("s4", "scoped", "matrix")) ||
          !all(d$storage %in% c("dense", "sparse")) ||
          !is.logical(d$na_rm) || anyNA(d$na_rm)) stop("Invalid reduction settings in ", path)
    }
    d$process <- i
    d[c(by, "device", variant, "process", metrics)]
  }
  runs <- do.call(rbind, lapply(seq_along(files), read_run))
  if (length(unique(runs$device)) != 1L) stop("Cannot combine different devices")
  if (length(variant) && nrow(unique(runs[variant])) != 1L)
    stop(if (suite == "single") "Cannot combine different block settings" else
      "Cannot combine different reduction settings")
  rows <- lapply(split(runs, runs[by], drop = TRUE), function(g) {
    process_speedup <- tapply(g$speedup, g$process, median)
    data.frame(g[1L, c(by, "device", variant)],
               as.list(vapply(g[metrics], median, numeric(1))),
               wins = sum(g$speedup > 1), rounds = nrow(g),
               process_wins = sum(process_speedup > 1), processes = length(files),
               minimum_process_speedup = min(process_speedup),
               maximum_process_speedup = max(process_speedup))
  })
  d <- do.call(rbind, rows)
  d[do.call(order, d[by]), ]
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  flags <- startsWith(args, "--")
  suite <- args[flags & !args %in% c("--require-faster", "--require-every-process", "--single-pass")]
  if (length(suite) != 1L || !suite %in% paste0("--", c("single", "grouped", "blocks", "margins", "scalars")) || all(flags))
    stop("Usage: summarize-matrix-setup.R --single|--grouped|--blocks|--margins|--scalars [--single-pass] [--require-faster] [--require-every-process] run1.csv [run2.csv ...]")
  rounds <- if (suite %in% c("--margins", "--scalars")) as.numeric(Sys.getenv("AMATRIX_BENCH_ROUNDS", "7")) else 7L
  d <- summarize_setup(args[!flags], substring(suite, 3), rounds, "--single-pass" %in% args)
  write.csv(d, row.names = FALSE)
  message(sprintf(paste("amatrix was faster than Matrix in %d/%d cases (%s, %s).",
                        "Median %.3fx, minimum %.3fx. %d/%d rounds won."),
                  sum(d$speedup > 1), nrow(d), suite, d$device[1], median(d$speedup),
                  min(d$speedup), sum(d$wins), sum(d$rounds)))
  stable <- d$process_wins == d$processes
  if (d$processes[1] > 1L)
    message(sprintf("%d/%d cases won in all %d processes.", sum(stable), nrow(d), d$processes[1]))
  if ("--require-every-process" %in% args && !all(stable))
    stop("A process tied or lost in the reported grid", call. = FALSE)
  if ("--require-faster" %in% args && any(d$speedup <= 1))
    stop("Ties or losses in the reported grid", call. = FALSE)
}
