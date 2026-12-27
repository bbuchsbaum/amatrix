# Run in a fresh R process with an installed amatrix:
# Rscript --vanilla -e 'source("tools/benchmark-matrix-routing.R")'
# Compare normal Matrix syntax with a single session-level GPU opt-in.
# Inputs are preconstructed on the host. Every result is read on the host
# inside the timed region, even when intermediate products stay on device.
# AMATRIX_ROUTE_AS_MATRIX=1 times as.matrix() for both packages, including
# expansion of any symmetric storage. Otherwise read their numeric slots.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

measure_route <- function(n, scenario, repetitions, width = n, sparse_nnz = 0L) {
  a <- if (sparse_nnz > 0L) {
    Matrix::rsparsematrix(n, n, nnz = sparse_nnz)
  } else Matrix(matrix(rnorm(n * n), n), sparse = FALSE)
  b <- Matrix(matrix(rnorm(n * width), n), sparse = FALSE)
  inputs <- with_amatrix(wrap = TRUE, code = {
    list(if (sparse_nnz > 0L) as_adgCMatrix(a) else Matrix(as.matrix(a), sparse = FALSE),
         Matrix(as.matrix(b), sparse = FALSE))
  })
  x <- inputs[[1L]]
  y <- inputs[[2L]]
  stopifnot(is(x, if (sparse_nnz > 0L) "adgCMatrix" else "adgeMatrix"), is(y, "adgeMatrix"))
  release <- function() {
    amatrix_release_resident(x)
    amatrix_release_resident(y)
  }
  on.exit(release(), add = TRUE)
  chain <- scenario == "chain"
  gram <- scenario == "gram"
  cold <- scenario %in% c("cold", "gram")
  full <- identical(Sys.getenv("AMATRIX_ROUTE_AS_MATRIX"), "1")
  plan_product <- function() {
    if (gram) amatrix_backend_plan(x, "crossprod") else amatrix_backend_plan(x, "matmul", y)
  }
  reference <- function() {
    z <- if (gram) crossprod(a) else a %*% b
    if (chain) z <- z %*% a
    list(result = z, data = if (full) as.matrix(z) else z@x)
  }
  run <- function() {
    z <- if (gram) crossprod(x) else x %*% y
    if (chain) z <- z %*% x
    # A raw slot may itself be lazy. Always pay for the final download.
    data <- if (full) {
      as.matrix(z)
    } else if (isTRUE(z@finalizer_env$host_view) || isTRUE(z@finalizer_env$host_deferred)) {
      amatrix_materialize_host(z)@x
    } else z@x
    list(result = z, data = data)
  }
  amatrix_fallback_log_reset()
  initial <- plan_product()
  # Matrix need only fill one triangle of a symmetric self-product.
  ref <- if (!full && gram) as.vector(as.matrix(reference()$result)) else reference()$data
  warm <- run()
  relative_error <- sqrt(sum((warm$data - ref)^2) / sum(ref^2))
  stopifnot(is.finite(relative_error), relative_error < 1e-4)
  device <- amatrix_residency_info(warm$result)$pinned_backend
  amatrix_release_resident(warm$result)
  if (cold) release()
  plan <- plan_product()
  native <- auto <- numeric(repetitions)
  for (i in seq_len(repetitions)) {
    if (i %% 2L) native[i] <- bench::bench_time(reference())[["real"]]
    auto[i] <- bench::bench_time(z <- run())[["real"]]
    if (!(i %% 2L)) native[i] <- bench::bench_time(reference())[["real"]]
    amatrix_release_resident(z$result)
    if (cold) release()
  }
  data.frame(n, width, scenario, precision = x@precision, first = initial$chosen,
             planned = plan$chosen, path = plan$chosen_path, result_device = device,
             fallbacks = nrow(amatrix_fallback_log()), relative_error,
             Matrix_ms = 1000 * median(native), amatrix_ms = 1000 * median(auto),
             speedup = median(native / auto), wins = sum(auto < native), repetitions, sparse_nnz,
             output = if (full) "matrix" else "slot")
}

benchmark_routing <- function() {
  message(R.version.string, " / ", R.version$platform, " / Matrix ",
          packageDescription("Matrix")$Version, " / BLAS ", extSoftVersion()[["BLAS"]])
  enabled <- amatrix_use_gpu()
  if (identical(enabled, FALSE)) message("Measuring CPU fallback only")
  set.seed(42)
  sizes <- as.integer(strsplit(Sys.getenv("AMATRIX_ROUTE_SIZES", "32,512,1536,2048"), ",")[[1]])
  # Supply AMATRIX_ROUTE_WIDTHS=1,8,64,256,512,1024 for cold rectangular
  # products as well as the standard square cases.
  widths <- as.integer(strsplit(Sys.getenv("AMATRIX_ROUTE_WIDTHS"), ",")[[1]])
  # For compressed-by-dense products use AMATRIX_ROUTE_SIZES=4096,
  # AMATRIX_ROUTE_SPARSE_NNZ=1000000 and AMATRIX_ROUTE_WIDTHS=1,16,64,256.
  sparse_nnz <- as.integer(Sys.getenv("AMATRIX_ROUTE_SPARSE_NNZ", "0"))
  stopifnot(all(sizes > 1L), all(widths > 0L), sparse_nnz >= 0L,
            all(sparse_nnz <= as.double(sizes)^2))
  if (sparse_nnz > 0L && !length(widths)) widths <- c(1L, 16L, 64L, 256L)
  results <- lapply(sizes, function(n) {
    message("Measuring ", n, " x ", n)
    if (sparse_nnz > 0L) {
      return(do.call(rbind, lapply(widths, function(w) {
        rbind(measure_route(n, "cold", 9L, w, sparse_nnz),
              measure_route(n, "reuse", 9L, w, sparse_nnz))
      })))
    }
    square <- lapply(c("cold", "reuse", "chain", "gram"), function(scenario) {
      measure_route(n, scenario, if (n < 512) 101L else 9L)
    })
    extra <- lapply(setdiff(widths, n), function(w) measure_route(n, "cold", 9L, w))
    do.call(rbind, c(square, extra))
  })
  write.csv(do.call(rbind, results), row.names = FALSE)
}
benchmark_routing()
