# Run in a fresh R process with an installed amatrix:
# Rscript --vanilla -e 'source("tools/benchmark-matrix-routing.R")'
# Add --check-auto to verify MLX and Metal in a clean Apple Silicon session
# without amatrix_use_gpu(precision = "fast"). It checks both drivers and exits before timing.
# Add --cold-widths to benchmark automatic selection around the MLX upload
# boundary. Repeat with AMATRIX_ROUTE_AS_MATRIX=1 for full host conversion.
# Compare normal Matrix syntax with a single session-level GPU opt-in.
# Inputs are preconstructed on the host. Every result is read on the host
# inside the timed region, even when intermediate products stay on device.
# AMATRIX_ROUTE_AS_MATRIX=1 times as.matrix() for both packages, including
# expansion of any symmetric storage. Otherwise read their numeric slots.
# AMATRIX_ROUTE_NAMED=1 includes a new with_amatrix() block, input wrapping
# and as.matrix() in every timing. Reuse across blocks is intentionally off.
# AMATRIX_ROUTE_KEEP_CLASSES=1 times a function defined in a single
# class-preserving block. Each call starts with ordinary Matrix inputs.
# AMATRIX_ROUTE_SOLVE=1 measures well-conditioned general systems, including
# one-column, narrow and wide matrices. Matrix can reuse its factors.
suppressPackageStartupMessages(library(amatrix))

# Plain results carry no backend metadata. Confirm the planned device
# actually ran during preflight, then restore the driver before timing.
check_matrix_route <- function(run, device, chain) {
  if (device == "cpu") return(run())
  backend <- get(".amatrix_get_backend", asNamespace("amatrix"))(device)
  calls <- 0L
  count <- function(fun) {
    force(fun)
    function(...) {
      calls <<- calls + 1L
      fun(...)
    }
  }
  methods <- c("matmul", "matmul_resident", "crossprod", "crossprod_resident",
               "solve", "solve_resident", "solve_host_resident",
               "spmm", "spmm_resident", "spmm_resident_key")
  for (method in intersect(methods, names(backend)))
    if (is.function(backend[[method]])) backend[[method]] <- count(backend[[method]])
  ans <- amatrix_with_test_backend(run(), backend = backend, name = device)
  stopifnot(calls >= 1L + chain)
  ans
}

measure_route <- function(n, scenario, repetitions, width = n, sparse_nnz = 0L) {
  is_solve <- scenario %in% c("solve", "solve-reuse")
  a <- if (is_solve) {
    m <- matrix(rnorm(n * n, sd = 0.08 / sqrt(n)), n) + diag(n)
    m[1L, ] <- -m[1L, ]
    Matrix(m, sparse = FALSE)
  } else if (sparse_nnz > 0L) {
    Matrix::rsparsematrix(n, n, nnz = sparse_nnz)
  } else Matrix(matrix(rnorm(n * n), n), sparse = FALSE)
  b <- Matrix(matrix(rnorm(n * width), n), sparse = FALSE)
  inputs <- with_amatrix(wrap = c("a", "b"), code = list(a, b))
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
  cold <- scenario %in% c("cold", "gram", "solve")
  named <- identical(Sys.getenv("AMATRIX_ROUTE_NAMED"), "1")
  keep <- identical(Sys.getenv("AMATRIX_ROUTE_KEEP_CLASSES"), "1")
  full <- is_solve || named || keep || identical(Sys.getenv("AMATRIX_ROUTE_AS_MATRIX"), "1")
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
  release_result <- function(z) amatrix_release_resident(z$result)
  if (is_solve) {
    stopifnot(!named, sparse_nnz == 0L)
    plan_product <- function() amatrix_backend_plan(x, "solve", y)
    reference <- function() {
      z <- solve(a, b)
      list(result = z, data = as.matrix(z))
    }
    run <- function() {
      z <- solve(x, y)
      list(result = z, data = as.matrix(z))
    }
  }
  if (named) {
    stopifnot(scenario != "reuse")
    input_names <- if (gram) "a" else c("a", "b")
    run <- function() with_amatrix(wrap = input_names, code = {
      z <- if (gram) crossprod(a) else a %*% b
      if (chain) z <- z %*% a
      list(result = z, data = as.matrix(z), left = a, right = if (!gram) b)
    })
    release_result <- function(z) {
      amatrix_release_resident(z$result)
      amatrix_release_resident(z$left)
      if (!gram) amatrix_release_resident(z$right)
    }
  }
  if (keep) {
    stopifnot(!named, !scenario %in% c("reuse", "solve-reuse"))
    run <- with_amatrix(keep_classes = TRUE, code = function() {
      z <- if (is_solve) solve(a, b) else if (gram) crossprod(a) else a %*% b
      if (chain) z <- z %*% a
      list(result = z, data = as.matrix(z))
    })
  }
  amatrix_fallback_log_reset()
  initial <- plan_product()
  # Matrix need only fill one triangle of a symmetric self-product.
  ref <- if (!full && gram) as.vector(as.matrix(reference()$result)) else reference()$data
  warm <- if (keep) check_matrix_route(run, initial$chosen, chain) else run()
  if (keep) stopifnot(identical(class(warm$result), class(reference()$result)))
  relative_error <- sqrt(sum((warm$data - ref)^2) / sum(ref^2))
  device <- if (keep) initial$chosen else amatrix_residency_info(warm$result)$pinned_backend
  tolerance <- if (is.na(device) || device == "cpu") 1e-10 else 1e-4
  stopifnot(is.finite(relative_error), relative_error < tolerance,
            identical(dim(warm$data), dim(ref)), identical(dimnames(warm$data), dimnames(ref)))
  release_result(warm)
  if (cold) release()
  plan <- plan_product()
  native <- auto <- numeric(repetitions)
  for (i in seq_len(repetitions)) {
    if (i %% 2L) native[i] <- bench::bench_time(reference())[["real"]]
    auto[i] <- bench::bench_time(z <- run())[["real"]]
    if (!(i %% 2L)) native[i] <- bench::bench_time(reference())[["real"]]
    release_result(z)
    if (cold) release()
  }
  if (named) scenario <- paste0("named-", scenario)
  if (keep) scenario <- paste0("keep-", scenario)
  data.frame(n, width, scenario, precision = x@precision, first = initial$chosen,
             planned = plan$chosen, path = plan$chosen_path, result_device = device,
             fallbacks = nrow(amatrix_fallback_log()), relative_error,
             Matrix_ms = 1000 * median(native), amatrix_ms = 1000 * median(auto),
             speedup = median(native / auto), wins = sum(auto < native), repetitions, sparse_nnz,
             output = if (full) "matrix" else "slot")
}

# Check automatic discovery separately from the session-wide opt-in used
# for timing. The first products run before any driver is instrumented.
check_automatic_gpu <- function() {
  flags <- c("AMATRIX_MLX_PROBE_GPU", "AMATRIX_METAL_PROBE_GPU")
  if (any(nzchar(Sys.getenv(flags))) || amatrix_default_precision() != "strict" ||
      amatrix_default_policy() != "auto")
    stop("Start a fresh R process with the MLX and Metal probe variables unset")
  pkgs <- c("amatrix.mlx", "amatrix.metal")
  if (!all(vapply(pkgs, function(p) nzchar(system.file(package = p)), logical(1))))
    stop("This check requires both amatrix.mlx and amatrix.metal on Apple Silicon")

  set.seed(752336)
  S <- Matrix::rsparsematrix(4096L, 4096L, nnz = 1000000L)
  X <- new("dgeMatrix", x = rnorm(4096 * 128), Dim = c(4096L, 128L))
  A <- new("dgeMatrix", x = rnorm(1536^2), Dim = c(1536L, 1536L))
  refs <- list(S %*% X, A %*% A)
  multiply <- with_amatrix(keep_classes = TRUE, precision = "fast",
                           code = function(x, y) x %*% y)
  first <- list(multiply(S, X), multiply(A, A))
  wrapped <- with_amatrix(wrap = c("S", "X", "A"), precision = "fast",
                          code = list(S %*% X, A %*% A))
  devices <- vapply(wrapped, function(x) {
    device <- amatrix_residency_info(x)$pinned_backend
    if (length(device) == 1L) device else "host"
  }, character(1))
  if (!identical(unname(devices), c("metal", "mlx")))
    stop("Expected Metal and MLX. Observed ", paste(devices, collapse = " and "))
  traced <- list(check_matrix_route(function() multiply(S, X), "metal", FALSE),
                 check_matrix_route(function() multiply(A, A), "mlx", FALSE))
  check <- function(x, ref) {
    stopifnot(identical(class(x), class(ref)), validObject(x),
              identical(dim(x), dim(ref)), identical(dimnames(x), dimnames(ref)))
    error <- sqrt(sum((x@x - ref@x)^2) / sum(ref@x^2))
    stopifnot(is.finite(error), error < 1e-4)
    error
  }
  hosts <- lapply(wrapped, amatrix_materialize_host)
  result <- data.frame(operation = c("sparse_dense", "dense_dense"), device = devices,
                       first_error = unlist(Map(check, first, refs)),
                       traced_error = unlist(Map(check, traced, refs)),
                       wrapped_error = unlist(Map(check, hosts, refs)))
  stopifnot(!nrow(amatrix_fallback_log()), amatrix_default_precision() == "strict",
            amatrix_default_policy() == "auto")
  write.csv(result, row.names = FALSE)
}

benchmark_routing <- function() {
  if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")
  message(R.version.string, " / ", R.version$platform, " / Matrix ",
          packageDescription("Matrix")$Version, " / BLAS ", extSoftVersion()[["BLAS"]])
  enabled <- amatrix_use_gpu(precision = "fast")
  if (identical(enabled, FALSE)) message("Measuring CPU fallback only")
  if ("--cold-widths" %in% commandArgs(trailingOnly = TRUE)) {
    # Compare installations in separate processes using the same inputs.
    # Include narrower controls, incomplete tiles and sizes between the
    # shapes used to estimate the crossover. Never force the device.
    set.seed(as.integer(Sys.getenv("AMATRIX_ROUTE_SEED", "79234")))
    widths <- list(
      `1408` = c(384, 416), `1536` = c(192, 288, 320, 352, 384, 416, 417, 480),
      `1600` = c(320, 352, 416), `1664` = c(320, 352), `1728` = c(256, 288, 352),
      `1792` = c(256, 288, 352), `1856` = c(256, 288), `1920` = c(224, 288),
      `1984` = c(192, 224, 288), `2048` = c(128, 192, 224), `2112` = c(192, 224),
      `2176` = 224, `2560` = 160, `2880` = 160, `2944` = 160, `3072` = 160,
      `3200` = 160, `3456` = 160, `3584` = 160, `3712` = 160, `4096` = c(128, 160)
    )
    shapes <- data.frame(n = rep(as.integer(names(widths)), lengths(widths)),
                         w = as.integer(unlist(widths)))
    results <- lapply(sample.int(nrow(shapes)), function(i)
      measure_route(shapes$n[i], "cold", 11L, shapes$w[i]))
    write.csv(do.call(rbind, results), row.names = FALSE)
    return(invisible(NULL))
  }
  set.seed(42)
  sizes <- as.integer(strsplit(Sys.getenv("AMATRIX_ROUTE_SIZES", "32,512,1536,2048"), ",")[[1]])
  # Supply AMATRIX_ROUTE_WIDTHS=1,8,64,256,512,1024 for cold rectangular
  # products as well as the standard square cases.
  widths <- as.integer(strsplit(Sys.getenv("AMATRIX_ROUTE_WIDTHS"), ",")[[1]])
  # For compressed-by-dense products use AMATRIX_ROUTE_SIZES=4096,
  # AMATRIX_ROUTE_SPARSE_NNZ=1000000 and AMATRIX_ROUTE_WIDTHS=1,16,64,256.
  sparse_nnz <- as.integer(Sys.getenv("AMATRIX_ROUTE_SPARSE_NNZ", "0"))
  systems <- identical(Sys.getenv("AMATRIX_ROUTE_SOLVE"), "1")
  keep <- identical(Sys.getenv("AMATRIX_ROUTE_KEEP_CLASSES"), "1")
  if (systems) {
    if (!nzchar(Sys.getenv("AMATRIX_ROUTE_SIZES"))) sizes <- c(256L, 512L, 768L, 1024L, 1536L, 2048L)
    if (!length(widths)) widths <- c(1L, 128L, 4096L, 8192L)
  }
  scenarios <- c("cold", "reuse", "chain", "gram")
  if (any(Sys.getenv(c("AMATRIX_ROUTE_NAMED", "AMATRIX_ROUTE_KEEP_CLASSES")) == "1"))
    scenarios <- setdiff(scenarios, "reuse")
  stopifnot(all(sizes > 1L), all(widths > 0L), sparse_nnz >= 0L,
            all(sparse_nnz <= as.double(sizes)^2))
  if (sparse_nnz > 0L && !length(widths)) widths <- c(1L, 16L, 64L, 256L)
  results <- lapply(sizes, function(n) {
    message("Measuring ", n, " x ", n)
    if (systems) {
      return(do.call(rbind, lapply(widths, function(w) {
        if (keep) return(measure_route(n, "solve", 9L, w))
        rbind(measure_route(n, "solve", 9L, w), measure_route(n, "solve-reuse", 9L, w))
      })))
    }
    if (sparse_nnz > 0L) {
      return(do.call(rbind, lapply(widths, function(w) {
        do.call(rbind, lapply(intersect(scenarios, c("cold", "reuse")), function(s) {
          measure_route(n, s, 9L, w, sparse_nnz)
        }))
      })))
    }
    square <- lapply(scenarios, function(scenario) {
      measure_route(n, scenario, if (n < 512) 101L else 9L)
    })
    extra <- lapply(setdiff(widths, n), function(w) measure_route(n, "cold", 9L, w))
    do.call(rbind, c(square, extra))
  })
  write.csv(do.call(rbind, results), row.names = FALSE)
}
if ("--check-auto" %in% commandArgs(trailingOnly = TRUE)) {
  check_automatic_gpu()
} else {
  benchmark_routing()
}
