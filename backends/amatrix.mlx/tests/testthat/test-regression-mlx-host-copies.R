# Mote bd-01MAW3ETR2T2FFTD2PCMGEYP4M
# Deterministic, 3 x 5 transpose and 257 x 257 products, no random seed.
# MLX, fast float32, resident. R 4.5.1 on aarch64-apple-darwin20.
test_that("materializing a resident transpose follows its array strides", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix(as.double(1:15), 3L, 5L)
  b$resident_store("stride-x", x)
  on.exit(b$resident_drop("stride-x"), add = TRUE)
  b$transpose_resident("stride-x", "stride-t")
  on.exit(b$resident_drop("stride-t"), add = TRUE)
  expect_equal(b$resident_materialize("stride-t"), t(x))
})

test_that("deferred MLX operations do not allocate and discard the R output", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  skip_if_not(capabilities("profmem"), "R memory profiling unavailable")
  b <- amatrix_mlx_backend()
  n <- 257L
  x <- diag(seq_len(n) / 256)
  x[1L, n] <- 1
  b$resident_store("copy-x", x)
  on.exit(b$resident_drop("copy-x"), add = TRUE)
  on.exit(b$resident_drop("copy-out"), add = TRUE)
  profile <- function(f) {
    log <- tempfile()
    on.exit(unlink(log))
    utils::Rprofmem(log, threshold = 8 * n * n - 1L)
    value <- tryCatch(f(), finally = utils::Rprofmem(NULL))
    expect_null(value)
    # Ignore new-page markers and allocations outside the bridge.
    lines <- readLines(log, warn = FALSE)
    lines[grepl("^[0-9]+ ", lines)]
  }
  operations <- list(
    matmul = function() b$matmul_resident("copy-x", "copy-x", "copy-out", defer = TRUE),
    gram = function() b$crossprod_resident("copy-x", NULL, "copy-out", defer = TRUE),
    gram_t = function() b$tcrossprod_resident("copy-x", NULL, "copy-out", defer = TRUE),
    ewise = function() b$ewise_resident("copy-x", 2, "*", "copy-out", defer = TRUE),
    broadcast = function() b$broadcast_ewise_resident("copy-x", rep(1, n), 1L, "+", "copy-out", defer = TRUE)
  )
  expected <- list(x %*% x, crossprod(x), tcrossprod(x), x * 2, x + 1)
  for (i in seq_along(operations)) {
    f <- operations[[i]]
    f() # exclude initialization from the allocation check
    allocations <- profile(f)
    expect_length(allocations, 0L)
    expect_equal(b$resident_materialize("copy-out"), expected[[i]], tolerance = 1e-4)
  }
})

test_that("materializing a 1-D MLX reduction reads only its single dimension", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix(as.double(1:15), 3L, 5L)
  b$resident_store("axis-x", x)
  on.exit(b$resident_drop("axis-x"), add = TRUE)
  b$rowSums_resident_key("axis-x", "axis-v")
  on.exit(b$resident_drop("axis-v"), add = TRUE)
  expect_equal(b$resident_materialize("axis-v"), matrix(rowSums(x), ncol = 1L))
})
