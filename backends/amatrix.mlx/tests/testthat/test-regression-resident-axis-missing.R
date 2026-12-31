# Mote bd-01MB2CK56ZW579A3HPQ6Z1WQSN. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No RNG. MLX fast float32, resident 3 x 4 dense matrix.
test_that("resident reduction keys honor na.rm and reject invalid dimensions", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix(c(NA, NaN, NA, NA, 2, -1, NA, 0, 4, NaN, 5, -2), 3L)
  key <- "missing-axis-input"
  out <- "missing-axis-result"
  b$resident_store(key, x)
  on.exit({
    b$resident_drop(key)
    if (b$resident_has(out)) b$resident_drop(out)
  }, add = TRUE)
  for (op in c("rowSums", "colSums")) {
    reduce <- b[[paste0(op, "_resident_key")]]
    ref <- get(op, baseenv())(x, na.rm = TRUE)
    reduce(key, out, na.rm = TRUE)
    expect_equal(b$resident_materialize(out), matrix(ref, ncol = 1L))
    expect_error(reduce(key, out, na.rm = NA), "na.rm")
    expect_equal(b$resident_materialize(out), matrix(ref, ncol = 1L))
    b$resident_drop(out)
    expect_error(reduce(key, out, dims = 2L), "dims")
    expect_false(b$resident_has(out))
  }
})

test_that("cold and resident MLX sums remove missing values and keep infinities", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix(c(NA, NaN, 3, Inf, NA, -Inf, 2, NaN, 5, 4, NA, 6), 3L)
  key <- "axis-nonfinite"
  b$resident_store(key, x)
  on.exit(b$resident_drop(key), add = TRUE)
  b$transpose_resident(key, "axis-nonfinite-t")
  on.exit(b$resident_drop("axis-nonfinite-t"), add = TRUE)
  for (op in c("rowSums", "colSums")) {
    ref <- get(op, baseenv())
    reduce <- b[[paste0(op, "_resident")]]
    expect_identical(b[[op]](x, na.rm = TRUE), ref(x, na.rm = TRUE))
    expect_identical(reduce(key, na.rm = TRUE), ref(x, na.rm = TRUE))
    expect_identical(reduce("axis-nonfinite-t", na.rm = TRUE), ref(t(x), na.rm = TRUE))
    expect_error(reduce(key, na.rm = NA), "na.rm")
  }
})

test_that("removing missing values on MLX avoids downloading the resident input", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  skip_if_not(capabilities("profmem"), "R memory profiling unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix(rep(c(NA_real_, 1, NaN, -3, 8), 257L * 53L), 257L)
  key <- "axis-memory"
  b$resident_store(key, x)
  on.exit(b$resident_drop(key), add = TRUE)
  for (op in c("rowSums", "colSums")) {
    reduce <- b[[paste0(op, "_resident")]]
    ref <- get(op, baseenv())(x, na.rm = TRUE)
    expect_identical(reduce(key, na.rm = TRUE), ref)
    path <- tempfile()
    utils::Rprofmem(path, threshold = 4L * length(x))
    got <- tryCatch(reduce(key, na.rm = TRUE), finally = utils::Rprofmem(NULL))
    expect_identical(got, ref)
    expect_false(any(grepl("^[0-9]+ ", readLines(path, warn = FALSE))))
  }
})
