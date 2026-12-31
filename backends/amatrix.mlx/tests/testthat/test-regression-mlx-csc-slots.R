# Mote bd-01MB34EVJXNDRGFA79KH7TAA4N. Fixed 2 x 3 CSC times 3 x 1, no RNG.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. MLX fast, cold and resident.
# An extra index was accepted even though it had no corresponding value.
test_that("the cold MLX product rejects mismatched CSC slots", {
  skip_if_not_installed("Matrix")
  x <- methods::new("dgCMatrix", Dim = c(2L, 3L), p = c(0L, 1L, 1L, 2L),
                    i = c(0L, 1L), x = c(1, 3))
  x@i <- c(x@i, 0L)
  expect_error(amatrix_mlx_spmm(x, matrix(c(1, 2, 3))), "CSC")
})

test_that("a rejected CSC replacement leaves the previous resident data intact", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  driver <- amatrix_mlx_backend()
  key <- tempfile("sparse")
  on.exit(driver$sparse_resident_drop(key), add = TRUE)
  x <- methods::new("dgCMatrix", Dim = c(2L, 3L), p = c(0L, 1L, 1L, 2L),
                    i = c(0L, 1L), x = c(1, 3))
  driver$sparse_resident_store(key, x)
  x@x[1L] <- -1
  x@i <- c(x@i, 0L)
  expect_error(driver$sparse_resident_store(key, x), "CSC")
  expect_equal(driver$spmm_resident(key, matrix(c(2, 5, -1))), matrix(c(2, -3)))
})

test_that("the MLX driver validates offsets and indices before using them", {
  skip_if_not_installed("Matrix")
  b <- amatrix_mlx_backend()
  x <- methods::new("dgCMatrix", Dim = c(2L, 3L), p = c(0L, 2L, 2L, 2L),
                    i = c(0L, 1L), x = c(1, 3))
  key <- tempfile("invalid")
  on.exit(b$sparse_resident_drop(key), add = TRUE)
  reject <- function(bad) {
    expect_error(amatrix_mlx_spmm(bad, matrix(1, 3L, 2L)), "CSC")
    expect_error(b$sparse_resident_store(key, bad), "CSC")
    expect_false(b$sparse_resident_has(key))
  }
  for (p in list(c(0L, 2L), c(1L, 2L, 2L, 2L), c(0L, 1L, 1L, 1L),
                 c(0L, 2L, 1L, 2L), c(0L, 3L, 2L, 2L), c(0L, NA_integer_, 2L, 2L))) {
    y <- x
    y@p <- p
    reject(y)
  }
  for (i in list(0L, c(0L, 2L), c(1L, 0L), c(0L, 0L), c(-1L, 1L), c(0L, NA_integer_))) {
    y <- x
    y@i <- i
    reject(y)
  }
})
