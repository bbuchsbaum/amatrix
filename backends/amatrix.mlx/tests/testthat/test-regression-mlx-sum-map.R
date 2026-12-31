# Mote bd-01MB2ZTMKDS7H6JTVC6SBS2NJD. Fixed 4 x 3 matrix, no RNG.
# R 4.5.1 aarch64-apple-darwin20. Native fast MLX, cold and resident.
test_that("MLX sums retain missing values through transposes and resident keys", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  keys <- c("sum-source", "sum-transpose", "sum-result", "sum-sweep")
  on.exit(for (k in keys) if (b$resident_has(k)) b$resident_drop(k), add = TRUE)
  x <- matrix(c(NA_real_, NaN, Inf, 1, 0, NA_real_ + 0, -Inf, 3, 2, NaN, Inf, 4), 4L)
  b$resident_store(keys[1L], x)
  b$transpose_resident(keys[1L], keys[2L])
  for (i in 1:2) {
    m <- if (i == 1L) x else t(x)
    for (axis in 1:2) {
      name <- c("rowSums", "colSums")[axis]
      for (omit in c(TRUE, FALSE)) {
        want <- get(name, baseenv())(m, na.rm = omit)
        expect_identical(b[[name]](m, na.rm = omit), want)
        expect_identical(b[[paste0(name, "_resident")]](keys[i], na.rm = omit), want)
        b[[paste0(name, "_resident_key")]](keys[i], keys[3L], na.rm = omit)
        expect_identical(b$resident_materialize(keys[3L]), matrix(want))
        ans <- b$broadcast_ewise_resident_key(keys[i], keys[3L], axis, "+", keys[4L])
        expect_identical(ans, base::sweep(m, axis, want, "+"))
      }
    }
  }
  b$rowSums_resident_key(keys[1L], keys[1L])
  expect_identical(b$resident_materialize(keys[1L]), matrix(base::rowSums(x)))
})

test_that("replacing an MLX array retires both projected missing maps", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  k <- "projection"
  on.exit(b$resident_drop(k), add = TRUE)
  x <- matrix(as.double(1:12), 4L)
  x[2L, 1L] <- NA_real_
  for (m in list(x, t(x), x[4:1, 3:1], matrix(as.double(1:12), 4L))) {
    b$resident_store(k, m)
    for (omit in c(FALSE, TRUE, FALSE)) {
      expect_identical(b$rowSums_resident(k, omit), base::rowSums(m, omit))
      expect_identical(b$colSums_resident(k, omit), base::colSums(m, omit))
    }
  }
  b$broadcast_ewise_resident_inplace(k, c(NA_real_, 2, 1), 2L, "+")
  want <- base::sweep(m, 2L, c(NA_real_, 2, 1), "+")
  expect_identical(b$rowSums_resident(k), base::rowSums(want))
  expect_identical(b$colSums_resident(k), base::colSums(want))
})
