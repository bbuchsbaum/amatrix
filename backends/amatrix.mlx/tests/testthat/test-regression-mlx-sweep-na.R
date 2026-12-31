# Mote bd-01MB2Z6G1R776D2B9D1W3J5XVB. Fixed 3 x 2 and 1 x 2 matrices, no RNG.
# R 4.5.1 aarch64-apple-darwin20. Native fast MLX, resident and deferred.
test_that("sweeping a host or resident vector preserves NA and NaN on both axes", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix(c(NA_real_, NaN, 0, 2, NA_real_ + 0, NaN), 3L)
  a <- "sweep-x"
  s <- "sweep-stats"
  out <- "sweep-out"
  on.exit(for (k in c(a, s, out)) if (b$resident_has(k)) b$resident_drop(k), add = TRUE)
  for (axis in 1:2) {
    for (stats in list(c(2, 4, 8), c(NaN, NA_real_, 0), c(NA_real_ + 0, NaN, Inf))) {
      v <- stats[seq_len(dim(x)[axis])]
      b$resident_store(s, matrix(v))
      for (op in c("+", "-", "*", "/")) {
        want <- base::sweep(x, axis, v, op)
        b$resident_store(a, x)
        expect_identical(b$broadcast_ewise_resident(a, v, axis, op, out), want)
        b$broadcast_ewise_resident(a, v, axis, op, out, defer = TRUE)
        expect_identical(b$resident_materialize(out), want)
        expect_identical(b$broadcast_ewise_resident_key(a, s, axis, op, out), want)
        expect_identical(b$resident_materialize(a), x)
        b$broadcast_ewise_resident_inplace_key(a, s, axis, op)
        expect_identical(b$resident_materialize(a), want)
        expect_identical(b$resident_materialize(s), matrix(v))
      }
    }
  }
})

test_that("a bad broadcast cannot grow a one-row matrix or destroy its map", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix(c(NA_real_, 2), 1L)
  a <- "sweep-lhs"
  s <- "sweep-vector"
  on.exit(for (k in c(a, s)) if (b$resident_has(k)) b$resident_drop(k), add = TRUE)
  b$resident_store(a, x)
  b$resident_store(s, matrix(1:3))
  expect_error(b$broadcast_ewise_resident_inplace(a, 1:3, 1L, "+"), "length")
  expect_error(b$broadcast_ewise_resident_inplace_key(a, s, 1L, "-"), "length")
  expect_error(b$broadcast_ewise_resident(a, 1, 0L, "*", a), "margin")
  expect_error(b$broadcast_ewise_resident(a, 1, 1L, "?", a), "unsupported")
  expect_identical(b$resident_materialize(a), x)
})
