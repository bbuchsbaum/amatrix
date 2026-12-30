# Mote bd-01MB2T3P444H783XM4QGNN0RH6. R 4.5.1 aarch64-apple-darwin20.
# Native MLX, fast, resident. Deterministic 3 x 5, 3 x 23 and 1024 x 1024, no RNG.
test_that("NA positions follow unmodified MLX views and their transposes", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  skip_if_not_installed("Matrix")
  b <- amatrix_mlx_backend()
  keys <- c("na-original", "na-transposed", "na-copy")
  on.exit(for (key in keys) b$resident_drop(key), add = TRUE)
  m <- matrix(c(NA_real_, 1, NaN, 2, Inf, -Inf, NaN, NA_real_ + 0,
                NA_real_, 4, 5, 6, 0, NA_real_, NaN), 3L)
  b$resident_store(keys[1L], m)
  b$transpose_resident(keys[1L], keys[2L])
  a <- b$resident_view(keys[1L], dim(m))
  v <- b$resident_view(keys[2L], rev(dim(m)))
  x <- methods::new("dgeMatrix", Dim = dim(m), x = a)
  b$resident_store(keys[3L], x)
  b$resident_drop(keys[1L])
  b$resident_store(keys[2L], matrix(1, 5L, 3L))
  gc()
  expect_identical(b$resident_materialize(keys[3L]), m)
  expect_identical(as.vector(v), as.vector(t(m)))
  expect_identical(unserialize(serialize(a, NULL)), as.vector(m))
  expect_identical(b$resident_materialize(keys[2L]), matrix(1, 5L, 3L))
  b$ewise_resident(keys[2L], 2, "+", keys[3L], defer = TRUE)
  expect_identical(b$resident_materialize(keys[3L]), matrix(3, 5L, 3L))
})

test_that("parallel input stripes distinguish NA and NaN at their boundaries", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  key <- "na-large"
  on.exit(b$resident_drop(key), add = TRUE)
  m <- matrix(1, 1024L, 1024L)
  ends <- (1:8) * (length(m) / 8L)
  m[ends - 1L] <- NaN
  m[ends] <- NA_real_
  b$resident_store(key, m)
  expect_identical(b$resident_materialize(key), m)
  m[ends] <- NaN
  b$resident_store(key, m)
  expect_identical(b$resident_materialize(key), m)
})

test_that("nonstandard NaN payloads follow R through vector blocks and tails", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  key <- "na-payload"
  on.exit(b$resident_drop(key), add = TRUE)
  payload <- function(value, index, byte) {
    raw <- writeBin(value, raw(), size = 8L, endian = "little")
    raw[index] <- as.raw(byte)
    readBin(raw, "double", n = 1L, size = 8L, endian = "little")
  }
  values <- c(payload(NaN, 1L, 136L), payload(NA_real_, 6L, 8L),
              -NA_real_, NA_real_ + 0, -NaN)
  m <- matrix(1, 3L, 23L)
  m[1:5] <- m[65:69] <- values
  b$resident_store(key, m)
  expect_identical(b$resident_materialize(key), m)
  b$transpose_resident(key, key)
  expect_identical(b$resident_materialize(key), t(m))
})
