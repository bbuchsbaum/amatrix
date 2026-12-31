# Mote bd-01MAWG2HSCKCDZT84EJHZSBZQH. R 4.5.1 aarch64-apple-darwin20.
# CPU double, cold 64x64 sequence, no seed. A second view of an already
# written matrix borrowed the private buffer without keeping its owner.
test_that("a writable host matrix never lends out its private storage", {
  x <- adgeMatrix(matrix(seq_len(64L * 64L), 64L), mode = "exact")
  y <- as.matrix(x)
  y[1L] <- 100
  z <- .Call(am_host_matrix, y, dim(y), list(NULL, NULL))
  y[1L] <- 200
  expect_identical(z[1L], 100)
  z[2L] <- 300
  expect_identical(y[2L], 2)
  expect_identical(x@x[1:2], c(1, 2))
})
