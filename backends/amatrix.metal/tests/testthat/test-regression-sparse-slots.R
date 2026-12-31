# Mote bd-01MAZMEJ909FPTHKHGEVP4XSWB. R 4.5.1 aarch64-apple-darwin20.
# No seed. Metal fast, cold and resident, 2x2 CSC and 2x1 dense.
# A final column pointer of zero silently discarded the one stored value.
test_that("Metal rejects inconsistent counts before replacing a sparse key", {
  key <- "check-sparse-slots"
  on.exit(amatrix_metal_sparse_resident_drop(key))
  store <- function(p, i = 1L, d = c(2L, 2L)) {
    .Call("amatrix_metal_sparse_store_bridge", key, 3, p, i, d,
          PACKAGE = "amatrix.metal")
  }
  expect_true(store(c(0L, 0L, 1L)))
  bad <- c(0L, 0L, 0L)
  h <- matrix(c(1, 2))
  expect_error(store(bad), "invalid sparse")
  expect_error(store(0:1), "invalid sparse")
  expect_error(store(0:2), "invalid sparse")
  expect_error(store(c(0L, -1L, 1L)), "invalid sparse")
  expect_error(store(c(0L, 0L, 1L), integer()), "invalid sparse")
  expect_error(store(c(0L, 0L, 1L), NA_integer_), "invalid sparse")
  expect_error(store(c(0L, 0L, 1L), 2L), "invalid sparse")
  expect_error(store(c(0L, 0L, 1L), d = c(-1L, 2L)), "invalid sparse")
  expect_error(.Call("amatrix_metal_spmm_bridge", 3, bad, 1L, c(2L, 2L), h, TRUE,
                     PACKAGE = "amatrix.metal"), "invalid sparse")
  expect_identical(.Call("amatrix_metal_spmm_resident_bridge", key, h, TRUE,
                         PACKAGE = "amatrix.metal"), matrix(c(0, 6)))
})

test_that("resident slots survive edits, GC, key replacement and lazy upload", {
  key <- "test-snapshot"
  on.exit(amatrix_metal_sparse_resident_drop(key))
  compute <- function(transpose) {
    .Call("amatrix_metal_spmm_resident_bridge", key, matrix(c(1, 2)), transpose,
          PACKAGE = "amatrix.metal")
  }
  local({
    p <- c(0L, 1L, 2L)
    i <- c(1L, 0L)
    x <- c(3, -2)
    .Call("amatrix_metal_sparse_store_bridge", key, x, p, i, c(2L, 2L),
          PACKAGE = "amatrix.metal")
    p[2L] <- 0L
    i[1L] <- 0L
    x[1L] <- -99
  })
  gc()
  expect_identical(compute(FALSE), matrix(c(-4, 3)))
  expect_identical(compute(TRUE), matrix(c(6, -2)))
  .Call("amatrix_metal_sparse_store_bridge", key, as.double(1:2), 0:2, 0:1,
        c(2L, 2L), PACKAGE = "amatrix.metal")
  gc()
  expect_identical(compute(TRUE), matrix(c(1, 4)))
  expect_identical(compute(FALSE), matrix(c(1, 4)))
})
