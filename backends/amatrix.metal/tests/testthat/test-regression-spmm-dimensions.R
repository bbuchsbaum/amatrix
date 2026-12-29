# Mote bd-01MAZJEDGSMQTH60KVQHD110KM. No RNG. 3x2 CSC and 4x2 dense.
# Metal float32, cold and resident sparse inputs, both orientations.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
test_that("Metal checks the host RHS before submitting a sparse product", {
  s <- Matrix::sparseMatrix(i = 1:3, j = c(2, 1, 2), x = c(3, 1, 4))
  h <- matrix(1:8 + 0, 4L)
  b <- amatrix_metal_backend()
  key <- "metal-check-rows"
  on.exit(b$sparse_resident_drop(key), add = TRUE)
  b$sparse_resident_store(key, s)
  for (trans in c(FALSE, TRUE)) {
    expect_error(amatrix_metal_spmm(s, h, trans), "dimension mismatch")
    expect_error(b$spmm_resident(key, h, trans), "dimension mismatch")
  }
})
