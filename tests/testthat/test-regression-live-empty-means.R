# Mote bd-01MAZGXCJY7XBKNE4BJ70QCJT0. No RNG. 2x2, 2x0 and 0x2.
# R 4.3.2 x86_64-apple-darwin20, Matrix 1.5-0 and 1.5-1.
# Cold built-in CPU, strict double. Earlier Matrix methods returned NA
# rather than NaN after removing the last entry of a margin.
test_that("empty means have the missing-value kind of the loaded Matrix", {
  for (m in list(matrix(c(NA, NaN, NA, 3), 2), matrix(0, 2, 0), matrix(0, 0, 2))) {
    for (make in list(adgeMatrix, adgCMatrix)) {
      x <- make(m, mode = "exact")
      host <- amatrix_materialize_host(x)
      for (remove in c(TRUE, FALSE)) {
        expect_identical(rowMeans(x, na.rm = remove), rowMeans(host, na.rm = remove))
        expect_identical(colMeans(x, na.rm = remove), colMeans(host, na.rm = remove))
      }
    }
  }
})
