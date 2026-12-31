# Mote bd-01MAZXZ9GPJGT1AE5CDV46091R. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. Deterministic 2x3 dense and CSC, cold CPU strict.
# Capturing a session's native address in compiled method code broke
# serialization of both a selected method and the S4 generic.
test_that("workers can deserialize Matrix reductions and selected methods", {
  h <- matrix(c(1, 0, 3, 0, 5, 6), 2L)
  roundtrip <- function(value) unserialize(serialize(value, NULL))
  for (op in c("rowSums", "colSums", "rowMeans", "colMeans")) {
    generic <- getExportedValue("Matrix", op)
    for (make in list(adgeMatrix, adgCMatrix)) {
      x <- make(h, mode = "exact")
      expected <- generic(h)
      method <- methods::selectMethod(op, class(x)[1L], fdef = generic)
      expect_identical(roundtrip(method)(x), expected)
      expect_identical(roundtrip(generic)(roundtrip(x)), expected)
      expect_identical(roundtrip(method)(x, na.rm = TRUE), expected)
    }
  }
})
