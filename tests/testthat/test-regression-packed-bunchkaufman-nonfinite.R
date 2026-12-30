# Mote bd-01MB25Z40K83DK581EEJCXHSF9. No RNG, cold 1 x 1 packed
# symmetric double, strict CPU. R 4.3.2 x86_64-apple-darwin20, LAPACK
# 3.11.0. Matrix 1.5-0, 1.5-4, 1.6-0 and 1.6-5 each crashed in a
# Matrix-only process on BunchKaufman(new("dspMatrix", Dim=c(1L,1L), x=NaN)).
# Never call the unguarded reference on this input in a test process.
test_that("scoped packed BunchKaufman rejects nonfinite input before LAPACK", {
  run <- with_amatrix(keep_classes = TRUE, policy = "cpu", precision = "strict",
                      code = function(x, ...) BunchKaufman(x, ...))
  for (u in c("U", "L")) for (value in c(NaN, NA_real_, Inf)) {
    x <- new("dspMatrix", Dim = c(1L, 1L), uplo = u, x = value)
    expect_error(run(x), "non-finite")
    expect_error(run(x, warnSing = FALSE), "non-finite")
  }
  x <- new("dspMatrix", Dim = c(2L, 2L), x = c(1, NaN, 2))
  expect_error(run(x), "non-finite")
  x@x[2L] <- 0
  expect_identical(run(x), Matrix::BunchKaufman(x))
  for (u in c("U", "L")) for (i in c(1024L, 1025L, 1128L)) {
    x <- new("dspMatrix", Dim = c(47L, 47L), uplo = u, x = double(1128L))
    x@x[i] <- if (i == 1024L) Inf else NA_real_
    expect_error(run(x), "non-finite")
    expect_length(x@factors, 0)
  }
})
