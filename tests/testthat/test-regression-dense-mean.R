# Mote bd-01MB2S99MVPJCQ6YCK9D86JNWQ. Literal 2 x 1 and 0 x 1, no RNG.
# R 4.3.2 x86_64-apple-darwin20 / Matrix 1.5-0, 1.5-4, 1.6-0.
# Cold host, strict CPU, direct S4 method. Early releases use sum / length.
test_that("direct dense means preserve installed Matrix rounding and dispatch", {
  for (data in list(c(1e308, 1e308), c(NaN, NA_real_), c(0.1, 0.2), numeric())) {
    h <- new("dgeMatrix", Dim = c(length(data), 1L), x = data)
    x <- adgeMatrix(h, mode = "exact")
    expect_identical(mean(x), Matrix::mean(h))
    expect_identical(mean(x, na.rm = TRUE), Matrix::mean(h, na.rm = TRUE))
    expect_identical(mean(x, trim = 0.1), Matrix::mean(h, trim = 0.1))
  }
})
