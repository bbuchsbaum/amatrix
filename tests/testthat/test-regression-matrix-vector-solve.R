# Mote bd-01MB1T0PXX83ZFAW0Z7YWE8WHQ. Deterministic 2 x 2, cold strict CPU.
# R 4.3.2 x86_64-apple-darwin20 with Matrix 1.5-0 under Rosetta.
# The old dispatch test required a numeric vector on every release.
test_that("vector solves follow the installed Matrix for each right-hand side", {
  a <- matrix(c(2, 1, 1, 3), 2, 2)
  m <- new("dgeMatrix", Dim = dim(a), x = as.double(a))
  x <- adgeMatrix(m, mode = "exact")
  for (b in list(c(1, 2), 1:2, c(FALSE, TRUE), c(a = 1, b = 2))) {
    result <- solve(x, b)
    host <- amatrix_materialize_host(result)
    expected <- Matrix::solve(m, b)
    expect_identical(class(host), class(expected))
    expect_identical(dim(host), dim(expected))
    expect_identical(dimnames(host), dimnames(expected))
    expect_identical(names(host), names(expected))
    expect_equal(host, expected, tolerance = 1e-10)
    if (is.null(names(b))) expect_vector_solve(result, base::solve(a, b))
  }
})
