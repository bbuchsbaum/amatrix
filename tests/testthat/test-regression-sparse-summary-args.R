# Mote bd-01MB1HN1GDGAD2VHZZG8JH7W0C. No RNG. Cold strict CPU.
# R 4.5.1 aarch64-apple-darwin20 with Matrix 1.7-3, and R 4.3.2
# x86_64-apple-darwin20 with 1.5-0 and 1.6-5. For a 2 x 3 CSC matrix,
# rowSums and colSums evaluated dims even though Matrix ignores it.
test_that("sparse summaries preserve Matrix's lazy dims and extra arguments", {
  m <- matrix(c(1, NA, 0, NaN, 2, -1), 2L,
              dimnames = list(letters[1:2], LETTERS[1:3]))
  x <- adgCMatrix(m, mode = "exact")
  h <- amatrix_materialize_host(x)
  for (op in list(rowSums, colSums, rowMeans, colMeans)) {
    expect_identical(op(x, dims = stop("forced dims")), op(h, dims = stop("forced dims")))
    expect_identical(op(x, TRUE, stop("forced dims")), op(h, TRUE, stop("forced dims")))
    expect_equal(op(x, TRUE, dims = stop("forced dims"), sparseResult = TRUE),
                 op(h, TRUE, dims = stop("forced dims"), sparseResult = TRUE))
  }
})

test_that("the sparse dims argument stays lazy through both local operator sets", {
  x <- adgCMatrix(matrix(c(1, NA, 0, NaN, 2, -1), 2L), mode = "exact")
  h <- amatrix_materialize_host(x)
  reference <- list(rowSums(h, dims = stop("unused")),
                    colSums(h, na.rm = TRUE, dims = stop("unused")))
  expect_identical(with_amatrix(wrap = TRUE, code = {
    list(rowSums(x, dims = stop("unused")), colSums(x, na.rm = TRUE, dims = stop("unused")))
  }), reference)
  expect_identical(with_amatrix(keep_classes = TRUE, code = {
    list(rowSums(x, dims = stop("unused")), colSums(x, na.rm = TRUE, dims = stop("unused")))
  }), reference)
})
