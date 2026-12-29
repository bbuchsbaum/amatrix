# Mote bd-01MAZNQ3YJVQXJ8QEFDY9FBW7F. R 4.5.1 aarch64-apple-darwin20.
# No seed. Cold strict CPU, dense 2x3. The wrapper forced dims for sums,
# although the corresponding Matrix method left that promise unevaluated.
test_that("dense reductions follow the loaded Matrix argument rules", {
  x <- adgeMatrix(matrix(c(1, NA, 0, NaN, 2, -1), 2), mode = "exact")
  h <- amatrix_materialize_host(x)
  outcome <- function(expr) tryCatch(expr, error = function(e) "error")
  for (f in list(rowSums, colSums, rowMeans, colMeans)) {
    expect_identical(f(x, dims = stop("forced dims")), f(h, dims = stop("forced dims")))
    expect_identical(outcome(f(x, ignored = stop("forced extra argument"))),
                     outcome(f(h, ignored = stop("forced extra argument"))))
  }
})

# The same fixture on R 4.3.2 x86_64-apple-darwin20 with Matrix 1.5-0.
# na.rm = 1L was accepted, but the denominator still included missing cells.
test_that("dense means follow the loaded Matrix na.rm and denominator rules", {
  x <- adgeMatrix(matrix(c(1, NA, 0, NaN, 2, -1), 2), mode = "exact")
  h <- amatrix_materialize_host(x)
  outcome <- function(expr) tryCatch(expr, error = function(e) "error")
  for (f in list(rowSums, colSums, rowMeans, colMeans)) {
    for (flag in list(TRUE, FALSE, NA, 1L, 0, c(TRUE, FALSE))) {
      expect_identical(outcome(f(x, flag)), outcome(f(h, flag)))
    }
  }
})
