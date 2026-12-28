# Mote bd-01MAZ5SF28GFFQYXC7CXMF4TFR, reproduced at 0218016.
# No RNG. 2 x 3 numeric matrix, CPU strict, cold named scope.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
test_that("a named matrix masking a scoped function is read only once", {
  reads <- 0L
  makeActiveBinding("rowSums", function() {
    reads <<- reads + 1L
    matrix(seq_len(6) + reads, 2L)
  }, environment())
  answer <- local({
    with_amatrix(policy = "cpu", precision = "strict", wrap = "rowSums",
                 code = list(rowSums(rowSums), rowSums(rowSums)))
  })
  expect_identical(reads, 1L)
  expect_identical(answer, list(c(12, 15), c(12, 15)))
})

test_that("a named matrix leaves a user function of the same name visible", {
  rowSums <- function(x) "caller"
  answer <- local({
    rowSums <- matrix(1:6, 2)
    with_amatrix(policy = "cpu", precision = "strict", wrap = "rowSums",
                 code = rowSums(rowSums))
  })
  expect_identical(answer, "caller")
})
