# Mote bd-01MB26T4XF1TZTWQ8YM4Z9FGMT. No RNG, 2 x 2 upper triangle,
# cold strict CPU. Windows x86_64, R 4.6.2, Matrix 1.7-8.
# The R 4.6 build failed at the classed-axis guard in inverse_triangle.
# https://github.com/bbuchsbaum/amatrix/actions/runs/52648661206/job/162928396883
test_that("a classed Dimnames list uses the installed inverse naming rules", {
  x <- new("dtrMatrix", Dim = c(2L, 2L), x = c(3, 0, 1, 2))
  axes <- structure(list(left = c("a", "b"), right = c("A", "B")), class = "list")
  attr(x, "Dimnames") <- axes
  expect_true(is.object(x@Dimnames))
  expect_true(validObject(x))
  expect_identical(with_amatrix(keep_classes = TRUE, code = chol2inv(x)), Matrix::chol2inv(x))
})
