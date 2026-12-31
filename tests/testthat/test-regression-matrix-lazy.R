# Mote bd-01MB02PJAGMN9ND91K4S42ZX3B. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No RNG, 2 x 2 dense, strict CPU, cold lexical scopes.
test_that("setting up a scope leaves unused caller arguments and promises alone", {
  x <- new("dgeMatrix", Dim = c(2L, 2L), x = c(1, 2, 3, -1))
  run <- function(qr = stop("forced qr"), solve = stop("forced solve")) {
    with_amatrix(policy = "cpu", keep_classes = TRUE, code = x %*% x)
  }
  expect_equal(run(), x %*% x)
  delayedAssign("rowSums", stop("forced rowSums"))
  expect_equal(with_amatrix(policy = "cpu", wrap = TRUE, code = x %*% x), x %*% x)
  expect_equal(with_amatrix(policy = "cpu", wrap = "x", code = as.matrix(x)), as.matrix(x))
})

test_that("a masked function is resolved when used and active bindings stay live", {
  reads <- 0L
  makeActiveBinding("colMeans", function() {
    reads <<- reads + 1L
    value <- reads
    function(x) value
  }, environment())
  x <- matrix(1:4, 2L)
  for (ordinary in c(FALSE, TRUE)) {
    reads <- 0L
    result <- with_amatrix(policy = "cpu", wrap = !ordinary, keep_classes = ordinary,
                           code = c(reads, colMeans(x), colMeans(x)))
    expect_identical(result, c(0L, 1L, 2L))
  }
})

test_that("ordinary local values and delayed functions keep their meaning", {
  x <- matrix(1:4, 2L)
  rowSums <- x
  calls <- new.env(parent = emptyenv())
  calls$n <- 0L
  delayedAssign("colSums", {
    calls$n <- calls$n + 1L
    function(x) "user function"
  })
  result <- with_amatrix(policy = "cpu", keep_classes = TRUE, code = {
    list(calls$n, rowSums, rowSums(rowSums), colSums(x), colSums(x), calls$n)
  })
  expect_identical(result, list(0L, x, base::rowSums(x), "user function", "user function", 1L))
})
