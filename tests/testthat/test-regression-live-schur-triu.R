# Mote bd-01MB2P2F9YFKQ3GWHD543YPF4Q. No RNG. Cold strict CPU.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. A 2 x 2 dgeMatrix
# with real eigenvalues uses triu(matrix) after Schur decomposition.
test_that("retained Schur calls follow the live triangular conversion", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  answers <- callr::r(function(lib) {
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    run <- with_amatrix(keep_classes = TRUE, code = function(x) Schur(x))
    a <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 1, 2, 4))
    b <- new("dgeMatrix", Dim = a@Dim, x = c(0, 1, -1, 0))
    stopifnot(identical(run(a), Matrix::Schur(a)))
    setMethod("triu", "matrix", function(x, k = 0, ...) stop("custom triu"),
              where = globalenv())
    observe <- function(expr) tryCatch(expr, error = conditionMessage)
    vapply(list(a, b), function(x) {
      expected <- observe(Matrix::Schur(x))
      identical(observe(run(x)), expected)
    }, logical(1L))
  }, args = list(dirname(pkg)))
  expect_identical(answers, c(TRUE, TRUE))
})
