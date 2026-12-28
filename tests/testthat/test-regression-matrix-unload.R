# Mote bd-01MAW1J1N5PWMXWBMVM17M22BG. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No RNG. 3x2 dense and 3x3 sparse, CPU, double, cold.
# The original failure was colSums(dgeMatrix) calling base::colSums.
test_that("unloading the installed extension leaves Matrix dispatch intact", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires an installed namespace")
  expect_true(callr::r(function(lib) {
    .libPaths(c(lib, .libPaths()))
    options(amatrix.optional_backends = FALSE, warn = 2)
    suppressPackageStartupMessages(library(Matrix))
    probe <- function() {
      x <- Matrix(matrix(seq_len(6) + 0, 3L), sparse = FALSE)
      s <- sparseMatrix(i = 1:3, j = 1:3, x = c(1, 2, 3))
      list(colSums(x), rowMeans(x), nnzero(s), as.matrix(x), is.na(x),
           x + 1, s %*% x, as.matrix(crossprod(x)), solve(s, c(1, 4, 6)))
    }
    ref <- probe()
    for (i in 1:2) {
      suppressPackageStartupMessages(library(amatrix))
      stopifnot(identical(probe(), ref))
      detach("package:amatrix", unload = TRUE, character.only = TRUE)
      stopifnot(!"amatrix" %in% loadedNamespaces(), identical(probe(), ref))
    }
    TRUE
  }, args = list(dirname(pkg))))
})
