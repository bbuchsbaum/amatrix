# Mote bd-01MB286VE7GXRS0022Y2C81D7Y. No RNG. Ordinary 2 x 1 dense matrix.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3, strict CPU, cold package
# load. The user's crossprod ran during .onLoad and returned an integer.
test_that("loading after Matrix runs only the installed Matrix probe methods", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  seen <- callr::r(function(lib) {
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(Matrix))
    x <- new("dgeMatrix", Dim = c(2L, 1L), x = c(NaN, NA_real_))
    mean <- colMeans(x, na.rm = TRUE)[[1L]]
    called <- 0L
    setMethod("crossprod", c("dgeMatrix", "missing"), function(x, y) {
      called <<- called + 1L
      31L
    }, where = globalenv())
    setMethod("colMeans", "dgeMatrix", function(x, ...) 32L, where = globalenv())
    setMethod("rowSums", "dgeMatrix", function(x, ...) {
      called <<- called + 1L
      33L
    }, where = globalenv())
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    stopifnot(called == 0L, identical(amatrix:::.amatrix_state$empty_mean, mean))
    result <- with_amatrix(keep_classes = TRUE, code = list(crossprod(x), colMeans(x), rowSums(x)))
    stopifnot(called == 2L)
    detach("package:amatrix", unload = TRUE)
    stopifnot(!"amatrix" %in% loadedNamespaces(),
              identical(list(crossprod(x), colMeans(x), rowSums(x)), result))
    list(result, called)
  }, args = list(dirname(pkg)))
  expect_identical(seen, list(list(31L, 32L, 33L), 4L))
})
