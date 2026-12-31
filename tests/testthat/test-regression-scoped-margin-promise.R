# Mote bd-01MB2MH1RMJ9ECQQT0F75XXJDB. No RNG. Cold and previously prepared strict CPU
# scopes on ordinary 2 x 2 dense/CSC data. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. A live method that ignores na.rm must never force it.
test_that("scoped margins leave na.rm to the selected method", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  seen <- callr::r(function(lib) {
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    x <- new("dgeMatrix", Dim = c(2L, 2L), x = c(2, 0, 1, NA_real_))
    inputs <- list(x, as(x, "CsparseMatrix"))
    run <- with_amatrix(keep_classes = TRUE, code = function(z, flag) {
      list(rowSums(z, na.rm = flag), colSums(z, na.rm = flag),
           rowMeans(z, na.rm = flag), colMeans(z, na.rm = flag))
    })
    reference <- run
    environment(reference) <- environment()
    for (z in inputs) {
      stopifnot(identical(run(z, TRUE), reference(z, TRUE)))
      for (op in c("rowSums", "colSums", "rowMeans", "colMeans")) {
        setMethod(op, class(z)[1L], function(x, ...) 42L, where = globalenv())
      }
    }
    vapply(inputs, function(z) {
      expected <- reference(z, stop("forced reference flag"))
      stopifnot(identical(expected, rep(list(42L), 4L)))
      saved <- tryCatch(run(z, stop("forced flag")), error = conditionMessage)
      fresh <- tryCatch(with_amatrix(keep_classes = TRUE, code =
        colSums(z, na.rm = stop("forced flag"))), error = conditionMessage)
      identical(saved, expected) && identical(fresh, 42L)
    }, logical(1L))
  }, args = list(dirname(pkg)))
  expect_identical(seen, c(TRUE, TRUE))
})

test_that("scoped reductions select the method before evaluating the flag once", {
  x <- new("dgeMatrix", Dim = c(2L, 2L), x = c(2, 0, 1, NA_real_))
  for (z in list(x, as(x, "CsparseMatrix"))) {
    calls <- character()
    get_x <- function() { calls <<- c(calls, "x"); z }
    remove <- function() { calls <<- c(calls, "na.rm"); TRUE }
    actual <- with_amatrix(keep_classes = TRUE, code = rowMeans(get_x(), na.rm = remove()))
    expect_identical(actual, Matrix::rowMeans(z, na.rm = TRUE))
    expect_identical(calls, c("x", "na.rm"))
  }
})
