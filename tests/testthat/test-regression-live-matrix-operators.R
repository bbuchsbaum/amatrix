# Mote bd-01MB27WCQH87H14NBADMYHBMC8. No RNG. Ordinary 2 x 2 dense and CSC.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3, strict CPU, cold and
# prepared keep_classes calls after changing the session's live methods.
test_that("class-preserving operators honor newly registered Matrix methods", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  failures <- callr::r(function(lib) {
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    x <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 2, 1, 3))
    y <- as(x, "CsparseMatrix")
    run <- with_amatrix(keep_classes = TRUE, code = function(x, y) {
      list(rows = rowSums(x), cols = colSums(y), rm = rowMeans(x, na.rm = TRUE),
           cm = colMeans(y), product = x %*% x, mixed = y %*% x,
           gram = crossprod(x), tcross = tcrossprod(x, y),
           inverse = solve(x), solve = solve(x, x),
           transpose = t(x), diagonal = diag(x), read = as.matrix(x),
           columns = x[, 1L, drop = FALSE], add = x + x, scale = 2 * y)
    })
    invisible(run(x, y))
    # Keep these overrides confined to the disposable R session.
    method <- function(op, sig, f) setMethod(op, sig, f, where = globalenv())
    d <- "dgeMatrix"
    s <- "dgCMatrix"
    method("rowSums", d, function(x, ...) 101L)
    method("colSums", s, function(x, ...) 102L)
    method("rowMeans", d, function(x, ...) 103L)
    method("colMeans", s, function(x, ...) 104L)
    method("%*%", c(d, d), function(x, y) 105L)
    method("%*%", c(s, d), function(x, y) 106L)
    method("crossprod", c(d, "missing"), function(x, y) 107L)
    method("tcrossprod", c(d, s), function(x, y) 108L)
    method("solve", c(d, "missing"), function(a, b, ...) 109L)
    method("solve", c(d, d), function(a, b, ...) 110L)
    method("t", d, function(x) 111L)
    method("diag", d, function(x, nrow, ncol, names = TRUE) 112L)
    method("as.matrix", d, function(x, ...) 113L)
    method("[", c(d, "missing", "integer", "logical"), function(x, i, j, ..., drop) 114L)
    method("+", c(d, d), function(e1, e2) 115L)
    method("*", c("numeric", s), function(e1, e2) 116L)
    actual <- run(x, y)
    plain <- run
    environment(plain) <- environment()
    expected <- plain(x, y)
    stopifnot(identical(unname(expected), as.list(101:116)))
    once <- with_amatrix(keep_classes = TRUE, code = list(rowSums(x), x %*% x, crossprod(x)))
    c(names(actual)[!mapply(identical, actual, expected)],
      if (!identical(once, list(101L, 105L, 107L))) "one-off")
  }, args = list(dirname(pkg)))
  expect_identical(failures, character())
})
