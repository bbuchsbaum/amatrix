# Mote bd-01MB289XD6MC2182S4M8TSW6FV. No RNG. 2 x 2 dense, strict CPU, ordinary
# and prepared scopes. R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
# The NULL-specific method was skipped as if y had been omitted.
test_that("a NULL operand is distinct from an omitted Gram operand", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  seen <- callr::r(function(lib) {
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    x <- new("dgeMatrix", Dim = c(2L, 2L), x = c(2, 1, 1, 2))
    y <- NULL
    for (op in c("crossprod", "tcrossprod")) {
      setMethod(op, c("dgeMatrix", "NULL"), function(x, y) 45L, where = globalenv())
    }
    seen <- character()
    operand <- function(id, x) {
      seen <<- c(seen, id)
      x
    }
    run <- with_amatrix(keep_classes = TRUE, code = function(a, b) tcrossprod(a, b))
    one <- with_amatrix(keep_classes = TRUE, code = list(crossprod(x, y), tcrossprod(x, y)))
    two <- run(operand("x", x), operand("y", y))
    list(one, two, seen)
  }, args = list(dirname(pkg)))
  expect_identical(seen, list(list(45L, 45L), 45L, c("x", "y")))
})
