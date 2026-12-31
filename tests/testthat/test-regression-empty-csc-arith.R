# Mote bd-01MAZZH2BWYDEHXR013AE661H9. R 4.3.2 x86_64-apple-darwin20,
# Matrix 1.5-0. No seed. Strict CPU cold CSC with zero rows or columns.
# Even s <- new("dgCMatrix"); s + s can crash in Matrix's .T2C.
# Run public operators in a child so a regression cannot kill the suite.
test_that("empty CSC addition and subtraction avoid unsafe triplet conversion", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires an installed namespace")
  expect_true(callr::r(function(lib) {
    .libPaths(c(lib, .libPaths()))
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(amatrix))
    for (d in list(c(0L, 0L), c(0L, 3L), c(3L, 0L))) {
      s <- new("dgCMatrix", Dim = d, p = integer(1L + d[2L]))
      a <- adgCMatrix(s, mode = "exact")
      for (z in list(a + a, a - a, s + a, a + s, s - a, a - s)) {
        stopifnot(validObject(z), identical(amatrix_materialize_host(z), s))
      }
      plain <- with_amatrix(keep_classes = TRUE, code = list(s + s, s - s))
      stopifnot(identical(plain, list(s, s)))
    }
    TRUE
  }, args = list(.libPaths())))
})
