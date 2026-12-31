# Mote bd-01MB2HJSY6VXMX3ZVCY240PY13. R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
# No RNG. One cold strict CPU dgCMatrix QR method, independent of shape.
# A quoted method comparison looked like a call to an unregistered
# native symbol when R checked the package for foreign function calls.
test_that("checking the installed sparse QR method declares no foreign call", {
  path <- testthat::test_path("..", "..", "R", "zzz.R")
  skip_if_not(file.exists(path), "requires the R source")
  report <- tools::checkFF(file = path, registration = TRUE)
  expect_false(any(grepl("dgCMatrix_orf", format(report), fixed = TRUE)))
})
