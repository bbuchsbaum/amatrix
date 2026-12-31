# Mote bd-01MAW1J1N5PWMXWBMVM17M22BG. R 4.5.1 aarch64-apple-darwin20,
# amatrix built with Matrix 1.7-3, loaded with 1.6-5. No seed, 2x3
# dense doubles, CPU, strict, cold load. copMatrix was absent at run time.
test_that("a second Matrix release can load an existing amatrix installation", {
  skip_if_not_installed("callr")
  other <- Sys.getenv("AMATRIX_OTHER_MATRIX_LIB")
  skip_if_not(file.exists(file.path(other, "Matrix", "DESCRIPTION")),
              "set AMATRIX_OTHER_MATRIX_LIB to an alternate Matrix library")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  expect_true(callr::r(function(lib, alt) {
    options(warn = 2, amatrix.optional_backends = FALSE)
    matrix_ns <- loadNamespace("Matrix", lib.loc = alt)
    ext <- loadNamespace("amatrix", lib.loc = lib)
    exports <- getNamespaceExports(matrix_ns)
    stopifnot(!length(setdiff(exports, getNamespaceExports(ext))))
    for (name in exports[!startsWith(exports, ".__T__")]) {
      stopifnot(identical(getExportedValue(ext, name), getExportedValue(matrix_ns, name)))
    }
    x <- matrix(1:6 + 0, 2L)
    a <- getExportedValue(ext, "adgeMatrix")(x, mode = "exact")
    stopifnot(identical(as.matrix(a), x))
    TRUE
  }, args = list(dirname(pkg), other)))
})
