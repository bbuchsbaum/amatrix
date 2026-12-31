# Mote bd-01MAZ3E88CRAH5Z34074PG1VSC. R 4.3.2 x86_64-apple-darwin20,
# Matrix 1.5-3. Cold CPU install, strict, no seed or numeric payload.
# Lazy loading failed before even a 1x1 matrix could be constructed.
# This can also run before installation, from tests/testthat with testthat
# attached and the target Matrix installation at the front of .libPaths().
test_that("static Matrix imports exist before amatrix can run its load hook", {
  root <- normalizePath("../..")
  if (!file.exists(file.path(root, "NAMESPACE"))) root <- system.file(package = "amatrix")
  imports <- base::parseNamespaceFile(basename(root), dirname(root))
  matrix_names <- function(directives) {
    from_matrix <- Filter(function(x) identical(x[[1L]], "Matrix"), directives)
    unlist(lapply(from_matrix, `[[`, 2L), use.names = FALSE)
  }
  api <- getNamespaceExports("Matrix")
  expect_identical(setdiff(matrix_names(imports$imports), api), character())
  expect_identical(setdiff(paste0(".__C__", matrix_names(imports$importClasses)), api), character())
  methods <- sub(":.*$", "", substring(api[startsWith(api, ".__T__")], 7L))
  expect_identical(setdiff(matrix_names(imports$importMethods), methods), character())
})
