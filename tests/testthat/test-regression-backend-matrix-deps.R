# Mote bd-01MAWF67G1YQ4054EEPBVGRZ3J. R 4.5.1 aarch64-apple-darwin20.
# R CMD check --as-cran found undeclared Matrix:: imports in backend tests.
# Package metadata only, no numerical input, seed, precision or device path.
test_that("backend tests using Matrix directly declare the dependency", {
  root <- testthat::test_path("..", "..", "backends")
  skip_if_not(dir.exists(root), "requires the optional backend source trees")
  for (path in Sys.glob(file.path(root, "amatrix.*"))) {
    tests <- list.files(file.path(path, "tests", "testthat"), pattern = "\\.R$", full.names = TRUE)
    uses_matrix <- function(f) any(grepl("\\bMatrix::", readLines(f, warn = FALSE)))
    if (!any(vapply(tests, uses_matrix, logical(1)))) next
    deps <- read.dcf(file.path(path, "DESCRIPTION"), fields = c("Depends", "Imports", "Suggests"))
    expect_true(any(grepl("(^|,)\\s*Matrix(\\s|,|$)", deps)), info = basename(path))
  }
})
