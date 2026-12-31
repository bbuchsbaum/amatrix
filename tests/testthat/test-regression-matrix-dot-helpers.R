# Mote bd-01MAW1J1N5PWMXWBMVM17M22BG. No RNG. Two 2x2 diagonal
# blocks and a 3x3 diagonal, Matrix 1.7-3 CPU double, cold attach.
# R 4.5.1 on aarch64-apple-darwin20.
test_that("all exported Matrix functions with leading dots preserve their bindings", {
  api <- getNamespaceExports("Matrix")
  helpers <- api[startsWith(api, ".") & !startsWith(api, ".__")]
  expect_length(setdiff(helpers, getNamespaceExports("amatrix")), 0L)
  for (name in helpers) {
    expect_identical(getExportedValue("amatrix", name), getExportedValue("Matrix", name))
  }
})

test_that("sparse diagonal and block helpers preserve exact return classes and storage", {
  blocks <- list(Diagonal(2L), Matrix(matrix(c(1, 0, 2, 1), 2), sparse = TRUE))
  expect_identical(.bdiag(blocks), Matrix::.bdiag(blocks))
  expect_identical(.sparseDiagonal(3L, x = c(1, 2, 3)), Matrix::.sparseDiagonal(3L, x = c(1, 2, 3)))
})

# Downstream NAMESPACE declarations use the S4 class and method metadata.
# Minimal client importClassesFrom(amatrix,Matrix,dgeMatrix,dgCMatrix) failed.
test_that("Matrix class and method imports are available through amatrix", {
  matrix_api <- getNamespaceExports("Matrix")
  source_load <- !file.exists(system.file("Meta", "package.rds", package = "amatrix"))
  for (type in c(".__C__", ".__T__")) {
    nms <- matrix_api[startsWith(matrix_api, type)]
    missing <- setdiff(nms, getNamespaceExports("amatrix"))
    expect_length(missing, 0L)
    if (type == ".__C__") {
      for (name in nms) {
        actual <- getExportedValue("amatrix", name)
        expected <- getExportedValue("Matrix", name)
        if (source_load) {
          # pkgload registers local subclasses on the imported definitions.
          # Check those links separately and retain exact checks on every
          # Matrix slot. Installed packages must match without adjustment.
          added <- setdiff(names(actual@subclasses), names(expected@subclasses))
          if (length(added)) {
            expect_true(all(added %in% c("adgeMatrix", "adgCMatrix", "adlgeMatrix", "adlgCMatrix")))
            for (subclass in added) {
              expect_true(methods::extends(subclass, as.character(expected@className)))
            }
            actual@subclasses[added] <- NULL
            if (!length(actual@subclasses)) actual@subclasses <- list()
          }
        }
        expect_identical(actual, expected)
      }
    }
  }
})

test_that("downstream importMethodsFrom can discover Matrix generics", {
  tables <- getNamespaceExports("Matrix")
  tables <- tables[startsWith(tables, ".__T__")]
  generics <- methods::getGenerics(where = asNamespace("amatrix"))
  expect_length(setdiff(sub(":[^:]+$", "", substring(tables, 7L)), as.character(generics)), 0L)
})
