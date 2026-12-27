test_that("a scoped Matrix script uses automatic routing without changing the search path", {
  set.seed(42)
  old_search <- search()
  old_policy <- amatrix_default_policy()
  old_precision <- amatrix_default_precision()
  withr::local_options(amatrix.optional_backends = FALSE,
                       amatrix.uncalibrated_min_elements = 0)
  backend <- amatrix_test_backend(precision_modes = "fast")
  reference <- Matrix::Matrix(matrix(1:6, 3), sparse = FALSE)
  amatrix_with_test_backend({
    local_name <- "unchanged"
    answer <- with_amatrix(policy = "mlx", precision = "fast", wrap = TRUE, code = {
      local_name <- Matrix(matrix(1:6, 3), sparse = FALSE)
      s <- sparseMatrix(i = c(1, 2), j = c(1, 3), x = c(1, 2))
      list(x = local_name, gram = crossprod(local_name), s = s,
           diagonal = Diagonal(2L), explicit = Matrix::Matrix(reference, sparse = FALSE),
           sparse_random = rsparsematrix(5, 7, density = 0.2),
           bound = bdiag(reference, reference),
           band = bandSparse(3L, 4L, k = 0L, diagonals = list(1:3)))
    })
    expect_identical(local_name, "unchanged")
    expect_s4_class(answer$x, "adgeMatrix")
    expect_s4_class(answer$s, "adgCMatrix")
    expect_s4_class(answer$sparse_random, "adgCMatrix")
    expect_s4_class(answer$bound, "adgCMatrix")
    expect_s4_class(answer$band, "adgCMatrix")
    expect_identical(answer$x@precision, "fast")
    expect_identical(answer$x@preferred_backend, "mlx")
    expect_identical(backend$calls$crossprod, 1L)
    expect_equal(as.matrix(answer$gram), as.matrix(crossprod(reference)))
    expect_identical(class(answer$diagonal), class(Matrix::Diagonal(2L)))
    expect_identical(class(answer$explicit), class(reference))
  }, backend = backend, name = "mlx")
  expect_identical(old_search, search())
  expect_identical(amatrix_default_policy(), old_policy)
  expect_identical(amatrix_default_precision(), old_precision)
  expect_identical(amatrix::Matrix, Matrix::Matrix)
})

test_that("scoped constructors preserve special classes and restore defaults after errors", {
  old <- amatrix_default_precision()
  plain <- with_amatrix(precision = "strict", code = Matrix(matrix(1:6, 3), sparse = FALSE))
  expect_identical(class(plain)[[1L]], "dgeMatrix")
  special <- with_amatrix(precision = "strict", wrap = TRUE, code = {
    list(Matrix(diag(3)), Matrix(matrix(c(TRUE, FALSE, FALSE, TRUE), 2)),
         sparseMatrix(i = 1:2, j = 1:2, dims = c(2, 3)))
  })
  expect_false(any(vapply(special, inherits, logical(1L), what = "aMatrix")))
  expect_error(with_amatrix(precision = "fast", wrap = TRUE, code = stop("sample error")),
               "sample error")
  expect_identical(amatrix_default_precision(), old)
  expect_error(with_amatrix(wrap = NA, code = NULL), "wrap")
})
