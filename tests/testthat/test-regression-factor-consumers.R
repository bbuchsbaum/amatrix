# Mote bd-01MB1EFZ2YX0C54EQRG43A995Q. No RNG. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. Cold strict CPU, named 3 x 3 dense and CSC inputs.
# Precomputed factors in a class-preserving block failed determinant(),
# lost dimensions, or exposed the wrapper to a triangular matrix method.
.consumer_factors <- function(named = TRUE) {
  d <- new("dgeMatrix", Dim = c(3L, 3L), x = c(8, 2, 1, 2, 6, 3, 1, 3, 7))
  if (named) dimnames(d) <- list(rows = letters[1:3], columns = LETTERS[1:3])
  x <- adgeMatrix(d, mode = "exact")
  list(chol = am_chol_factor(x), lu = am_lu_factor(x), qr = am_qr(x),
       sparse_qr = am_qr(adgCMatrix(d, mode = "exact")))
}

test_that("class-preserving factor metadata and coercions use the installed classes", {
  metadata <- with_amatrix(keep_classes = TRUE, code = function(x) list(dim(x), dimnames(x)))
  convert <- with_amatrix(keep_classes = TRUE, code = function(x) as.matrix(x))
  for (named in c(FALSE, TRUE)) for (f in .consumer_factors(named)) {
    host <- amatrix_materialize_host(f)
    expect_identical(metadata(f), list(dim(host), dimnames(host)), info = class(host)[[1L]])
    if (inherits(host, "qr")) expect_identical(convert(f), as.matrix(host))
  }
})

test_that("stored factors follow Matrix determinant methods when available", {
  logs <- with_amatrix(keep_classes = TRUE, code = function(x) determinant(x, logarithm = TRUE))
  plain <- with_amatrix(keep_classes = TRUE, code = function(x) det(x))
  for (f in .consumer_factors()) {
    host <- amatrix_materialize_host(f)
    # Support for the factorization classes varies between Matrix releases.
    ref <- tryCatch(determinant(host, logarithm = TRUE), error = identity)
    if (!inherits(ref, "error")) {
      expect_identical(logs(f), ref)
      expect_identical(plain(f), det(host))
    }
  }
})

test_that("a retained Cholesky factor acts like its Matrix triangle in a block", {
  factor <- .consumer_factors()$chol
  host <- amatrix_materialize_host(factor)
  ops <- function(x) list(diag(x), diag(x, names = FALSE), rowSums(x), colSums(x),
                          rowMeans(x), colMeans(x, na.rm = TRUE), norm(x, "F"),
                          rcond(x), isSymmetric(object = x), isDiagonal(object = x))
  run <- with_amatrix(keep_classes = TRUE, code = {
    f <- ops
    environment(f) <- environment()
    f
  })
  expect_identical(run(factor), ops(host))
  expect_identical(with_amatrix(keep_classes = TRUE, code = rowSums(factor)), rowSums(host))
  expect_s4_class(factor, "amChol")
})

test_that("factor rows, columns and lengths follow the retained Matrix object", {
  sizes <- function(x) list(dim(x), dimnames(x), nrow(x), ncol(x), NROW(x), NCOL(x),
                            rownames(x), colnames(x), length(x))
  run <- with_amatrix(keep_classes = TRUE, code = {
    f <- sizes
    environment(f) <- environment()
    f
  })
  for (named in c(TRUE, FALSE)) for (obj in .consumer_factors(named)) {
    host <- amatrix_materialize_host(obj)
    expect_identical(run(obj), sizes(host), info = class(host)[[1L]])
  }
})

test_that("Matrix factor predicates and conversions return the installed storage classes", {
  x <- .consumer_factors()$chol
  host <- amatrix_materialize_host(x)
  predicates <- function(x) list(isTriangular(x), nnzero(x), rankMatrix(x),
                                 as.array(x), is.na(x), is.finite(x),
                                 is.infinite(x), anyNA(x))
  run <- with_amatrix(keep_classes = TRUE, code = {
    f <- predicates
    environment(f) <- environment()
    f
  })
  expect_identical(run(x), predicates(host))
  # Matrix 1.5-0 lacks is.nan(Cholesky). Preserve its error as well.
  outcome <- function(expr) tryCatch(expr, error = function(e) list(class(e), conditionMessage(e)))
  expect_identical(outcome(with_amatrix(keep_classes = TRUE, code = is.nan(x))),
                   outcome(is.nan(host)))
  expect_identical(with_amatrix(keep_classes = TRUE, code = isTriangular(object = x, upper = TRUE)),
                   isTriangular(host, upper = TRUE))
})

# Fast precision, recording device, 3 x 3. Only a host read needs the values.
test_that("inspecting a resident Cholesky factor does not download it", {
  calls <- new.env(parent = emptyenv())
  driver <- make_recording_backend(calls)
  fetch <- driver$resident_materialize
  reads <- 0L
  driver$resident_materialize <- function(key) {
    reads <<- reads + 1L
    fetch(key)
  }
  host <- amatrix_materialize_host(.consumer_factors()$chol)
  with_registered_backend("axes", driver, {
    d <- new_adgeMatrix_deferred(dim(host), dimnames(host), "axes", precision = "fast")
    key <- .amatrix_next_resident_key("axes")
    driver$resident_store(key, as.matrix(host))
    .amatrix_bind_resident(d, "axes", key)
    on.exit(amatrix_release_resident(d), add = TRUE)
    f <- new("amChol", factor_obj = d, backend = "axes", precision = "fast", source_id = d@object_id)
    axes <- with_amatrix(keep_classes = TRUE, code = {
      list(dim(f), dimnames(f), nrow(f), ncol(f), length(f), rownames(f), colnames(f))
    })
    expect_identical(axes, list(dim(host), dimnames(host), nrow(host), ncol(host), length(host),
                                rownames(host), colnames(host)))
    expect_identical(reads, 0L)
    expect_identical(with_amatrix(keep_classes = TRUE, code = as.matrix(f)), as.matrix(host))
    expect_identical(reads, 1L)
  })
})

test_that("factor helpers respect local masks and ordinary R objects", {
  f <- .consumer_factors()$chol
  dim <- function(x) if (identical(x, f)) "mine" else "changed"
  determinant <- function(x) x
  x <- data.frame(a = 1:2, b = c(3, NA))
  expect_identical(with_amatrix(keep_classes = TRUE, code = list(dim(f), determinant(f))),
                   list("mine", f))
  expect_identical(with_amatrix(keep_classes = TRUE, code = {
    list(nrow(x), ncol(x), length(x), anyNA(x), is.na(x), colnames(x))
  }), list(nrow(x), ncol(x), length(x), anyNA(x), is.na(x), colnames(x)))
})
