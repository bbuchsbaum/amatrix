# Naming policy for the exported API.
#
#   amatrix_*   session, backend and diagnostic functions
#   am_*        everything that computes (kernels, factorizations, spectral
#               methods, model fitters)
#   class constructors / coercions and a few fixed names listed below
#
# The point is twofold: users can discover the API by completing two prefixes,
# and amatrix introduces no new conflicts beyond Matrix's own bindings.

# Re-exported S4 generics must retain the exact Matrix bindings.
.matrix_generics <- intersect(
  c("summary", "rcond", "diff", "chol2inv", "drop", "all.equal", "format",
    "head", "tail", "print", "image", "toeplitz", "update", "unname", "zapsmall",
    "diag<-", "qr.X"),
  getNamespaceExports("Matrix")
)
.matrix_shared <- c("Arith", "Compare", "Logic", "Math", "Math2", "Ops", "Summary",
                    "cbind2", "rbind2", "coerce", "show", "crossprod", "tcrossprod", "det")

test_that("every exported function follows the naming policy", {
  exports <- getNamespaceExports("amatrix")
  # S4 generics exported for method dispatch on base/Matrix functions.
  generics <- methods::getGenerics(asNamespace("amatrix"))@.Data
  exports <- setdiff(exports, generics)
  exports <- exports[!grepl("^\\.__", exports)]

  # A dot helper is exempt only when Matrix exports the identical function.
  dot <- intersect(exports[startsWith(exports, ".")], getNamespaceExports("Matrix"))
  dot <- dot[vapply(dot, function(name) {
    identical(getExportedValue("Matrix", name), getExportedValue("amatrix", name))
  }, logical(1))]
  allowed_fixed <- c(
    dot, .matrix_generics, .matrix_shared,
    "is.null.DN", "c.sparseVector", "uniqTsparse", "cBind", "rBind",
    # Exact Matrix re-exports, verified by identity below.
    "Matrix", "sparseMatrix", "Diagonal", "bdiag", "drop0", "nnzero",
    "rsparsematrix", "sparseVector", "bandSparse", "sparse.model.matrix",
    "forceSymmetric", "tril", "triu", "rankMatrix", "Cholesky", "lu",
    "nearPD", "readMM", "writeMM",
    "band", "isDiagonal", "isTriangular", "pack", "unpack", "symmpart", "skewpart",
    "expand", "expm", "Schur", "BunchKaufman", "KhatriRao", "fac2sparse", "spMatrix",
    "condest", "qrR", "updown", "readHB", "dmperm", "diagN2U", "diagU2N", "isLDL", "onenormest", "Hilbert",
    "rowScale", "colScale", "dimScale", "fac2Sparse", "facmul", "mat2triplet", "anyDuplicatedT",
    "qr2rankMatrix", "invPerm", "MatrixClass", "T2graph", "graph2T",
    "formatSparseM", "formatSpMatrix", "printSpMatrix", "printSpMatrix2", "abIseq", "abIseq1", "rep2abI",
    "Matrix.Version",
    "aggregateT", "asUniqueT", "isUniqueT",
    "expand1", "expand2",
    "asPerm", "invertPerm", "isPerm", "signPerm",
    "%&%",
    # classes, constructors and coercions
    "adgeMatrix", "adgCMatrix", "as_adgeMatrix", "as_adgCMatrix",
    "as_adgeMatrix.resident_handle", "kron_matrix", "resident_handle",
    # methods exported under their S3 names
    "as.matrix.adgeMatrix", "as.matrix.adgCMatrix", "as.matrix.aTransposeView",
    "as.matrix.KronMatrix", "as.matrix.resident_handle",
    "nrow.resident_handle", "ncol.resident_handle",
    # scoped settings helper
    "with_amatrix"
  )
  offenders <- exports[!grepl("^(amatrix_|am_)", exports) & !exports %in% allowed_fixed]
  expect_identical(
    sort(offenders), character(0),
    info = "new exports must start with amatrix_ or am_ (see the naming policy at the top of this file)"
  )
})

test_that("amatrix adds no masking beyond Matrix's own bindings", {
  exports <- getNamespaceExports("amatrix")
  generics <- methods::getGenerics(asNamespace("amatrix"))@.Data
  plain <- setdiff(exports, generics)
  plain <- plain[!grepl("^\\.", plain)]   # S4 method/class tables
  for (name in .matrix_generics) {
    binding <- getExportedValue("amatrix", name)
    expect_s4_class(binding, "standardGeneric")
    expect_identical(binding, getExportedValue("Matrix", name))
  }
  for (name in .matrix_shared) {
    expect_identical(getExportedValue("amatrix", name), getExportedValue("Matrix", name))
  }
  # Matrix runs the base det function in its namespace for S4 dispatch.
  expect_identical(formals(amatrix::det), formals(base::det))
  expect_identical(body(amatrix::det), body(base::det))
  plain <- setdiff(plain, c(.matrix_generics, .matrix_shared))
  for (pkg in c("base", "stats", "utils", "methods", "graphics", "grDevices", "Matrix")) {
    clash <- intersect(plain, getNamespaceExports(pkg))
    if (pkg == "Matrix") {
      for (name in clash) {
        expect_identical(getExportedValue("amatrix", name), getExportedValue(pkg, name))
      }
      next
    }
    expect_identical(clash, character(0), info = sprintf("masks %s::%s", pkg, paste(clash, collapse = ", ")))
  }
})

test_that("the downstream testing kit dispatches through a stand-in backend", {
  backend <- amatrix_test_backend()
  m <- matrix(c(1, 2, 3, 4, 5, 6), 2, 3)
  out <- amatrix_with_test_backend({
    x <- adgeMatrix(m, backend = "amatrix_test")
    list(prod = as.matrix(x %*% t(m)), cp = as.matrix(crossprod(x)), rs = rowSums(x))
  }, backend = backend)
  expect_equal(out$prod, m %*% t(m), ignore_attr = TRUE)
  expect_equal(out$cp, crossprod(m), ignore_attr = TRUE)
  expect_equal(out$rs, rowSums(m))
  expect_identical(backend$calls$matmul, 1L)
  expect_identical(backend$calls$crossprod, 1L)
  expect_identical(backend$calls$rowSums, 1L)
  # Registration and health state are restored afterwards.
  expect_false("amatrix_test" %in% amatrix_backend_names())
  expect_error(amatrix_with_test_backend(stop("boom")), "boom")
  expect_false("amatrix_test" %in% amatrix_backend_names())
  expect_type(amatrix_has_accelerator(), "logical")
})

test_that("mode = 'float32' is an alias for mode = 'fast'", {
  m <- matrix(1:6 + 0, 2, 3)
  a <- adgeMatrix(m, mode = "float32")
  b <- adgeMatrix(m, mode = "fast")
  expect_identical(a@precision, "fast")
  expect_identical(a@precision, b@precision)
  expect_identical(a@preferred_backend, b@preferred_backend)
  expect_identical(adgeMatrix(m, mode = "exact")@precision, "strict")
})
