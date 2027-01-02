#!/usr/bin/env Rscript
# Run from the repository root with amatrix installed in R_LIBS. Each
# attachment order needs a clean S4 method table and a fresh search path.
args <- commandArgs(trailingOnly = TRUE)
if (!length(args)) {
  message(R.version.string, " / ", R.version$platform,
          " / Matrix ", packageDescription("Matrix")$Version,
          " / amatrix ", find.package("amatrix"))
  reference <- tempfile(fileext = ".rds")
  for (packages in list("Matrix", "amatrix", c("Matrix", "amatrix"), c("amatrix", "Matrix"))) {
    status <- system2(file.path(R.home("bin"), "Rscript"),
                      c("--vanilla", "tools/check-matrix-compatibility.R",
                        shQuote(reference), packages))
    if (status != 0L) stop("Compatibility failure loading ", paste(packages, collapse = " then "))
  }
  # A package that imports classes and methods uses different lookup
  # rules from a script that attaches the package. Exercise R CMD INSTALL.
  lib <- tempfile("client-lib-")
  dir.create(lib)
  cmd <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "R.exe" else "R")
  status <- system2(cmd, c("CMD", "INSTALL", "--no-help", "-l", shQuote(lib), "tools/matrix-client"))
  if (status != 0L) stop("Downstream Matrix import fixture failed to install")
  client <- loadNamespace("amatrixClientTest", lib.loc = lib)
  stopifnot(client$check_imports())
  message("Downstream class, method, function and dot-helper imports passed")
  quit(save = "no")
}

options(amatrix.quiet_startup = TRUE, warn = 2)
reference <- args[[1L]]
packages <- args[-1L]
if (identical(packages, "amatrix")) {
  # Construct the scope once before attaching either package. Later calls
  # must still account for functions made visible by library() or the user.
  local({
    a <- amatrix::with_amatrix(policy = "cpu", wrap = TRUE, code = {
      x <- Matrix(matrix(1:6, 2), sparse = FALSE)
      list(x, rowSums(x), crossprod(x))
    })
    stopifnot(inherits(a[[1]], "adgeMatrix"), identical(a[[2]], c(9, 12)),
              inherits(a[[3]], "adgeMatrix"),
              !any(c("package:Matrix", "package:amatrix") %in% search()))
  })
}
for (pkg in packages) library(pkg, character.only = TRUE)
stopifnot(("package:Matrix" %in% search()) == ("Matrix" %in% packages),
          ("package:amatrix" %in% search()) == ("amatrix" %in% packages))

# Deliberately unqualified. Matrix alone supplies the independent reference.
expressions <- quote({
  set.seed(99)
  M <- Matrix(matrix(rnorm(30), 10, 3), sparse = FALSE)
  S <- sparseMatrix(i = c(1, 2, 2, 3), j = c(1, 1, 2, 3), x = c(2, 4, 1, 3))
  A <- crossprod(S) + Diagonal(3)
  b <- matrix(1:6, 3, 2)
  H <- Matrix(matrix(c(0, 7, 1, 1, 2, 1, 0, 1, 1), 3L, 3L,
                     dimnames = list(row = letters[1:3], col = LETTERS[1:3])), sparse = FALSE)
  Y <- matrix(1:6 + 0, 3L, dimnames = list(row = letters[1:3], rhs = c("u", "v")))
  Q <- qr(H)
  D <- new("dgeMatrix", Dim = c(29L, 17L), x = as.double(seq_len(29L * 17L)),
           Dimnames = list(rows = as.character(seq_len(29L)), cols = NULL))
  Z <- sparse.model.matrix(~ 0 + f, data.frame(f = factor(rep(letters[1:3], 2))))
  v <- sparseVector(i = c(1L, 3L), x = c(1, 2), length = 6L)
  results <- list(
    dense = crossprod(M), sparse = A, solve = solve(A, b),
    dense_t = t(D), dense_tt = t(t(D)), dense_t_left = t(D) %*% D,
    dense_t_right = D %*% t(D), dense_t_gram = crossprod(t(D)),
    dense_divide = D / 3, scalar_divide = 7 / D, dense_ratio = D / D,
    sparse_divide = S / 2, sparse_reciprocal = 2 / S,
    dense_diag = diag(D, names = FALSE), sparse_diag = diag(S),
    dense_t_diag = diag(t(D), names = FALSE), create_diag = diag(x = 3),
    dense_inverse = solve(H), dense_rhs = solve(H, Y), vector_rhs = solve(H, Y[, 1L]),
    dense_qr = Q, dense_Q = qr.Q(Q), dense_R = qr.R(Q), dense_coef = qr.coef(Q, Y),
    dense_qy = qr.qy(Q, Y), dense_qty = qr.qty(Q, Y), dense_qr_solve = qr.solve(Q, Y),
    dense_fitted = qr.fitted(Q, Y), dense_resid = qr.resid(Q, Y),
    factor_solve = solve(Cholesky(A), b), det = det(A), norm = norm(A, "F"),
    scaled = 2 * S, product = M %*% S, inner = t(M) %*% M,
    design = Z, bind = cbind(Z, Z), subset = Z[, 1:2],
    bool = S %&% S, nnz = nnzero(A), row = rowSums(Z), mean = colMeans(M),
    triangle = triu(A), sparse_summary = summary(S), rank = rankMatrix(M),
    difference = diff(S), inverse = chol2inv(chol(A)), drop = drop(S[, 1, drop = FALSE]),
    diagonal = isDiagonal(Diagonal(3)), combined = bdiag(S, S), determinant = determinant(A),
    triplets = mat2triplet(S),
    perm = invPerm(c(3L, 1L, 2L)), sparse_format = formatSparseM(S),
    sequence = abIseq1(2L, 5L),
    head = head(S, 2L), tail = tail(S), format = format(S),
    prints = capture.output(print(S)), unname = unname(M), zap = zapsmall(M),
    compare = all.equal(S, S + 1e-14), toeplitz = toeplitz(v),
    factor_update = update(Cholesky(A), A, mult = 1),
    combined_vector = c.sparseVector(v, v), null_names = is.null.DN(S@Dimnames),
    replace_diagonal = { tmp <- S; diag(tmp) <- 5; tmp },
    symmetric_part = symmpart(S), skew_part = skewpart(S),
    force_symmetric = forceSymmetric(S, uplo = "L"),
    condition = rcond(crossprod(M)), sparse_lu = expand(lu(S)),
    kronecker = kronecker(S, Diagonal(2)), khatri_rao = KhatriRao(S, S),
    sparse_factor = fac2sparse(factor(c("a", "b", "b", "c"))),
    sparse_block = .bdiag(list(S, S)), sparse_diagonal = .sparseDiagonal(3L, x = c(1, 2, 3)),
    sparse_margin = rowSums(S, sparseResult = TRUE), drop_zeros = drop0(S - S),
    nearest = nearPD(as.matrix(A))$mat, packed = unpack(pack(forceSymmetric(as.matrix(A)))),
    pattern = which(S != 0, arr.ind = TRUE),
    logical_matrix = Matrix(as.matrix(S) > 0),
    matrix_market = {
      file <- tempfile(fileext = ".mtx")
      writeMM(S, file)
      tmp <- readMM(file)
      unlink(file)
      tmp
    }
  )
  api <- getNamespaceExports("Matrix")
  if (package_version(getNamespaceVersion("Matrix")) >= "1.6-0")
    results$dense_lu_solve <- solve(lu(H), Y)
  if ("rowScale" %in% api) results$row_scale <- rowScale(S, c(1, 2, 3))
  if ("colScale" %in% api) results$col_scale <- colScale(M, c(1, 2, 3))
  if ("dimScale" %in% api) results$both_scale <- dimScale(S, c(1, 2, 3), c(3, 2, 1))
  if ("invertPerm" %in% api) results$permutation <- invertPerm(c(3L, 1L, 2L))
  if ("Matrix.Version" %in% api) results$version <- Matrix.Version()
  if ("aggregateT" %in% api) results$aggregated <- aggregateT(as(S, "TsparseMatrix"))
  if ("signPerm" %in% api) results$sign <- signPerm(c(3L, 1L, 2L))
  if ("qr.X" %in% api) results$qr_reconstruct <- qr.X(qr(as(M, "CsparseMatrix")))
  results
})
results <- eval(expressions)
if (identical(packages, "Matrix")) {
  saveRDS(results, reference)
} else {
  expected <- readRDS(reference)
  compare_workflows <- function(observed) {
    stopifnot(identical(names(observed), names(expected)))
    for (name in names(expected)) {
      stopifnot(identical(class(observed[[name]]), class(expected[[name]])))
      check <- all.equal(observed[[name]], expected[[name]], tolerance = 1e-10)
      if (!isTRUE(check)) stop(name, " differs from Matrix alone: ", paste(check, collapse = ", "))
    }
  }
  compare_workflows(results)
  compare_workflows(with_amatrix(policy = "cpu", precision = "strict", keep_classes = TRUE,
                                 code = eval(expressions)))
  message("Class-preserving scope matched ", length(expected), " Matrix workflows")
}
message(paste(packages, collapse = " then "), " passed ", length(results), " workflows")
if (identical(packages, "Matrix")) {
  # The independent reference is already on disk. This process can now
  # exercise package startup with methods registered before amatrix.
  local({
    calls <- 0L
    setMethod("crossprod", c("dgeMatrix", "missing"), function(x, y) {
      calls <<- calls + 1L
      201L
    }, where = globalenv())
    setMethod("rowSums", "dgeMatrix", function(x, ...) {
      calls <<- calls + 1L
      202L
    }, where = globalenv())
    suppressPackageStartupMessages(library(amatrix))
    stopifnot(calls == 0L)
    x <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 2, 1, 3))
    f <- with_amatrix(keep_classes = TRUE, code = function(x) {
      list(crossprod(x), rowSums(x), x %*% x, t(x), x + x, solve(x))
    })
    stopifnot(identical(f(x)[1:2], list(201L, 202L)), calls == 2L)
    sig <- c("dgeMatrix", "dgeMatrix")
    setMethod("%*%", sig, function(x, y) 203L, where = globalenv())
    setMethod("t", "dgeMatrix", function(x) 204L, where = globalenv())
    setMethod("+", sig, function(e1, e2) 205L, where = globalenv())
    setMethod("solve", c("dgeMatrix", "missing"), function(a, b, ...) 206L,
              where = globalenv())
    setMethod("tcrossprod", c("dgeMatrix", "NULL"), function(x, y) 207L,
              where = globalenv())
    y <- NULL
    stopifnot(identical(f(x), as.list(201:206)), calls == 4L,
              identical(with_amatrix(keep_classes = TRUE, code = tcrossprod(x, y)), 207L))
    lazy <- with_amatrix(keep_classes = TRUE, code = function(z) {
      rowSums(z, na.rm = stop("unused flag"))
    })
    stopifnot(identical(lazy(x), 202L),
              identical(with_amatrix(keep_classes = TRUE, code =
                rowSums(x, na.rm = stop("unused flag"))), 202L), calls == 6L)
  })
  message("Cold and prepared scopes observed live Matrix operators")
}
if (identical(packages, c("Matrix", "amatrix"))) {
  # Retain only unread identifiers. They must not require a live namespace,
  # backend registry or input matrix when R finally asks for the strings.
  ids <- local({
    x <- adgeMatrix(matrix(1:16, 4L), mode = "exact")
    state <- get(".amatrix_state", asNamespace("amatrix"))
    expected <- paste0(state$session_id, ":am:", state$object_counter + 1:8)
    list(expected = expected, pending = lapply(1:8, function(i) (x %*% x)@object_id))
  })
  detach("package:amatrix", unload = TRUE, character.only = TRUE)
  invisible(gc())
  stopifnot(!"amatrix" %in% loadedNamespaces(),
            identical(rev(ids$pending), as.list(rev(ids$expected))),
            identical(colMeans(M), results$mean), identical(nnzero(A), results$nnz),
            isTRUE(all.equal(as.matrix(M %*% S), as.matrix(results$product))))
  message("Matrix dispatch survived unloading amatrix")
}
if (!identical(packages, "amatrix")) quit(save = "no")

# Check every export, including dot helpers, class definitions and method
# tables. amatrix adds methods, so compare table availability separately.
tables <- api[startsWith(api, ".__T__")]
public <- setdiff(api, tables)
missing_exports <- setdiff(api, getNamespaceExports("amatrix"))
if (length(missing_exports)) stop("Missing Matrix exports: ", paste(missing_exports, collapse = ", "))
# A name alone is insufficient. Masking a generic can change dispatch even
# when simple calls return the right answer.
mismatch <- public[!vapply(public, function(name) {
  identical(getExportedValue("amatrix", name), getExportedValue("Matrix", name))
}, logical(1))]
if (length(mismatch)) stop("Different Matrix bindings: ", paste(mismatch, collapse = ", "))
generics <- as.character(getGenerics(where = asNamespace("amatrix")))
stopifnot(all(sub(":[^:]+$", "", substring(tables, 7L)) %in% generics))
message("All ", length(public), " function and class bindings matched Matrix. ",
        length(tables), " S4 method tables available")

wrapped <- with_amatrix(policy = "cpu", precision = "strict", wrap = TRUE, code = {
  # Check the installed version's tolerances, triangular expansion, default
  # density choice and named general inputs before comparing operations.
  for (input in list(matrix(c(1, 2, 2 + 1e-15, 3), 2L), diag(4),
                     matrix(c(1, 2, 0, 3), 2L), matrix(c(0, 1, 0, 0, 0, 0), 2L),
                     matrix(1:6, 2L, dimnames = list(r = letters[1:2], c = LETTERS[1:3])))) {
    stopifnot(identical(amatrix_materialize_host(Matrix(input)), Matrix::Matrix(input)),
              identical(amatrix_materialize_host(Matrix(input, sparse = FALSE)),
                        Matrix::Matrix(input, sparse = FALSE)))
  }
  x <- Matrix(as.matrix(M), sparse = FALSE)
  y <- sparseMatrix(i = c(1, 2, 2, 3), j = c(1, 1, 2, 3), x = c(2, 4, 1, 3))
  stopifnot(is(x, "adgeMatrix"), is(y, "adgCMatrix"),
            identical(class(Diagonal(3)), class(Matrix::Diagonal(3))),
            identical(class(Matrix::Matrix(as.matrix(M), sparse = FALSE)), class(M)),
            isTRUE(all.equal(rowSums(x), Matrix::rowSums(M), tolerance = 1e-10)),
            isTRUE(all.equal(colMeans(y), Matrix::colMeans(amatrix_materialize_host(y)),
                             tolerance = 1e-10)),
            isTRUE(all.equal(as.matrix(crossprod(x)), as.matrix(Matrix::crossprod(M)),
                             tolerance = 1e-10)))
  x %*% y
})
stopifnot(is(wrapped, "adgeMatrix"), validObject(wrapped),
          isTRUE(all.equal(as.matrix(wrapped), as.matrix(results$product), tolerance = 1e-10)),
          identical(class(Matrix(as.matrix(M), sparse = FALSE)), class(M)))
message("Scoped dense and sparse constructors matched Matrix")

local({
  # Include first dispatch, repeated direct S4 calls and fresh scopes
  # against the same installed Matrix. Replacements can share the original
  # wrapper's id even when the values or the labels have changed.
  a <- new("dgeMatrix", x = c(1, 2, -3, 4, 5, 6), Dim = c(2L, 3L))
  x <- adgeMatrix(a, mode = "exact")
  sparse <- adgCMatrix(matrix(c(1, NA, 0, NaN, 2, -1), 2L), mode = "exact")
  host <- amatrix_materialize_host(sparse)
  for (fun in list(rowSums, colSums, rowMeans, colMeans)) {
    ref <- fun(a)
    for (k in seq_len(40L)) stopifnot(identical(fun(x), ref))
    stopifnot(identical(fun(sparse, TRUE, dims = stop("forced dims")), fun(host, TRUE)),
              identical(fun(sparse, TRUE, dims = stop("forced dims"), sparseResult = TRUE),
                        fun(host, TRUE, sparseResult = TRUE)))
    v <- fun(x)
    v[1L] <- -100
    other <- x
    other@x[1L] <- 8
    other@Dimnames <- list(letters[1:2], LETTERS[1:3])
    stopifnot(identical(fun(x), ref), identical(fun(other), fun(amatrix_materialize_host(other))),
              identical(fun(unserialize(serialize(x, NULL))), ref))
  }
  for (obj in list(a, as(a, "CsparseMatrix"), as.matrix(a))) {
    got <- with_amatrix(keep_classes = TRUE, code =
      list(rowSums(obj), v = colMeans(obj), crossprod(obj), v = tcrossprod(obj), obj))
    stopifnot(identical(got, list(rowSums(obj), v = colMeans(obj), crossprod(obj),
                                  v = tcrossprod(obj), obj)))
    z <- crossprod(obj)
    got <- with_amatrix(keep_classes = TRUE, code = {
      gram <- crossprod(obj)
      list(value = gram, cols = colMeans(gram))
    })
    stopifnot(identical(got, list(value = z, cols = colMeans(z))))
  }
  local({
    list <- function(x, ...) x
    stopifnot(identical(with_amatrix(keep_classes = TRUE,
                                     code = list(rowMeans(a), colMeans(undefined))),
                        rowMeans(a)))
  })
  b <- Matrix::t(a)
  h <- matrix(c(1L, NA_integer_, 2L, 3L, 0L, -4L), 2L,
              dimnames = list(letters[1:2], LETTERS[1:3]))
  w <- with_amatrix(policy = "cpu", precision = "strict", wrap = c("h", "x"), code = h)
  stopifnot(is(w, "adgeMatrix"), validObject(w), identical(as.matrix(w), 1.0 * h),
            identical(with_amatrix(wrap = "x", code = x), x),
            identical(with_amatrix(wrap = "a", code = rowSums(a)), rowSums(a)))
  w@x[1L] <- 8
  stopifnot(h[1L] == 1L)
  stopifnot(identical(with_amatrix(keep_classes = TRUE, code = a %*% b), a %*% b),
            identical(with_amatrix(policy = "cpu", precision = "strict", wrap = FALSE,
                                    keep_classes = TRUE, code = a %*% b), a %*% b),
            identical(with_amatrix(keep_classes = TRUE, code = rowSums(a)), rowSums(a)),
            identical(with_amatrix(policy = "cpu", precision = "strict", keep_classes = TRUE,
                                    code = colMeans(a)), colMeans(a)))
  msg <- tryCatch(with_amatrix(policy = "cpu", wrap = NA, keep_classes = stop("too early"),
                                code = a), error = conditionMessage)
  stopifnot(startsWith(msg, "wrap must"))
})
message("Direct S4 summaries and single-expression blocks matched Matrix")

local({
  d <- new("dgeMatrix", Dim = c(3L, 2L), x = c(NA, 2, 0, 5, 0, -1),
           Dimnames = list(rows = letters[1:3], cols = LETTERS[1:2]))
  for (original in list(d, as(d, "CsparseMatrix"))) {
    sparse <- is(original, "dgCMatrix")
    a <- if (sparse) adgCMatrix(original, mode = "exact") else adgeMatrix(original, mode = "exact")
    host <- amatrix_materialize_host(a)
    target <- class(original)[[1L]]
    for (f in list(rowSums, colSums, rowMeans, colMeans)) {
      stopifnot(identical(f(a, na.rm = TRUE), f(original, na.rm = TRUE)))
    }
    plain <- as(a, target)
    stopifnot(identical(host, original), validObject(plain),
              identical(attr(plain, "amatrix_metadata"),
                        getFromNamespace(".amatrix_extract_metadata", "amatrix")(a)))
    attr(plain, "amatrix_metadata") <- NULL
    stopifnot(identical(plain, original))
    plain@x[1L] <- -33
    host@x[1L] <- 22
    host@Dimnames[[1L]][1L] <- "changed"
    stopifnot(identical(amatrix_materialize_host(a), original), is.na(original@x[1L]),
              identical(plain@x[1L], -33), identical(original@Dimnames[[1L]], letters[1:3]))
    if (sparse) a@i[2L] <- 0L else a@Dimnames <- list(NULL, "short")
    stopifnot(inherits(try(as(a, target), silent = TRUE), "try-error"))
  }
})
message("Checked dense and sparse host coercions, independent writes and invalid slots")

existing <- with_amatrix(policy = "cpu", precision = "strict", wrap = c("M", "S", "b"), code = {
  stopifnot(is(M, "adgeMatrix"), is(S, "adgCMatrix"), is(b, "adgeMatrix"),
            validObject(M), validObject(S), validObject(b))
  list(as.matrix(M %*% S), as.matrix(M %*% b))
})
stopifnot(identical(class(M)[[1L]], "dgeMatrix"), identical(class(S)[[1L]], "dgCMatrix"),
          identical(b, matrix(1:6, 3, 2)),
          isTRUE(all.equal(existing[[1]], as.matrix(results$product), tolerance = 1e-10)),
          isTRUE(all.equal(existing[[2]], as.matrix(M) %*% b, tolerance = 1e-10)))
local({
  reads <- 0L
  makeActiveBinding("rowSums", function() {
    reads <<- reads + 1L
    matrix(seq_len(6L) + reads, 2L)
  }, environment())
  sums <- with_amatrix(policy = "cpu", wrap = "rowSums", code = rowSums(rowSums))
  stopifnot(identical(reads, 1L), identical(sums, c(12, 15)))
})
local({
  run <- function(qr = stop("unused qr"), rowMeans = stop("unused rowMeans")) {
    delayedAssign("colMeans", stop("unused colMeans"))
    rowSums <- matrix(seq_len(6L), 2L)
    keep <- with_amatrix(policy = "cpu", keep_classes = TRUE, code = rowSums(rowSums))
    wrap <- with_amatrix(policy = "cpu", wrap = TRUE, code = rowSums(rowSums))
    stopifnot(identical(keep, c(9, 12)), identical(wrap, keep))
  }
  run()
})
message("Named dense, sparse and base inputs matched Matrix")

local({
  # Exercise methods on amQR as well as Matrix's plain QR exports.
  a <- matrix(c(1, 4, 2, 2, 1, 0), 3L, dimnames = list(letters[1:3], LETTERS[1:2]))
  for (make in list(adgeMatrix, adgCMatrix)) {
    x <- make(a, mode = "exact")
    f <- qr(x)
    ref <- qr(amatrix_materialize_host(x))
    stopifnot(identical(amatrix_materialize_host(f), ref),
              identical(with_amatrix(wrap = TRUE, code = qr2rankMatrix(f)), Matrix::qr2rankMatrix(ref)))
    for (op in list(qr.qy, qr.qty, qr.fitted, qr.resid, qr.coef)) {
      stopifnot(isTRUE(all.equal(op(f, 1:3), op(ref, 1:3), tolerance = 1e-10)))
    }
    stopifnot(isTRUE(all.equal(as.matrix(qr.Q(f, Dvec = 1:2)),
                               as.matrix(qr.Q(ref, Dvec = 1:2)), tolerance = 1e-10)))
    if (is.qr(ref) || "qr.X" %in% api) {
      recon <- if (is.qr(ref)) base::qr.X(ref) else qr.X(ref)
      stopifnot(isTRUE(all.equal(qr.X(f), recon, tolerance = 1e-10)))
    }
    if (is.qr(ref)) {
      stopifnot(identical(as.matrix(qr.R(f, backPermute = stop("unused option forced"))),
                          Matrix::qr.R(ref, backPermute = stop("unused option forced"))))
      lapack <- qr(x, LAPACK = TRUE)
      stopifnot(is.qr(lapack), isTRUE(all.equal(base::qr.X(lapack), a, tolerance = 1e-10)))
    } else {
      stopifnot(identical(with_amatrix(wrap = TRUE, code = qrR(f)), Matrix::qrR(ref)))
      for (permute in c(FALSE, TRUE)) {
        get_r <- function(z) tryCatch(Matrix::qr.R(z, backPermute = permute),
                                      error = conditionMessage)
        stopifnot(identical(get_r(f), get_r(ref)))
      }
    }
  }
  system <- matrix(c(0, 3, 2, 1), 2L)
  factor <- am_lu_factor(system)
  for (b in list(c(1, 2), diag(2))) {
    stopifnot(isTRUE(all.equal(am_lu_solve(factor, b), base::solve(system, b), tolerance = 1e-10)))
  }
})
message("Wrapped QR consumers and pivoted LU solves matched Matrix")

# The triangular class, permutations and warnings depend on the installed
# Matrix version. Do not coerce the reference or compare only its @x slot.
local({
  a <- new("dgeMatrix", Dim = c(3L, 3L), x = c(8, 2, 1, 2, 6, 3, 1, 3, 7),
           Dimnames = list(rows = letters[1:3], cols = LETTERS[1:3]))
  observe <- function(expr) {
    warnings <- character()
    value <- tryCatch(withCallingHandlers(expr, warning = function(w) {
      warnings <<- c(warnings, conditionMessage(w))
      invokeRestart("muffleWarning")
    }), error = function(e) list(error = conditionMessage(e)))
    list(class = class(value), value = value, warnings = warnings)
  }
  run <- with_amatrix(keep_classes = TRUE, code = {
    function(x) list(observe(qr(x)), observe(qr(x, LAPACK = TRUE)),
                     observe(chol(x)), observe(chol2inv(chol(x))),
                     observe(lu(x)), observe(expand(lu(x))),
                     observe(Cholesky(x)), observe(BunchKaufman(x)),
                     observe(Schur(x, vectors = FALSE)), observe(qr.R(qr(x))),
                     observe(chol(x, pivot = TRUE)),
                     observe(Cholesky(x, perm = FALSE, LDL = FALSE, super = FALSE)),
                     observe(Cholesky(x, perm = FALSE, LDL = TRUE, super = FALSE)),
                     observe(Cholesky(x, perm = TRUE, LDL = FALSE, super = TRUE)),
                     observe(expand(Cholesky(x, perm = FALSE, LDL = FALSE, super = FALSE))),
                     observe(solve(Cholesky(x), diag(nrow(x)))), observe(Schur(x)))
  })
  reference <- run
  environment(reference) <- environment()
  # A second chol(..., pivot = TRUE) on an already cached dsCMatrix can
  # lose pivot and rank in Matrix 1.5-0. Start both sides independently.
  sparse <- as(a, "CsparseMatrix")
  symmetric <- forceSymmetric(a)
  compare <- function(got, expected) {
    for (i in seq_along(expected)) {
      stopifnot(identical(got[[i]]$class, expected[[i]]$class),
                identical(got[[i]]$warnings, expected[[i]]$warnings),
                isTRUE(all.equal(got[[i]]$value, expected[[i]]$value, tolerance = 1e-10)))
    }
  }
  for (m in list(a, sparse, symmetric, pack(symmetric), forceSymmetric(sparse),
                 forceSymmetric(sparse, uplo = "L"), triu(a), Diagonal(x = c(4, 3, 2)))) {
    snapshot <- serialize(m, NULL)
    x <- switch(class(m)[1L], dgCMatrix = adgCMatrix(m, mode = "exact"),
                dgeMatrix = adgeMatrix(m, mode = "exact"), NULL)
    if (!is.null(x)) compare(run(x), reference(unserialize(snapshot)))
    for (named in c(TRUE, FALSE)) {
      plain <- unserialize(snapshot)
      if (!named) dimnames(plain) <- list(NULL, NULL)
      control <- unserialize(serialize(plain, NULL))
      # Reuse each side independently to exercise both cold and cached
      # methods without letting a reference call populate amatrix's input.
      for (i in 1:2) compare(run(plain), reference(control))
    }
  }
  singleton <- new("dtpMatrix", Dim = c(1L, 1L), x = 3)
  stopifnot(identical(with_amatrix(keep_classes = TRUE, code = chol2inv(singleton)),
                      Matrix::chol2inv(singleton)))
  # Check every lane of the guard independently. DSPTRF can crash on
  # a NaN pivot, so never give a bad packed input to the reference.
  probe <- rep_len(c(0, -1, .Machine$double.xmax, -.Machine$double.xmax), 19L)
  finite <- get(".amatrix_all_finite", asNamespace("amatrix"))
  stopifnot(finite(probe))
  for (i in seq_along(probe)) for (bad in c(NA_real_, NaN, Inf, -Inf))
    stopifnot(!finite(replace(probe, i, bad)))
  packed_na <- new("dspMatrix", Dim = c(1L, 1L), x = NA_real_)
  blocked <- observe(with_amatrix(keep_classes = TRUE, code = BunchKaufman(packed_na)))
  stopifnot(is.list(blocked$value), grepl("non-finite", blocked$value$error, fixed = TRUE))
  x <- adgeMatrix(a, mode = "exact")
  ch <- amatrix_materialize_host(am_chol_factor(x))
  stopifnot(identical(class(ch), class(Matrix::chol(a))),
            isTRUE(all.equal(ch, Matrix::chol(a), tolerance = 1e-10)),
            identical(amatrix_materialize_host(am_lu_factor(x)), Matrix::lu(a)))
  # Pass factors created outside the block to this release's methods.
  # Some Matrix releases lack a determinant method for one or more of them.
  inspect <- with_amatrix(keep_classes = TRUE, code = {
    function(f) list(dim(f), dimnames(f), nrow(f), ncol(f), length(f),
                     observe(determinant(f, logarithm = TRUE)))
  })
  reference <- inspect
  environment(reference) <- environment()
  for (f in list(am_chol_factor(x), am_lu_factor(x), am_qr(x),
                 am_qr(adgCMatrix(a, mode = "exact")))) {
    stopifnot(identical(inspect(f), reference(amatrix_materialize_host(f))))
  }
  f <- am_chol_factor(x)
  t <- 3L  # A value in the caller must not mask a callable transpose.
  stopifnot(identical(with_amatrix(keep_classes = TRUE, code = {
    list(diag(f), rowSums(f), isTriangular(object = f, upper = TRUE),
         t, t(f), f[, 2L, drop = FALSE], f * 2, x - f)
  }), list(diag(ch), rowSums(ch), isTriangular(object = ch, upper = TRUE),
           3L, Matrix::t(ch), ch[, 2L, drop = FALSE], ch * 2, a - ch)))
  q <- am_qr(x)
  stopifnot(identical(with_amatrix(keep_classes = TRUE, code = q[]),
                      amatrix_materialize_host(q)[]))
  extract <- with_amatrix(keep_classes = TRUE, code = {
    function(v) list(v[, 1L, drop = FALSE], -v, v * 2, v + v)
  })
  for (v in list(x, adgCMatrix(a, mode = "exact"))) {
    m <- amatrix_materialize_host(v)
    stopifnot(identical(extract(v), list(m[, 1L, drop = FALSE], -m, m * 2, m + m)))
  }
})
message("Specialized factor classes, options and diagnostics matched Matrix")

# The placeholder must stay compact through a version-3 RDS round-trip
# even on hosts with no device backend installed.
deferred <- getFromNamespace("new_adgeMatrix_deferred", "amatrix")
slot_data <- deferred(c(257L, 129L), preferred_backend = "cpu")@x
wire <- serialize(slot_data, NULL, version = 3L)
stopifnot(length(wire) < 4096L, identical(unserialize(wire), rep(NaN, 257L * 129L)))
message("Compact deferred storage survived serialization")

local({
  # Exercise both vector orientations past the reference BLAS threshold
  # and an uneven split between arithmetic workers on the host OS.
  set.seed(71194)
  a <- new("dgeMatrix", Dim = c(39L, 37L), x = rnorm(39L * 37L))
  u <- rnorm(39L)
  v <- rnorm(37L)
  products <- function(x) lapply(list(x %*% v, crossprod(x, u), u %*% x,
                                      crossprod(u, x), tcrossprod(v, x)), as.matrix)
  stopifnot(isTRUE(all.equal(products(adgeMatrix(a, mode = "exact")), products(a),
                             tolerance = 1e-10)))
  a <- new("dgeMatrix", Dim = c(513L, 513L), x = rnorm(513L * 513L))
  a@x[c(1L, 131584L, 263169L)] <- c(NA_real_, Inf, NaN)
  x <- adgeMatrix(a, mode = "exact")
  stopifnot(identical((x * 3)@x, (a * 3)@x), identical((x + x)@x, (a + a)@x))
  expand <- with_amatrix(keep_classes = TRUE, code = function(m) as.matrix(m))
  for (storage in c("U", "L")) {
    sym <- new("dsyMatrix", Dim = a@Dim, x = a@x, uplo = storage)
    stopifnot(identical(expand(sym), as.matrix(sym)))
  }
  stats <- function() amatrix_memory_stats()$cpu_workspace
  if (.Platform$OS.type == "windows" && R.version$arch == "x86_64" &&
      is.null(getOption("amatrix.cpu_workspace_mb")))
    stopifnot(stats()$max_bytes == 64 * 1024^2)
  if (stats()$max_bytes >= 8 * 1024^2) {
    escaped <- (x * 5)@x
    gc()
    amatrix_gc()
    before <- stats()$reuses
    tmp <- x * 2
    rm(tmp)
    gc()
    live <- x * 4
    stopifnot(stats()$reuses > before, identical(live@x, (a * 4)@x),
              identical(escaped, (a * 5)@x), stats()$bytes <= stats()$max_bytes)
  }
})
message("Symmetric expansion and CPU workspace ownership passed")
message("Dense vector products and arithmetic matched Matrix")

# Wrapped results have distinct classes. Check validity, values, dimensions,
# names and error behavior against the same Matrix installation.
product <- function(f, x, y) {
  value <- tryCatch(f(x, y), error = identity)
  if (inherits(value, "error")) return(list(error = TRUE))
  if (isS4(value)) validObject(value)
  list(error = FALSE, value = as.matrix(value))
}
ops <- list(matmul = `%*%`, crossprod = crossprod, tcrossprod = tcrossprod)
checked <- 0L
for (make in list(adgeMatrix, adgCMatrix)) {
  for (n in 0:3) for (p in 0:3) {
    m <- matrix(seq_len(n * p) + 0, n, p,
                dimnames = list(letters[seq_len(n)], LETTERS[seq_len(p)]))
    x <- make(m, mode = "exact")
    h <- amatrix_materialize_host(x)
    for (op in names(ops)) for (k in 0:4) for (left in c(TRUE, FALSE)) {
      for (v in list(seq_len(k), setNames(as.double(seq_len(k)), letters[seq_len(k)]))) {
        run <- function(z) {
          if (left) product(ops[[op]], v, z) else product(ops[[op]], z, v)
        }
        check <- all.equal(run(x), run(h), tolerance = 1e-10)
        if (!isTRUE(check)) {
          stop(sprintf("%s %dx%d %s vector length %d, left %s, named %s: %s",
                       class(x), n, p, op, k, left, !is.null(names(v)), paste(check, collapse = ", ")))
        }
        checked <- checked + 1L
      }
    }
  }
}
message(checked, " wrapped vector products matched Matrix")

# Exercise compiled paths on the target platform, including odd panel
# widths, empty dimensions, both mixed products and multiword CSC output.
compare <- function(actual, expected) {
  if (isS4(actual)) validObject(actual)
  if (isS4(expected)) {
    stopifnot(is(actual, "sparseMatrix") == is(expected, "sparseMatrix"))
    actual <- as.matrix(actual)
    expected <- as.matrix(expected)
  }
  check <- all.equal(actual, expected, tolerance = 1e-10)
  if (!isTRUE(check)) stop(paste(check, collapse = ", "))
}
host <- amatrix_materialize_host
# Matrix changed its labelling conventions separately for inverses, solves
# and left-vector products. Use the loaded release for each comparison.
local({
  a <- new("dgeMatrix", Dim = c(2L, 2L), x = c(4, 2, 1, 5),
           Dimnames = list(rows = c("u", "v"), cols = c("a", "b")))
  x <- adgeMatrix(a, mode = "exact")
  for (op in list(crossprod, tcrossprod)) {
    for (result in list(op(x, a), op(a, x))) {
      stopifnot(is(result, "adgeMatrix"))
      compare(result, op(a, a))
    }
  }
  # Dense methods ignore dims, but the rules for extra arguments and
  # non-logical na.rm flags have changed between releases.
  outcome <- function(expr) tryCatch(expr, error = function(e) "error")
  missing <- a
  missing@x[1L] <- NA_real_
  wrapped <- adgeMatrix(missing, mode = "exact")
  for (f in list(rowSums, colSums, rowMeans, colMeans)) {
    stopifnot(identical(f(x, dims = stop("forced dims")), f(a)),
              identical(outcome(f(x, ignored = TRUE)), outcome(f(a, ignored = TRUE))),
              identical(outcome(f(wrapped, 1L)), outcome(f(missing, 1L))))
  }
  b <- matrix(1:4, 2L, dimnames = list(index = c("u", "v"), out = c("X", "Y")))
  for (v in list(1:2, c(first = 1, second = 2))) compare(v %*% x, v %*% a)
  for (v in list(1:2, c(first = 1, second = 2), c(first = TRUE, second = FALSE))) {
    answer <- solve(x, v)
    expected <- solve(a, v)
    stopifnot(is(answer, "adgeMatrix") == is(expected, "dgeMatrix"))
    compare(answer, expected)
  }
  compare(solve(x), solve(a))
  for (rhs in list(b, unname(b), a)) compare(solve(x, rhs), solve(a, rhs))
  compare(solve(x, x), solve(a, a))
})
message("Labelled dense vectors, inverses and systems matched Matrix")

# Include partial panels, narrow columns and rows, and both operand orders.
# The calling process compares one worker and the ordinary platform path.
local({
  set.seed(72841L)
  s <- Matrix::rsparsematrix(537L, 311L, nnz = 132019L)
  x <- adgCMatrix(s, mode = "exact")
  for (width in c(1L, 3L, 7L, 9L, 17L, 33L)) {
    h <- matrix(rnorm(ncol(s) * width), ncol(s))
    g <- matrix(rnorm(nrow(s) * width), nrow(s))
    a <- adgeMatrix(g, mode = "exact")
    at <- adgeMatrix(t(g), mode = "exact")
    b <- adgeMatrix(h, mode = "exact")
    bt <- adgeMatrix(t(h), mode = "exact")
    ref <- list(s %*% h, t(g) %*% s, crossprod(s, g), crossprod(g, s),
                tcrossprod(s, t(h)), tcrossprod(t(h), s))
    run <- function() list(x %*% b, at %*% x, crossprod(x, a), crossprod(a, x),
                           tcrossprod(x, bt), tcrossprod(bt, x))
    old <- options(amatrix.cpu_threads = 1L)
    serial <- tryCatch(run(), finally = options(old))
    result <- run()
    for (i in seq_along(ref)) {
      stopifnot(identical(result[[i]]@x, serial[[i]]@x))
      compare(result[[i]], ref[[i]])
    }
  }
})
message("36 mixed sparse products matched Matrix and serial execution")
local({
  h <- matrix(1:16 + 0, 4L, dimnames = list(rows = letters[1:4], cols = LETTERS[1:4]))
  s <- as(h * (h %% 3L == 1), "dgCMatrix")
  ints <- h
  storage.mode(ints) <- "integer"
  for (a in list(adgeMatrix(h, mode = "exact"), adgCMatrix(s, mode = "exact"))) {
    for (b in list(h, ints, h > 4L, as(h, "dgeMatrix"), s)) {
      for (op in ops) for (left in c(TRUE, FALSE)) {
        ref <- if (left) op(host(a), b) else op(b, host(a))
        ans <- if (left) op(a, b) else op(b, a)
        stopifnot(is(ans, "aMatrix"), validObject(ans), identical(ans@Dimnames, ref@Dimnames))
        compare(as.matrix(ans), as.matrix(ref))
      }
    }
  }
  h[1:3] <- c(NA_real_, NaN, Inf)
  a <- adgeMatrix(h, mode = "exact")
  for (op in ops) {
    compare(op(s, a), op(s, host(a)))
    compare(op(a, s), op(host(a), s))
  }
})
message("66 one-wrapped products matched Matrix, including implicit sparse zeros")
for (dims in list(c(0L, 2L, 3L), c(3L, 0L, 2L), c(1L, 1L, 1L),
                  c(3L, 4L, 7L), c(65L, 31L, 17L), c(257L, 9L, 33L))) {
  m <- dims[1L]
  k <- dims[2L]
  n <- dims[3L]
  u <- matrix(rnorm(m * k), m, k)
  v <- matrix(rnorm(k * n), k, n)
  u[abs(u) < 1] <- 0
  v[abs(v) < 1] <- 0
  for (left in list(adgeMatrix, adgCMatrix)) {
    x <- left(u, mode = "exact")
    h <- host(x)
    for (right in list(adgeMatrix, adgCMatrix)) {
      y <- right(v, mode = "exact")
      compare(x %*% y, h %*% host(y))
    }
    compare(x %*% rep(1, k), h %*% rep(1, k))
    compare(x * 2, h * 2)
    compare(2 * x, 2 * h)
    # Matrix 1.5-4.1 and 1.6-1.1 call DSYRK with an invalid leading
    # dimension for a zero-row dense input. Check the mathematical result
    # directly as well as checking Matrix on all other shapes.
    if (!m && is(x, "adgeMatrix")) {
      compare(as.matrix(crossprod(x)), base::crossprod(u))
    } else {
      compare(crossprod(x), crossprod(h))
    }
    for (f in list(tcrossprod, rowSums, colSums, rowMeans, colMeans)) {
      compare(f(x), f(h))
    }
    if (is(x, "adgeMatrix")) {
      compare(x + x, h + h)
      if (k) compare(x[, c(1L, k), drop = FALSE], h[, c(1L, k), drop = FALSE])
    }
  }
}
message("Dense, mixed and compressed operations matched Matrix")

for (n in c(1L, 2L, 31L, 32L, 33L, 65L, 95L, 96L, 129L, 257L)) {
  m <- matrix(rnorm(n * 17L), n, 17L)
  a <- adgeMatrix(m, mode = "exact")
  for (f in list(crossprod, tcrossprod)) {
    g <- f(a)
    ref <- f(m)
    if (nrow(g) >= 96L) {
      v <- rnorm(nrow(g))
      compare(g@x[[nrow(g)]], ref[nrow(g), 1L])
      compare(diag(g), diag(ref))
      compare(as.matrix(g[, 1:3]), ref[, 1:3])
      compare(as.matrix(g %*% v), ref %*% v)
      compare(rowSums(g), rowSums(ref))
      compare(colMeans(g), colMeans(ref))
      copy <- g
      copy@x[2L] <- -10
      stopifnot(copy@x[[2L]] == -10)
      compare(copy@x[[nrow(g) + 1L]], ref[1L, 2L])
      compare(as.matrix(unserialize(serialize(g, NULL))), ref)
    }
    result <- as.matrix(g)
    stopifnot(identical(result, t(result)), isTRUE(all.equal(result, ref, tolerance = 1e-10)))
  }
}
n <- 100000L
x <- adgCMatrix(sparseMatrix(i = seq_len(n), j = seq_len(n), x = rep(c(2, 3), n / 2)),
                 mode = "exact")
for (f in list(crossprod, tcrossprod, function(x) x %*% x, function(x) crossprod(x, x))) {
  y <- f(x)
  stopifnot(validObject(y), is(y, "adgCMatrix"), identical(y@p, x@p),
            identical(y@i, x@i), identical(y@x, x@x^2))
}
message("Dense Gram and 100000-by-100000 compressed sparse checks passed")

# Exercise the portable reference-BLAS route even on optimized runners. On a
# Mac, the default setting calls Accelerate for the larger of these products.
for (setting in list(NULL, "reference")) local({
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))
  old <- state$host_blas_class
  old_option <- options(amatrix.host_blas = setting)
  on.exit({
    state$host_blas_class <- old
    options(old_option)
  })
  state$host_blas_class <- "reference"
  make <- function(x) adgeMatrix(x, mode = "exact")
  compact <- make(matrix(rnorm(32L * 32L), 32L))
  compare(compact %*% compact, host(compact) %*% host(compact))
  left <- make(matrix(rnorm(36L * 33L), 36L))
  right <- make(matrix(rnorm(33L * 64L), 33L))
  compare(left %*% right, host(left) %*% host(right))
  a <- matrix(rnorm(133L * 257L), 133L)
  b <- matrix(rnorm(257L * 131L), 257L)
  x <- make(a)
  y <- make(b)
  compare(x %*% y, host(x) %*% host(y))
  compare(crossprod(make(t(a)), y), crossprod(host(make(t(a))), host(y)))
  compare(tcrossprod(x, make(t(b))), tcrossprod(host(x), host(make(t(b)))))
  compare(crossprod(x), crossprod(host(x)))
  compare(tcrossprod(x), tcrossprod(host(x)))
  stopifnot(identical(as.matrix(x), a), identical(as.matrix(y), b))
})
message("Blocked double products and partial panels matched Matrix")

local({
  for (n in c(4L, 8L, 12L, 16L)) {
    x <- new("dgeMatrix", Dim = c(n, n), x = as.double(seq_len(n * n)) / n)
    y <- new("dgeMatrix", Dim = c(n, 4L), x = rep(1, 4L * n))
    for (case in c("finite", "rounding", "underflow", "large", "missing")) {
      if (case == "rounding") {
        x@x <- ((seq_len(n * n) * 61L + 17L) %% 139L - 69L) / 37
        y@x <- ((seq_len(n * 4L) * 37L + 29L) %% 151L - 75L) / 19
      }
      if (case == "underflow") {
        x@x <- rep(-2^-1022, n * n)
        y@x <- rep(2^-1022, n * 4L)
      }
      if (case == "large") {
        x@x <- rep(rep_len(c(2^53, 1, -2^53, 2), n), each = n)
        y@x <- rep(1, n * 4L)
      }
      if (case == "missing") x@x[1:4] <- c(NA_real_, NaN, Inf, -Inf)
      expected <- x %*% y
      wrapped <- adgeMatrix(x, mode = "exact") %*% adgeMatrix(y, mode = "exact")
      plain <- with_amatrix(keep_classes = TRUE, code = x %*% y)
      compare(plain, expected)
      compare(wrapped, expected)
      stopifnot(identical(class(plain), class(expected)),
                identical(is.nan(wrapped@x), is.nan(expected@x)))
      if (case != "missing") {
        stopifnot(identical(plain@x, expected@x, num.eq = FALSE),
                  identical(wrapped@x, expected@x, num.eq = FALSE))
      }
    }
  }
})
message("Short products and cancellation matched Matrix")

# The narrow product uses ordinary double BLAS with transposed operands.
# Exercise its column-major layout even on machines with a different BLAS.
local({
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))
  old <- state$accelerate_narrow
  on.exit(state$accelerate_narrow <- old)
  state$accelerate_narrow <- TRUE
  a <- matrix(rnorm(1031L * 1037L), 1031L)
  b <- matrix(rnorm(1037L * 7L), 1037L, dimnames = list(NULL, letters[1:7]))
  x <- adgeMatrix(a, mode = "exact")
  y <- adgeMatrix(b, mode = "exact")
  compare(x %*% y, host(x) %*% host(y))
  compare(colMeans(x), colMeans(host(x)))
})
message("Narrow dense products and column reductions matched Matrix")

# A cold size floor must not override a forced backend or survive replacement.
local({
  old <- options(amatrix.optional_backends = FALSE, amatrix.uncalibrated_min_elements = 0,
                 amatrix.test.force = NULL)
  on.exit(options(old))
  small <- amatrix_test_backend(precision_modes = "fast")
  small$supports <- function(op, x, y = NULL) {
    isTRUE(getOption("amatrix.test.force")) || max(dim(x)) >= 32L
  }
  attr(small$supports, "amatrix.dense_min_dim") <- list(
    override = quote(amatrix.test.force), rowSums = 32L)
  replacement <- amatrix_test_backend(precision_modes = "fast")
  amatrix_with_test_backend({
    x <- adgeMatrix(matrix(1:4, 2L), backend = "mlx", precision = "fast")
    stopifnot(identical(rowSums(x), c(4, 6)), is.null(small$calls$rowSums))
    options(amatrix.test.force = TRUE)
    stopifnot(identical(rowSums(x), c(4, 6)), identical(small$calls$rowSums, 1L))
    options(amatrix.test.force = NULL)
    amatrix_with_test_backend({
      stopifnot(identical(rowSums(x), c(4, 6)), identical(replacement$calls$rowSums, 1L))
    }, backend = replacement, name = "mlx")
    stopifnot(identical(rowSums(x), c(4, 6)), identical(small$calls$rowSums, 1L))
  }, backend = small, name = "mlx")
})
message("Cold backend overrides and replacement passed")

# The first write must leave every other view, including its labels, intact.
# A read-only source should not need a second private array for that write.
local({
  set.seed(982)
  x <- matrix(rnorm(512L^2), 512L, dimnames = list(rows = as.character(1:512), cols = NULL))
  a <- adgeMatrix(x, mode = "exact")
  b <- a
  view <- as.matrix(a)
  if (isTRUE(capabilities("profmem"))) {
    log <- tempfile()
    on.exit(unlink(log))
    utils::Rprofmem(log, threshold = 8 * length(x) - 1)
    tryCatch(a@x[1L] <- 120, finally = utils::Rprofmem(NULL))
    stopifnot(length(grep("^[0-9]+ ", readLines(log, warn = FALSE))) <= 1L)
  } else a@x[1L] <- 120
  stopifnot(identical(a@x[1L], 120), identical(view, x), identical(as.matrix(b), x))
  edit <- view
  edit[1L] <- -3
  stopifnot(identical(view, x), identical(attributes(edit), attributes(x)),
            identical(unserialize(serialize(edit, NULL)), edit))
})
message("Independent host edits and dimension labels passed")

# Exercise workspace reuse even on platforms where it is opt-in. Holding
# only a numeric slot must prevent the next operation from overwriting it.
local({
  old <- options(amatrix.cpu_workspace_mb = 2, amatrix.optional_backends = FALSE)
  on.exit(options(old))
  gc()
  amatrix_gc()
  h <- matrix(rnorm(256L^2), 256L)
  x <- adgeMatrix(h, mode = "exact")
  saved_input <- h + 0
  h[1L] <- -500
  stopifnot(is.null(attributes(x@x)), identical(as.matrix(x), saved_input),
            identical(as.matrix(unserialize(serialize(x, NULL))), saved_input))
  h <- saved_input
  keep <- (x %*% x)@x
  base_copy <- as.matrix(x * 2)
  view <- as.matrix(x)
  view[1L] <- -900
  stopifnot(identical(as.matrix(x), h))
  other <- as.matrix(x)
  changed <- x
  changed@x[2L] <- 900
  stopifnot(identical(other, h), identical(unserialize(serialize(view, NULL)), view))
  g <- crossprod(x)
  saved <- serialize(g, NULL)
  rm(g)
  gc()
  stats <- amatrix_memory_stats()$cpu_workspace
  stopifnot(stats$buffers > 0L, stats$bytes <= stats$max_bytes)
  z <- x * 3
  stopifnot(amatrix_memory_stats()$cpu_workspace$reuses > stats$reuses)
  compare(keep, as.vector(h %*% h))
  stopifnot(identical(base_copy, h * 2))
  compare(as.matrix(unserialize(saved)), crossprod(h))
  amatrix_gc()
  stopifnot(amatrix_memory_stats()$cpu_workspace$bytes == 0)
  compare(as.matrix(z), h * 3)
})
message("CPU buffer reuse, aliases and serialization passed")

for (make in list(adgeMatrix, adgCMatrix)) {
  a <- make(matrix(1:6 + 0, 2, dimnames = list(rows = letters[1:2], cols = LETTERS[1:3])),
            mode = "exact")
  b <- make(matrix(1:6 + 0, 3), mode = "exact")
  compare(a %*% b, host(a) %*% host(b))
  compare(b %*% a, host(b) %*% host(a))
  compare(crossprod(a), crossprod(host(a)))
  compare(tcrossprod(a), tcrossprod(host(a)))
}
message("Product axis labels matched the installed Matrix")

# Tiny margins include names, empty dimensions, non-finite values and
# sparseResult. Match the installed S4 methods, even for named outputs.
for (n in c(1L, 2L, 4L, 8L, 16L, 32L)) {
  for (make in list(adgeMatrix, adgCMatrix)) {
    input <- matrix((seq_len(n * n) %% 7) - 2, n, n,
                    dimnames = list(paste0("r", seq_len(n)), paste0("c", seq_len(n))))
    for (value in c(1, NA_real_, Inf)) {
      input[1L, 1L] <- value
      a <- make(input, mode = "exact")
      h <- host(a)
      for (f in list(rowSums, colSums, rowMeans, colMeans)) {
        compare(f(a), f(h))
        compare(f(a, na.rm = TRUE), f(h, na.rm = TRUE))
        if (is(h, "sparseMatrix")) {
          expected <- f(h, sparseResult = TRUE)
          actual <- f(a, sparseResult = TRUE)
          stopifnot(identical(class(actual), class(expected)))
          compare(as.numeric(actual), as.numeric(expected))
        } else {
          # Matrix 1.5-4.1 rejects this argument on dense matrices.
          summarize <- function(z) tryCatch(f(z, sparseResult = TRUE), error = identity)
          expected <- summarize(h)
          actual <- summarize(a)
          if (inherits(expected, "error")) {
            stopifnot(inherits(actual, "error"), grepl("sparseResult", conditionMessage(expected)),
                      identical(conditionMessage(actual), conditionMessage(expected)))
          } else compare(actual, expected)
        }
      }
    }
  }
}
message("Tiny reductions and sparse results matched Matrix")

# The C implementation uses the platform's long double for accumulation.
# Exercise the streaming loop and overflow handling on each target ABI.
input <- matrix((1:289 %% 13) + 1, 17L, 17L)
ref <- input
for (i in seq_len(37L)) {
  ref <- ref / base::rowSums(ref)
  ref <- t(t(ref) / base::colSums(ref))
}
fit <- am_sinkhorn(input, mode = "exact", max_iter = 37L, tol = 0, return_info = TRUE)
stopifnot(identical(fit$backend, "cpu"), identical(fit$iterations, 37L),
          validObject(fit$result), is.finite(fit$row_error), is.finite(fit$col_error))
compare(as.matrix(fit$result), ref)
compare(as.matrix(am_sinkhorn(matrix(1e308, 2, 2), mode = "exact")), matrix(0.5, 2, 2))
message("Host normalization and diagnostics matched base R")

# On Windows, tools::R_user_dir() defaults to LOCALAPPDATA. A new cache
# location must invalidate both the R and native negative lookup.
if (.Platform$OS.type == "windows") local({
  Sys.unsetenv(c("R_USER_CACHE_DIR", "XDG_CACHE_HOME"))
  Sys.setenv(LOCALAPPDATA = tempfile("empty"))
  options(amatrix.optional_backends = FALSE)
  b <- amatrix_test_backend(precision_modes = "fast")
  amatrix_with_test_backend({
    x <- adgeMatrix(matrix(1:4, 2L), backend = "mlx", precision = "fast")
    stopifnot(identical(rowSums(x), c(4, 6)), is.null(b$calls$rowSums))
    Sys.setenv(LOCALAPPDATA = tempfile("calibrated"))
    path <- file.path(tools::R_user_dir("amatrix", "cache"), "calibration.rds")
    stopifnot(startsWith(path, Sys.getenv("LOCALAPPDATA")))
    dir.create(dirname(path), recursive = TRUE)
    saveRDS(list(version = "2", sys_hash = amatrix:::.amatrix_sys_hash(),
                 thresholds = list(mlx = list(rowSums = 0))), path)
    stopifnot(identical(rowSums(x), c(4, 6)), identical(b$calls$rowSums, 1L))
  }, backend = b, name = "mlx")
  message("Windows cache location changes honored")
})

# A matrix changed through a shared device handle can hold a valid
# downloaded copy in its environment and obsolete finite slots. Reproduce
# that state on CPU without needing a local accelerator.
local({
  control <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 1, 1, 2))
  x <- adgeMatrix(as.matrix(control) / 2, mode = "exact")
  current <- x@finalizer_env
  current$host_deferred <- TRUE
  current$host_x <- control
  observe <- function(f, v) tryCatch(f(v), error = conditionMessage)
  for (f in list(lu, Schur, function(x) Schur(x, FALSE), Cholesky, chol2inv,
                 expm, rcond, forceSymmetric, function(x) forceSymmetric(x, "L"),
                 symmpart, skewpart, function(x) pack(x, symmetric = TRUE),
                 triu, function(x) tril(x, -1L), function(x) band(x, -1L, 0L))) {
    actual <- observe(f, x)
    expected <- observe(f, control)
    stopifnot(identical(class(actual), class(expected)),
              isTRUE(all.equal(actual, expected, tolerance = 1e-10)))
  }
})
message("Direct Matrix factors and structured inputs used current host data")

# This worker exits immediately afterwards. Do not leave replacement
# methods in an interactive session or a subsequent compatibility check.
local({
  h <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 1, 1, 2))
  s <- as(h, "CsparseMatrix")
  f <- with_amatrix(keep_classes = TRUE, code = function(x) list(qr(x), lu(x), chol(x)))
  extra <- with_amatrix(keep_classes = TRUE, code = {
    function(x) list(chol2inv(x), BunchKaufman(x), Schur(x), Cholesky(x))
  })
  invisible(f(h))
  invisible(f(s))
  wrapped <- adgeMatrix(h, mode = "exact")
  invisible(Matrix::lu(wrapped))
  invisible(Matrix::Schur(wrapped))
  symmetric <- Matrix::forceSymmetric(s)
  factorize <- with_amatrix(keep_classes = TRUE, code = function(A) Cholesky(A))
  invisible(factorize(symmetric))
  setMethod("Cholesky", "dsCMatrix", function(A, ...) 108L, where = globalenv())
  stopifnot(identical(factorize(symmetric), 108L))
  triangle <- new("dtrMatrix", Dim = h@Dim, x = h@x)
  invert <- with_amatrix(keep_classes = TRUE, code = function(x) chol2inv(x))
  invisible(invert(triangle))
  setMethod("chol2inv", "dtrMatrix", function(x, ...) 109L, where = globalenv())
  stopifnot(identical(invert(triangle), 109L))
  setClass("schurNumeric", contains = "numeric", where = globalenv())
  setMethod("dim<-", "schurNumeric", function(x, value) stop("unexpected dim replacement"),
            where = globalenv())
  classed <- new("dgeMatrix", Dim = h@Dim, x = new("schurNumeric", h@x))
  expected <- Matrix::Schur(classed)
  stopifnot(validObject(classed),
            identical(with_amatrix(keep_classes = TRUE, code = Schur(classed)), expected))
  factor_packed <- with_amatrix(keep_classes = TRUE, code = function(x, ...) BunchKaufman(x, ...))
  packed <- Matrix::pack(Matrix::forceSymmetric(h))
  invisible(factor_packed(packed))
  # Check only the guard with non-finite storage. A numeric subclass can
  # redefine is.finite even though DSPTRF always reads the raw doubles.
  setClass("packedNumeric", contains = "numeric", where = globalenv())
  setMethod("is.finite", "packedNumeric", function(x) rep(TRUE, length(x)),
            where = globalenv())
  guard <- get(".amatrix_checked_bk_input", asNamespace("amatrix"))
  hidden <- new("packedNumeric", c(4, NaN, 4))
  for (cls in c("dspMatrix", "dppMatrix")) {
    obj <- new(cls, Dim = c(2L, 2L), x = hidden)
    stopifnot(validObject(obj), all(is.finite(obj@x)),
              tryCatch({ guard(obj); FALSE }, error = function(e)
                grepl("non-finite", conditionMessage(e), fixed = TRUE)))
  }
  setMethod("BunchKaufman", "dspMatrix", function(x, ...) 110L, where = globalenv())
  stopifnot(identical(factor_packed(packed), 110L))
  packed@x[1L] <- NA_real_
  stopifnot(identical(factor_packed(packed), 110L),
            identical(factor_packed(packed, warnSing = FALSE), 110L))
  if (packageVersion("Matrix") >= "1.6-0") {
    dense <- Matrix::forceSymmetric(h)
    upper <- with_amatrix(keep_classes = TRUE, code = function(x) chol(x))
    invisible(upper(dense))
    setAs("Cholesky", "dtrMatrix", function(from) {
      new("dtrMatrix", Dim = from@Dim, x = rep(42, prod(from@Dim)))
    }, where = globalenv())
    stopifnot(identical(upper(dense), Matrix::chol(dense)), upper(dense)@x[1L] == 42)
  }
  if (packageVersion("Matrix") >= "1.6-0") {
    decompose <- with_amatrix(keep_classes = TRUE, code = function(x) Schur(x))
    invisible(decompose(h))
    setMethod("triu", "matrix", function(x, k = 0, ...) stop("custom triu"),
              where = globalenv())
    stopifnot(identical(tryCatch(decompose(h), error = conditionMessage),
                        tryCatch(Matrix::Schur(h), error = conditionMessage)))
  }
  local({
    qr.dgeMatrix <- function(x, ...) 101L
    dense <- with_amatrix(keep_classes = TRUE, code = function(x) qr(x))
    stopifnot(identical(dense(h), Matrix::qr(h)), identical(dense(h), 101L))
  })
  for (x in list(h, s)) {
    cls <- class(x)[1L]
    setMethod("qr", cls, function(x, ...) 101L, where = globalenv())
    setMethod("lu", cls, function(x, ...) 102L, where = globalenv())
    setMethod("chol", cls, function(x, ...) 103L, where = globalenv())
    stopifnot(identical(f(x), list(Matrix::qr(x), Matrix::lu(x), Matrix::chol(x))),
              identical(f(x), list(101L, 102L, 103L)))
    setMethod("chol2inv", cls, function(x, ...) 104L, where = globalenv())
    setMethod("BunchKaufman", cls, function(x, ...) 105L, where = globalenv())
    # Older releases dispatch Schur on both x and the missing vectors
    # argument. An x-only replacement loses to the installed exact match.
    sig <- if (length(Matrix::Schur@signature) == 1L) cls else c(cls, "missing")
    setMethod("Schur", sig, function(x, vectors, ...) 106L, where = globalenv())
    setMethod("Cholesky", cls, function(A, ...) 107L, where = globalenv())
    stopifnot(identical(extra(x), list(Matrix::chol2inv(x), Matrix::BunchKaufman(x),
                                      Matrix::Schur(x), Matrix::Cholesky(x))),
              identical(extra(x), list(104L, 105L, 106L, 107L)))
    if (cls == "dgeMatrix") {
      stopifnot(identical(Matrix::lu(wrapped), 102L),
                identical(Matrix::chol2inv(wrapped), 104L),
                identical(Matrix::Schur(wrapped), 106L))
    }
  }
})
message("Retained functions observed live QR, LU, Cholesky, BunchKaufman and Schur methods")

# Verify ordinary host and device alias reads before replacing any scalar
# methods. The second pass also exercises the populated dispatch tables.
local({
  observe <- function(expr) {
    messages <- character()
    value <- tryCatch(withCallingHandlers(expr, warning = function(w) {
      messages <<- c(messages, conditionMessage(w))
      invokeRestart("muffleWarning")
    }), error = conditionMessage)
    list(value = value, messages = messages)
  }
  reductions <- list(sum, prod, min, max, range, mean, any, all)
  functions <- c(reductions, list(anyNA, is.na, is.nan, is.finite, is.infinite, nnzero,
                                  as.logical, as.integer, function(x) rep(x, each = 2L)))
  for (v in list(c(2, 0, -1, 3), c(1e308, 1e308, 0, 1), c(NA_real_, NaN, Inf, -Inf),
                 c(-0, 0, 1/3, 2/7), c(2^54, 1, -2^54, 7))) {
    h <- new("dgeMatrix", Dim = c(2L, 2L), x = v, Dimnames = list(rows = NULL, cols = c("a", "b")))
    fresh <- adgeMatrix(h, mode = "exact")
    alias <- adgeMatrix(matrix(0, 2L, 2L, dimnames = h@Dimnames), mode = "exact")
    current <- alias@finalizer_env
    current$host_deferred <- TRUE
    current$host_x <- h
    for (x in list(fresh, alias, fresh)) {
      for (g in functions) stopifnot(identical(observe(g(x)), observe(g(h))))
      for (g in reductions)
        stopifnot(identical(observe(g(x, na.rm = TRUE)), observe(g(h, na.rm = TRUE))))
    }
  }
  setMethod("mean", "dgeMatrix", function(x, ...) 201L, where = globalenv())
  setMethod("Summary", "dgeMatrix", function(x, ..., na.rm = FALSE) 202L, where = globalenv())
  setMethod("nnzero", "dgeMatrix", function(x, na.counted = NA) missing(na.counted),
            where = globalenv())
  setMethod("anyNA", "dgeMatrix", function(x, recursive = FALSE) missing(recursive),
            where = globalenv())
  setMethod("is.na", "dgeMatrix", function(x) 203L, where = globalenv())
  run <- function(x) list(mean(x), sum(x), anyNA(x), nnzero(x), anyNA(x, recursive = FALSE),
                          nnzero(x, na.counted = NA), is.na(x))
  stopifnot(identical(run(h), list(201L, 202L, TRUE, TRUE, FALSE, FALSE, 203L)),
            identical(run(h), run(fresh)), identical(run(h), run(alias)))
})
message("375 dense scalar and predicate comparisons and live overrides passed")
