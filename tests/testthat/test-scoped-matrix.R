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

test_that("existing inputs enter a scope once and use its device policy", {
  withr::local_options(amatrix.optional_backends = FALSE,
                       amatrix.uncalibrated_min_elements = 0)
  backend <- amatrix_test_backend(precision_modes = "fast")
  x <- Matrix::Matrix(matrix(1:6, 3, dimnames = list(letters[1:3], NULL)), sparse = FALSE)
  y <- matrix(1:4, 2, dimnames = list(NULL, c("one", "two")))
  s <- Matrix::sparseMatrix(i = 1:2, j = 2:1, x = c(3, 7))
  d <- Matrix::Diagonal(3)
  kept <- adgeMatrix(matrix(1:6, 3), mode = "exact")
  inputs <- list(x, y, s, d, kept)
  amatrix_with_test_backend({
    ans <- with_amatrix(policy = "mlx", precision = "fast",
                        wrap = c("x", "y", "s", "d", "kept"), code = {
      first <- x %*% y
      second <- x %*% y
      list(x, y, s, d, kept, first, second, Matrix(matrix(1:6, 3), sparse = FALSE))
    })
    expect_identical(backend$calls$matmul, 2L)
    expect_s4_class(ans[[1]], "adgeMatrix")
    expect_s4_class(ans[[2]], "adgeMatrix")
    expect_identical(ans[[1]]@preferred_backend, "mlx")
    expect_identical(ans[[2]]@precision, "fast")
    expect_s4_class(ans[[3]], "adgCMatrix")
    expect_identical(ans[[4]], d)
    expect_identical(ans[[5]], kept)
    expect_equal(as.matrix(ans[[6]]), as.matrix(x) %*% y)
    expect_equal(as.matrix(ans[[7]]), as.matrix(x) %*% y)
    expect_s4_class(ans[[8]], "adgeMatrix")
  }, backend = backend, name = "mlx")
  expect_identical(list(x, y, s, d, kept), inputs)
})

test_that("device discovery is shared only within each group of new inputs", {
  withr::local_options(amatrix.optional_backends = FALSE)
  backend <- amatrix_test_backend(precision_modes = "fast")
  probes <- 0L
  backend$available <- function() {
    probes <<- probes + 1L
    TRUE
  }
  amatrix_with_test_backend({
    a <- matrix(1:6, 2)
    b <- Matrix::Matrix(a, sparse = FALSE)
    s <- Matrix::Matrix(a, sparse = TRUE)
    d <- Matrix::Diagonal(3)
    probes <- 0L
    for (i in 1:2) {
      outputs <- with_amatrix(policy = "auto", precision = "fast", wrap = c("a", "b", "s"),
                              code = list(a, b, s))
      expect_true(all(vapply(outputs, function(z) z@preferred_backend == "mlx", logical(1L))))
      expect_identical(probes, i)
    }
    keep <- outputs[[1L]]
    with_amatrix(policy = "auto", precision = "fast", wrap = c("d", "keep"), code = NULL)
    expect_identical(probes, 2L)
  }, backend = backend, name = "mlx")
})

test_that("named Matrix inputs keep labels, factor caches and independent identities", {
  dn <- list(rows = c("a", "b"), columns = c("x", "y", "z"))
  a <- new("dgeMatrix", x = c(0, 1, 2, 3, 4, 0), Dim = c(2L, 3L), Dimnames = dn)
  b <- as(a, "CsparseMatrix")
  other <- a
  cached <- a
  cached@factors <- list(qr = base::qr(as.matrix(a)))
  vals <- with_amatrix(policy = "cpu", wrap = c("a", "b", "other", "cached"),
                       code = list(a, b, other, cached))
  for (i in seq_along(vals)) {
    expect_true(validObject(vals[[i]]))
    expect_identical(vals[[i]]@Dimnames, dn)
    expect_identical(vals[[i]]@preferred_backend, "cpu")
    expect_identical(as.matrix(vals[[i]]), as.matrix(a))
  }
  expect_identical(vals[[4L]]@factors, cached@factors)
  expect_identical(anyDuplicated(vapply(vals, slot, "", name = "object_id")), 0L)
})

test_that("grouped Matrix inputs preserve names, values and independent lifetimes", {
  a <- new("dgeMatrix", x = c(1, 2, 0, 4, 3, -1), Dim = c(2L, 3L),
           Dimnames = list(rows = c("a", "b"), columns = NULL))
  b <- as(a, "CsparseMatrix")
  originals <- rep(list(a, b), 6L)
  names(originals) <- paste0("value ", seq_along(originals))
  env <- list2env(originals, parent = environment())
  got <- eval(quote(with_amatrix(wrap = names(originals), policy = "cpu", code = {
    mget(names(originals), envir = environment())
  })), env)
  expect_identical(names(got), names(originals))
  expect_identical(anyDuplicated(vapply(got, slot, "", name = "object_id")), 0L)
  for (i in seq_along(got)) {
    expect_true(validObject(got[[i]]))
    expect_identical(amatrix_materialize_host(got[[i]]), originals[[i]])
    expect_identical(got[[i]]@policy, "cpu")
  }
  got[[1L]]@x[1L] <- 99
  expect_identical(got[[3L]]@x[1L], 1)
  expect_identical(a@x[1L], 1)
  # A mixed group leaves an already wrapped object's policy alone.
  old <- adgeMatrix(a, mode = "exact")
  pair <- with_amatrix(wrap = c("a", "old"), policy = "cpu", code = list(a, old))
  expect_identical(pair[[2L]], old)
  expect_identical(amatrix_materialize_host(pair[[1L]]), a)
})

test_that("named scopes resolve just the requested bindings and keep local assignments", {
  reads <- 0L
  makeActiveBinding("chosen", function() {
    reads <<- reads + 1L
    matrix(c(1, 2, 3, 4), 2)
  }, environment())
  makeActiveBinding("unrelated", function() stop("unexpected read"), environment())
  rowSums <- matrix(1:6, 2)
  ans <- with_amatrix(policy = "cpu", wrap = c("chosen", "rowSums"), code = {
    before <- chosen
    again <- with_amatrix(wrap = "chosen", code = chosen)
    sums <- rowSums(rowSums)
    rowSums <- NULL
    list(before, again, sums)
  })
  expect_identical(reads, 1L)
  expect_s4_class(ans[[1]], "adgeMatrix")
  expect_identical(ans[[1]], ans[[2]])
  expect_identical(ans[[3]], base::rowSums(rowSums))
  expect_identical(rowSums, matrix(1:6, 2))
  expect_error(with_amatrix(wrap = c("chosen", "chosen"), code = NULL), "input names")
  expect_error(with_amatrix(wrap = c("chosen", NA_character_), code = NULL), "input names")
  expect_identical(reads, 1L)
  `input 1` <- matrix(1:6, 2)
  expect_identical(with_amatrix(policy = "cpu", wrap = c(alias = "input 1"),
                                code = rowSums(`input 1`)), c(9, 12))
})

test_that("invalid named inputs and code errors restore the calling defaults", {
  old <- list(amatrix_default_policy(), amatrix_default_precision())
  x <- matrix(1, 1)
  bad <- structure(x, class = "custom")
  scalar <- 1
  for (names in list(character(), NA_character_, c("x", "x"), "")) {
    expect_error(with_amatrix(wrap = names, code = NULL), "input names")
  }
  for (name in c("bad", "scalar")) {
    expect_error(with_amatrix(policy = "cpu", precision = "fast", wrap = name, code = NULL),
                 paste0("wrap input '", name, "'"))
  }
  expect_error(with_amatrix(precision = "fast", wrap = "missing_matrix_input", code = NULL),
               "missing_matrix_input")
  expect_error(with_amatrix(precision = "fast", wrap = "x", code = stop("inside scope")),
               "inside scope")
  expect_identical(list(amatrix_default_policy(), amatrix_default_precision()), old)
  expect_identical(x, matrix(1, 1))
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

test_that("scoped products and margin shortcuts agree with ordinary dispatch", {
  h <- matrix(c(1, 2, 0, 4, 5, 6), 2, dimnames = list(letters[1:2], NULL))
  s <- Matrix::Matrix(h, sparse = TRUE)
  d <- Matrix::Matrix(h, sparse = FALSE)
  z <- with_amatrix(policy = "cpu", wrap = TRUE, code = {
    a <- Matrix(h, sparse = FALSE)
    b <- Matrix(h, sparse = TRUE)
    missing_values <- Matrix(h + c(NA_real_, 1), sparse = FALSE)
    list(rowSums(a), colSums(b), rowMeans(a), colMeans(b), rowSums(h),
         rowSums(b, sparseResult = TRUE), colMeans(missing_values, na.rm = TRUE),
         rowSums(d), h %*% t(h), a %*% rep(1, 3), b %*% t(a), crossprod(a),
         tcrossprod(b), crossprod(a, a), tcrossprod(a, a), crossprod(h),
         Matrix::rowSums(a), Matrix::crossprod(a))
  })
  ref <- list(rowSums(d), colSums(s), rowMeans(d), colMeans(s), rowSums(h),
              rowSums(s, sparseResult = TRUE), colMeans(h + c(NA_real_, 1), na.rm = TRUE),
              rowSums(d), h %*% t(h), d %*% rep(1, 3), s %*% t(d), crossprod(d),
              tcrossprod(s), crossprod(d, d), tcrossprod(d, d), crossprod(h),
              rowSums(d), crossprod(d))
  ordinary <- function(x) if (is(x, "Matrix")) as.matrix(x) else x
  expect_equal(lapply(z, ordinary), lapply(ref, ordinary), tolerance = 1e-10)
  expect_error(with_amatrix(wrap = TRUE, code = h %*% h), "conform")
})

test_that("scoped products and summaries honor user-defined functions", {
  rowSums <- function(x) "custom sums"
  crossprod <- function(x) "custom product"
  as.matrix <- function(x) "custom read"
  `%*%` <- function(x, y) "custom operator"
  expect_identical(with_amatrix(wrap = TRUE, code = {
    x <- Matrix(matrix(1:6, 2), sparse = FALSE)
    c(rowSums(x), crossprod(x), as.matrix(x), x %*% x)
  }), c("custom sums", "custom product", "custom read", "custom operator"))
})

test_that("scoped reads handle other classes and extra arguments through their methods", {
  a <- matrix(1:6, 2, dimnames = list(letters[1:2], NULL))
  s <- Matrix::Matrix(a, sparse = TRUE)
  d <- data.frame(a, row.names = LETTERS[1:2])
  z <- with_amatrix(policy = "cpu", wrap = c("a", "s"), code = {
    list(as.matrix(a), as.matrix(s), as.matrix(d, rownames.force = TRUE),
         as.matrix(Matrix::Diagonal(3)), as.matrix(t(a)))
  })
  expect_equal(z, list(a, as.matrix(s), as.matrix(d, rownames.force = TRUE),
                       diag(3), t(a)))
})

test_that("scoped Matrix inputs preserve structural and numerical storage choices", {
  set.seed(6180)
  general <- matrix(rnorm(16), 4L)
  named <- matrix(1:6, 2L, dimnames = list(rows = letters[1:2], cols = LETTERS[1:3]))
  # These almost equal entries must still produce symmetric storage.
  close <- matrix(c(1, 2 + 1e-15, 2, 3), 2L)
  lower <- general
  lower[upper.tri(lower)] <- 0
  for (data in list(general, named, unname(named), close, lower, t(lower), diag(3),
                    matrix(1, 1, 1), matrix(1:3, ncol = 1), matrix(1:3, nrow = 1),
                    matrix(numeric(), 0, 4), matrix(0, 3, 4), matrix(TRUE, 2, 3),
                    matrix(c(0, 1, 2, 0, 0, 1), 2), matrix(c(NA, Inf, -Inf, 2), 2))) {
    for (sp in list(NULL, TRUE, FALSE)) {
      ref <- Matrix::Matrix(data, sparse = sp)
      out <- with_amatrix(policy = "cpu", wrap = TRUE, code = Matrix(data, sparse = sp))
      expect_identical(amatrix_materialize_host(out), ref)
      expect_identical(is(out, "adgeMatrix"), is(ref, "dgeMatrix"))
      expect_identical(is(out, "adgCMatrix"), is(ref, "dgCMatrix"))
    }
  }
  with_amatrix(policy = "cpu", wrap = TRUE, code = {
    expect_identical(amatrix_materialize_host(Matrix(named)), Matrix::Matrix(named))
    expect_identical(amatrix_materialize_host(Matrix(sparse = FALSE, data = general)),
                     Matrix::Matrix(general, sparse = FALSE))
    expect_identical(amatrix_materialize_host(Matrix(1:6, 2, 3, TRUE, NULL, FALSE)),
                     Matrix::Matrix(1:6, 2, 3, TRUE, NULL, FALSE))
    expect_identical(amatrix_materialize_host(Matrix(named, dimnames = list(NULL, NULL))),
                     Matrix::Matrix(named, dimnames = list(NULL, NULL)))
  })
})

test_that("repeated scopes resolve the current caller and isolate assignments", {
  make <- function() with_amatrix(wrap = TRUE, code = {
    x <- Matrix(matrix(1:6, 2), sparse = FALSE)
    list(x, rowSums(x))
  })
  ordinary <- make()
  expect_s4_class(ordinary[[1]], "adgeMatrix")
  rowSums <- function(x) "masked"
  expect_identical(make()[[2]], "masked")
  rowSums <- 42
  expect_identical(make()[[2]], ordinary[[2]])
  outer <- with_amatrix(wrap = TRUE, code = {
    Matrix <- function(...) "outer"
    with_amatrix(wrap = TRUE, code = Matrix(1))
  })
  expect_identical(outer, "outer")
  expect_s4_class(make()[[1]], "adgeMatrix")
})

test_that("scope exit restores changes made by the expression and partial setup", {
  before <- c(amatrix_default_policy(), amatrix_default_precision())
  with_amatrix(wrap = TRUE, code = {
    amatrix_set_default_policy("cpu")
    amatrix_set_default_precision("fast")
    expect_error(with_amatrix(policy = "auto", precision = "invalid", code = NULL),
                 class = "amatrix_bad_arg")
    expect_identical(c(amatrix_default_policy(), amatrix_default_precision()), c("cpu", "fast"))
  })
  expect_identical(c(amatrix_default_policy(), amatrix_default_precision()), before)
})

test_that("invalid defaults cannot change a scope or the surrounding session", {
  before <- c(amatrix_default_policy(), amatrix_default_precision())
  for (bad in list(1L, character(), NA_character_, "", c("auto", "cpu"), c("strict", "fast"))) {
    expect_error(with_amatrix(policy = bad, code = NULL), class = "amatrix_bad_arg")
    expect_error(with_amatrix(precision = bad, code = NULL), class = "amatrix_bad_arg")
  }
  expect_identical(c(amatrix_default_policy(), amatrix_default_precision()), before)
})

test_that("locked package bindings are checked afresh before a scoped calculation", {
  env <- new.env(parent = baseenv())
  attr(env, "name") <- "package:amatrixTestMask"
  env$run <- with_amatrix
  env$Matrix <- function(x) "first"
  lockBinding("Matrix", env)
  call <- quote(run(wrap = TRUE, code = Matrix(1)))
  expect_identical(eval(call, env), "first")

  unlockBinding("Matrix", env)
  rm("Matrix", envir = env)
  reads <- 0L
  makeActiveBinding("Matrix", function() {
    reads <<- reads + 1L
    function(x) "active"
  }, env)
  lockBinding("Matrix", env)
  expect_identical(eval(call, env), "active")
  # The ordinary lookup reads the active binding to resolve the mask,
  # and evaluating the expression reads the binding again.
  expect_identical(reads, 2L)
})
