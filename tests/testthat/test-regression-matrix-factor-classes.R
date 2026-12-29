# Mote bd-01MB16ZZ1DR8P78T9ZMHM08S4B. No RNG. R 4.5.1,
# aarch64-apple-darwin20, Matrix 1.7-3. Cold, strict CPU. General
# dense and CSC 3 x 3 inputs, then 5 x 3 inputs with a precomputed QR.
# keep_classes returned amQR and general wrapped matrices even when the
# matching Matrix operation produced sparseQR, qr or a triangular factor.
.factor_outcome <- function(expr) {
  # Matrix 1.5 warns about sparse row permutations in qr.R().
  messages <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = messages)
}

test_that("the class-preserving scope accepts previously wrapped matrices", {
  a <- new("dgeMatrix", Dim = c(3L, 3L),
           x = c(8, 2, 1, 2, 6, 3, 1, 3, 7),
           Dimnames = list(letters[1:3], letters[1:3]))
  operations <- function(x) {
    list(qr = qr(x), chol = chol(x), lu = lu(x), gram = crossprod(x),
         tgram = tcrossprod(x), inverse = solve(x), q = qr.Q(qr(x)),
         r = qr.R(qr(x)), chol_inverse = chol2inv(chol(x)))
  }
  run <- with_amatrix(keep_classes = TRUE, code = {
    f <- operations
    environment(f) <- environment()
    f
  })
  for (m in list(a, as(a, "CsparseMatrix"))) {
    x <- if (is(m, "dgCMatrix")) adgCMatrix(m, mode = "exact") else
      adgeMatrix(m, mode = "exact")
    actual <- .factor_outcome(run(x))
    oracle <- .factor_outcome(operations(m))
    expect_identical(actual$warnings, oracle$warnings)
    got <- actual$value
    expected <- oracle$value
    for (key in names(got)) {
      expect_identical(class(got[[key]]), class(expected[[key]]), info = key)
      expect_identical(dimnames(got[[key]]), dimnames(expected[[key]]), info = key)
      # Matrix 1.5-0 can reject its own denseLU Dimnames slot.
      if (isS4(got[[key]])) {
        expect_identical(validObject(got[[key]], test = TRUE),
                         validObject(expected[[key]], test = TRUE), info = key)
      }
      expect_equal(got[[key]], expected[[key]], tolerance = 1e-10, info = key)
    }
    expect_s3_class(am_qr(x), "amQR")
    expect_s3_class(qr(x), "amQR")
  }
})

test_that("class-preserving QR helpers understand existing amatrix factors", {
  a <- new("dgeMatrix", Dim = c(5L, 3L),
           x = c(1, 2, 0, 1, 0, 3, 1, 2, 4, 0, 0, 2, 3, 1, 6),
           Dimnames = list(letters[1:5], LETTERS[1:3]))
  y <- matrix(as.double(1:10), 5L, dimnames = list(letters[1:5], c("u", "v")))
  helpers <- function(f, y) {
    list(qr.Q(f), qr.R(f), qr.Q(f, complete = TRUE), qr.R(f, complete = TRUE),
         qr.qty(f, y), qr.qy(f, y), qr.coef(f, y), qr.fitted(f, y), qr.resid(f, y))
  }
  run <- with_amatrix(keep_classes = TRUE, code = {
    f <- helpers
    environment(f) <- environment()
    f
  })
  for (m in list(a, as(a, "CsparseMatrix"))) {
    x <- if (is(m, "dgCMatrix")) adgCMatrix(m, mode = "exact") else
      adgeMatrix(m, mode = "exact")
    factor <- am_qr(x)
    ref <- Matrix::qr(m)
    got <- .factor_outcome(run(factor, y))
    expected <- .factor_outcome(helpers(ref, y))
    expect_identical(got$warnings, expected$warnings)
    expect_identical(lapply(got$value, class), lapply(expected$value, class))
    expect_equal(got$value, expected$value, tolerance = 1e-10)
    expect_identical(with_amatrix(keep_classes = TRUE, code = qr2rankMatrix(factor)),
                     Matrix::qr2rankMatrix(ref))
    if (is(ref, "sparseQR")) {
      expect_identical(with_amatrix(keep_classes = TRUE, code = qrR(factor)),
                       Matrix::qrR(ref))
    }
    expect_identical(amatrix_materialize_host(factor), ref)
  }
})

# Same setup, mixed row/column names. Cached amLU discarded the axis names
# and the host conversion returned both amLU and amChol unchanged.
test_that("materializing a dense factor returns the installed Matrix class", {
  for (dn in list(list(NULL, NULL), list(rows = letters[1:3], cols = LETTERS[1:3]))) {
    h <- new("dgeMatrix", Dim = c(3L, 3L), Dimnames = dn,
             x = c(8, 2, 1, 2, 6, 3, 1, 3, 7))
    x <- adgeMatrix(h, mode = "exact")
    ch <- am_chol_factor(x)
    l <- am_lu_factor(x)
    c0 <- Matrix::chol(h)
    l0 <- Matrix::lu(h)
    expect_identical(class(amatrix_materialize_host(ch)), class(c0))
    expect_identical(dimnames(amatrix_materialize_host(ch)), dimnames(c0))
    expect_equal(amatrix_materialize_host(ch), c0, tolerance = 1e-10)
    expect_identical(amatrix_materialize_host(l), l0)
    expect_identical(l@lu, l0)
    expect_equal(with_amatrix(keep_classes = TRUE, code = chol2inv(ch)),
                 Matrix::chol2inv(c0), tolerance = 1e-10)
    expect_equal(am_lu_solve(l, c(1, 2, 3)), base::solve(as.matrix(h), c(1, 2, 3)))
  }
})

# Recording GPU, fast, pre-existing resident 3 x 3, no seed. Adapting the
# return class of a Gram product must not download and refactor its input.
test_that("ordinary product classes preserve the input's live device binding", {
  calls <- new.env(parent = emptyenv())
  b <- make_recording_backend(calls, supported_ops = c("matmul", "crossprod", "tcrossprod"),
                              precision_modes = "fast")
  withr::local_options(list(amatrix.uncalibrated_min_elements = 0))
  amatrix_with_test_backend({
    ref <- new("dgeMatrix", Dim = c(3L, 3L), x = c(8, 2, 1, 2, 6, 3, 1, 3, 7))
    x <- amatrix_bind_resident(adgeMatrix(ref, backend = "mlx", precision = "fast"), "mlx")
    on.exit(amatrix_release_resident(x), add = TRUE)
    before <- amatrix_residency_info(x)
    expect_true(before$live)
    got <- with_amatrix(precision = "fast", keep_classes = TRUE, code = {
      list(x %*% x, crossprod(x), tcrossprod(x))
    })
    expected <- list(ref %*% ref, crossprod(ref), tcrossprod(ref))
    expect_identical(lapply(got, class), lapply(expected, class))
    expect_equal(got, expected, tolerance = 1e-4)
    expect_identical(calls$matmul_resident, 1L)
    expect_identical(calls$crossprod_resident, 1L)
    expect_identical(calls$tcrossprod_resident, 1L)
    expect_identical(amatrix_residency_info(x), before)
  }, backend = b, name = "mlx")
})

test_that("class-preserving helpers also accept reused or older dense LU factors", {
  h <- new("dgeMatrix", Dim = c(3L, 3L), Dimnames = list(letters[1:3], LETTERS[1:3]),
           x = c(8, 2, 1, 2, 6, 3, 1, 3, 7))
  l <- am_lu_factor(h)
  l@lu@Dimnames <- list(NULL, NULL)
  oracle <- Matrix::lu(h)
  expect_identical(amatrix_materialize_host(l), oracle)
  expect_identical(l@lu@Dimnames, list(NULL, NULL))
  if (packageVersion("Matrix") >= "1.6-0") {
    b <- matrix(seq_len(6L) + 0, nrow = 3L)
    expect_equal(with_amatrix(keep_classes = TRUE, code = solve(l, b)),
                 Matrix::solve(oracle, b), tolerance = 1e-10)
  }
  observe <- function(expr) tryCatch(expr, error = conditionMessage)
  for (h in list(new("dgeMatrix"), new("dgeMatrix", Dim = c(1L, 1L), x = NA_real_))) {
    expect_identical(observe(amatrix_materialize_host(am_lu_factor(h))),
                     observe(Matrix::lu(h, warnSing = FALSE)))
  }
})

test_that("Matrix expansion helpers can consume a previously computed LU", {
  h <- new("dgeMatrix", Dim = c(3L, 3L), Dimnames = list(letters[1:3], LETTERS[1:3]),
           x = c(0, 2, 1, 2, 6, 3, 1, 3, 7))
  f <- am_lu_factor(h)
  oracle <- Matrix::lu(h)
  compare <- function(code) tryCatch(.factor_outcome(code), error = conditionMessage)
  scoped <- with_amatrix(keep_classes = TRUE, code = {
    function(x) {
      out <- list(compare(expand(x)))
      if ("expand1" %in% getNamespaceExports("Matrix"))
        out <- c(out, list(compare(expand1(x, "L")), compare(expand2(x))))
      out
    }
  })
  reference <- scoped
  environment(reference) <- environment()
  expect_identical(scoped(f), reference(oracle))
})

# Recording GPU, fast, 3 x 3 SPD with different axis labels, no RNG.
test_that("fast dense chol can use the device with a native triangular result", {
  calls <- new.env(parent = emptyenv())
  driver <- make_recording_backend(calls, supported_ops = "chol", precision_modes = "fast")
  driver$chol_resident <- function(a_key, out_key) {
    calls$keys <- c(a_key, out_key)
    z <- unname(base::chol(driver$resident_materialize(a_key)))
    driver$resident_store(out_key, z)
    z
  }
  withr::local_options(list(amatrix.uncalibrated_min_elements = 0))
  m <- new("dgeMatrix", Dim = c(3L, 3L), Dimnames = list(rows = letters[1:3], cols = LETTERS[1:3]),
           x = c(8, 2, 1, 2, 6, 3, 1, 3, 7))
  amatrix_with_test_backend({
    got <- with_amatrix(precision = "fast", policy = "mlx", keep_classes = TRUE, code = chol(m))
    expect_equal(got, Matrix::chol(m), tolerance = 1e-4)
    expect_identical(class(got), class(Matrix::chol(m)))
    expect_length(calls$keys, 2L)
    expect_false(any(vapply(calls$keys, driver$resident_has, logical(1))))
    # Also reproduced with native MLX, 256 x 256, seed 29 on R 4.5.1.
    x <- adgeMatrix(m, precision = "fast", backend = "mlx")
    direct <- am_chol(x)
    expect_identical(dimnames(direct), dimnames(Matrix::chol(m)))
    amatrix_release_resident(direct)
    f <- am_chol_factor(x)
    on.exit(amatrix_release_resident(x), add = TRUE)
    expect_identical(dimnames(amatrix_materialize_host(f)), dimnames(Matrix::chol(m)))
    expect_identical(dimnames(as.matrix(f)), dimnames(Matrix::chol(m)))
  }, backend = driver, name = "mlx")
})
