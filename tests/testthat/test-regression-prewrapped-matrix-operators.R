# Mote bd-01MB1FSEZAS6P76XBY7R3VYX9J. No RNG. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. 3 x 2 dense and compressed sparse, strict CPU, cold.
# At 520266d existing wrappers leaked their classes through [ and arithmetic.
.prewrapped_matrices <- function(named) {
  a <- new("dgeMatrix", Dim = c(3L, 2L), x = c(1, 0, 3, 4, 0, 2))
  if (named) dimnames(a) <- list(rows = letters[1:3], cols = LETTERS[1:2])
  list(dense = a, sparse = as(a, "CsparseMatrix"))
}

test_that("prewrapped dense and sparse matrices yield ordinary subsets", {
  extract <- with_amatrix(keep_classes = TRUE, code = {
    function(x) list(x[], x[1:2, 1:2], x[, 2L], x[, 2:1, drop = FALSE],
                     x[, 1L, drop = FALSE], x[1L, ], x[2:4])
  })
  plain <- extract
  environment(plain) <- environment()
  for (named in c(FALSE, TRUE)) for (m in .prewrapped_matrices(named)) {
    x <- if (is(m, "dgCMatrix")) adgCMatrix(m, mode = "exact") else adgeMatrix(m, mode = "exact")
    expect_identical(extract(x), plain(m))
    expect_identical(amatrix_materialize_host(x), m)
  }
})

test_that("arithmetic honors Matrix storage for mixed and prewrapped inputs", {
  ops <- with_amatrix(keep_classes = TRUE, code = {
    function(x, y) list(x + y, x - y, x * y, x / y, -x, +x, x * 0.5,
                        x / 2, 2 - x, x + 1, 3 * x, 1 / x)
  })
  plain <- ops
  environment(plain) <- environment()
  for (named in c(TRUE, FALSE)) {
    pair <- .prewrapped_matrices(named)
    z <- list(adgeMatrix(pair$dense, mode = "exact"), adgCMatrix(pair$sparse, mode = "exact"))
    for (i in 1:2) for (j in 1:2) {
      x <- z[[i]]
      y <- z[[j]]
      ref <- plain(pair[[i]], pair[[j]])
      expect_identical(ops(x, y), ref)
      expect_identical(ops(x, pair[[j]]), ref)
      expect_identical(ops(pair[[i]], y), ref)
    }
  }
})

# Fast precision, recording GPU. Returning an ordinary class must not
# release, replace or bypass an input that already lives on the device.
test_that("wrapped dense arithmetic keeps its borrowed device inputs", {
  calls <- new.env(parent = emptyenv())
  driver <- make_recording_backend(calls, supported_ops = "ewise", precision_modes = "fast")
  withr::local_options(list(amatrix.uncalibrated_min_elements = 0))
  amatrix_with_test_backend({
    h <- .prewrapped_matrices(TRUE)$dense
    x <- amatrix_bind_resident(adgeMatrix(h, backend = "mlx", precision = "fast"), "mlx")
    on.exit(amatrix_release_resident(x), add = TRUE)
    before <- amatrix_residency_info(x)
    got <- with_amatrix(precision = "fast", keep_classes = TRUE, code = {
      list(x + x, x * 3, x - 2, x / 2)
    })
    expected <- list(h + h, h * 3, h - 2, h / 2)
    expect_identical(lapply(got, class), lapply(expected, class))
    expect_equal(got, expected, tolerance = 1e-4)
    expect_identical(calls$ewise_resident, 4L)
    expect_identical(amatrix_residency_info(x), before)
  }, backend = driver, name = "mlx")
})

test_that("device-only operands do not expose their placeholder during a Matrix operation", {
  calls <- new.env(parent = emptyenv())
  driver <- make_recording_backend(calls, supported_ops = "ewise", precision_modes = "fast")
  withr::local_options(list(amatrix.uncalibrated_min_elements = 0))
  amatrix_with_test_backend({
    h <- .prewrapped_matrices(FALSE)$dense
    x <- new_adgeMatrix_deferred(dim(h), preferred_backend = "mlx", precision = "fast")
    key <- .amatrix_next_resident_key("mlx")
    driver$resident_store(key, h)
    .amatrix_bind_resident(x, "mlx", key)
    on.exit(amatrix_release_resident(x), add = TRUE)
    got <- with_amatrix(precision = "fast", keep_classes = TRUE, code = {
      list(x + x, h - x, x * h)
    })
    expect_equal(got, list(h + h, h - h, h * h), tolerance = 1e-4)
    expect_identical(calls$ewise_resident, 3L)
    expect_true(driver$resident_has(key))
    expect_identical(with_amatrix(keep_classes = TRUE, code = x[, 1L, drop = FALSE]),
                     h[, 1L, drop = FALSE])
    expect_true(driver$resident_has(key))
  }, backend = driver, name = "mlx")
})
