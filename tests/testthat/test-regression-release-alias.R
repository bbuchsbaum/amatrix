# Mote bd-01MAW7TVZNBYY4DMCE5CK6DT3R. Deterministic, no random seed.
# 2 x 3 dense and 2 x 2 sparse. Recording backend, strict, resident -> host/CPU.
# R 4.5.1, aarch64-apple-darwin20.
test_that("a mutated resident alias keeps the latest values after release", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()), inplace = TRUE)
  with_registered_backend("release_alias", b, {
    m <- matrix(1:6 + 0, 2L, dimnames = list(letters[1:2], LETTERS[1:3]))
    x <- amatrix_bind_resident(adgeMatrix(m, mode = "exact"), "release_alias")
    h <- resident_handle(x, backend = "release_alias")
    am_ewise_inplace(h, 7, "+")
    expect_equal(as.matrix(x), m + 7)
    am_sweep_inplace(h, 1L, c(2, 3), "*")
    updated <- (m + 7) * c(2, 3)
    expect_true(amatrix_release_resident(x))
    expect_equal(as.matrix(x), updated)
    expect_identical(.amatrix_dense_slot_matrix(x), updated)
    expect_equal(as.matrix(x %*% rep(1, 3)), updated %*% rep(1, 3))
    expect_equal(rowSums(x), rowSums(updated))
    expect_equal(as.matrix(unserialize(serialize(x, NULL))), updated)
  })
})

test_that("the last matrix alias owns the device key across release and GC", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()), inplace = FALSE)
  with_registered_backend("shared_alias", b, {
    m <- matrix(1:6 + 0, 2L)
    for (release in c(TRUE, FALSE)) {
      x <- amatrix_bind_resident(adgeMatrix(m, backend = "shared_alias"), "shared_alias")
      key <- .amatrix_resident_key(x)
      y <- as_adgeMatrix.resident_handle(resident_handle(x), defer_host = TRUE)
      if (release) amatrix_release_resident(x)
      rm(x)
      gc()
      gc()
      expect_true(b$resident_has(key))
      expect_equal(as.matrix(y), m)
      expect_true(amatrix_release_resident(y))
      expect_false(b$resident_has(key))
      expect_equal(as.matrix(y), m)
    }
  })
})

test_that("a second handle update invalidates a downloaded deferred value", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()), inplace = FALSE)
  with_registered_backend("refresh_alias", b, {
    m <- matrix(1:6 + 0, 2L)
    x <- as_adgeMatrix.resident_handle(resident_handle(m, "refresh_alias"), defer_host = TRUE)
    h <- resident_handle(x)
    expect_equal(as.matrix(x), m)
    am_ewise_inplace(h, 5, "+")
    expect_equal(as.matrix(x), m + 5)
    am_ewise_inplace(h, 2, "*")
    amatrix_release_resident(x)
    expect_equal(as.matrix(x), 2 * (m + 5))
  })
})

test_that("rebinding waits for successful upload and keeps earlier aliases live", {
  a <- make_recording_backend(new.env(parent = emptyenv()))
  b <- make_recording_backend(new.env(parent = emptyenv()))
  with_registered_backend("from_alias", a, {
    with_registered_backend("to_alias", b, {
      m <- matrix(1:6 + 0, 2L)
      x <- amatrix_bind_resident(adgeMatrix(m, backend = "from_alias"), "from_alias")
      y <- as_adgeMatrix.resident_handle(resident_handle(x), defer_host = TRUE)
      key <- .amatrix_resident_key(y)
      x <- amatrix_bind_resident(x, "to_alias")
      expect_true(a$resident_has(key))
      expect_equal(as.matrix(y), m)
      y <- amatrix_bind_resident(y, "to_alias")
      expect_false(a$resident_has(key))
      expect_equal(as.matrix(y), m)
      amatrix_release_resident(x)
      amatrix_release_resident(y)
    })
  })
})

test_that("a resident handle keeps its borrowed storage through collection", {
  b <- make_recording_backend(new.env(parent = emptyenv()))
  with_registered_backend("borrow_alias", b, {
    m <- matrix(1:6 + 0, 2L)
    make <- function() {
      x <- amatrix_bind_resident(adgeMatrix(m, backend = "borrow_alias"), "borrow_alias")
      resident_handle(x)
    }
    h <- make()
    gc()
    gc()
    expect_equal(as.matrix(h), m)
    x <- as_adgeMatrix.resident_handle(h)
    expect_true(amatrix_release_resident(x))
  })
})

test_that("a failed release download leaves the only valid copy on the device", {
  b <- make_recording_backend(new.env(parent = emptyenv()))
  read <- b$resident_materialize
  failure <- TRUE
  b$resident_materialize <- function(key) {
    if (failure) stop("download failed")
    read(key)
  }
  with_registered_backend("retry_alias", b, {
    m <- matrix(1:6 + 0, 2L)
    x <- as_adgeMatrix.resident_handle(resident_handle(m, "retry_alias"), defer_host = TRUE)
    key <- .amatrix_resident_key(x)
    expect_error(amatrix_release_resident(x), "download failed")
    expect_true(b$resident_has(key))
    failure <- FALSE
    expect_true(amatrix_release_resident(x))
    expect_equal(as.matrix(x), m)
  })
})

test_that("a live sparse binding survives global cleanup", {
  calls <- new.env(parent = emptyenv())
  b <- make_recording_backend(calls, supports_sparse_matmul = TRUE)
  with_registered_backend("sparse_alias", b, {
    x <- amatrix_bind_resident(adgCMatrix(diag(2L), mode = "exact"), "sparse_alias")
    key <- .amatrix_resident_key(x)
    amatrix_gc()
    expect_identical(.amatrix_resident_key(x), key)
    expect_true(amatrix_release_resident(x))
    expect_false(b$sparse_resident_has(key))
  })
})

test_that("updated values reach model checks, display and column readers", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()))
  with_registered_backend("read_alias", b, {
    m <- matrix(1:6 + 0, 2L)
    x <- amatrix_bind_resident(adgeMatrix(m, backend = "read_alias"), "read_alias")
    h <- resident_handle(x)
    key <- paste0("chol:", x@object_id)
    .amatrix_cache_set(key, matrix(1))
    am_ewise_inplace(h, 500, "+")
    expect_null(.amatrix_cache_get(key))
    expect_identical(.amatrix_dense_first_column(x), m[, 1] + 500)
    expect_match(paste(utils::capture.output(show(x)), collapse = " "), "506")
    am_ewise_inplace(h, 1, "+")
    expect_equal(.amatrix_dense_slot_matrix(x), as.matrix(Matrix::Matrix(m + 501, sparse = FALSE)))
    am_ewise_inplace(h, NaN, "*")
    expect_false(.amatrix_model_all_finite(x))
    amatrix_release_resident(x)
  })
})
