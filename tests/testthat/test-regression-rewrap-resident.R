# Mote bd-01MAWCJT5SMPJGHTHQSXWSNJVH. Deterministic, no random seed.
# 2 x 3 double matrix, recording backend, resident in-place write then
# strict CPU rewrap. R 4.5.1, aarch64-apple-darwin20.
test_that("rewrapping a matrix takes a snapshot of current device values", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()), inplace = TRUE)
  with_registered_backend("rewrap", b, {
    m <- matrix(1:6 + 0, 2L)
    x <- amatrix_bind_resident(adgeMatrix(m, mode = "exact"), "rewrap")
    h <- resident_handle(x, backend = "rewrap")
    am_ewise_inplace(h, 10, "+")
    copies <- lapply(list(adgeMatrix, as_adgeMatrix, adgCMatrix, as_adgCMatrix),
                     function(f) f(x, mode = "exact"))
    am_ewise_inplace(h, 5, "+")
    expect_equal(as.matrix(x), m + 15)
    for (y in copies) {
      expect_equal(as.matrix(y), m + 10)
      expect_false(identical(x@object_id, y@object_id))
      expect_false(amatrix_residency_info(y)$live)
    }
    amatrix_release_resident(x)
  })
})

test_that("rewrapping a lost deferred matrix cannot adopt its placeholder", {
  x <- unserialize(serialize(new_adgeMatrix_deferred(c(2L, 3L),
                                                    preferred_backend = "cpu"), NULL))
  for (f in list(adgeMatrix, as_adgeMatrix, adgCMatrix, as_adgCMatrix))
    expect_error(f(x, mode = "exact"), "unavailable|lost")
})
