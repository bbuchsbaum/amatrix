# Mote bd-01MAW989T6SRQMTX4S278AZ4G3. Deterministic, no random seed.
# 2 x 3 double matrix. Strict CPU after a recording backend's in-place
# resident write followed by device eviction. R 4.5.1 aarch64-apple-darwin20.
test_that("a lost device write cannot resurrect the stale CPU slot", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()), inplace = TRUE)
  with_registered_backend("lost_write", b, {
    x <- amatrix_bind_resident(adgeMatrix(matrix(1:6 + 0, 2L), mode = "exact"), "lost_write")
    h <- resident_handle(x, backend = "lost_write")
    am_ewise_inplace(h, 10, "+")
    b$resident_drop(.amatrix_resident_key(x))
    amatrix_gc()
    expect_null(.amatrix_resident_key(x))
    snapshot <- serialize(x, NULL)
    for (f in list(rowSums, as.matrix, diag, crossprod, function(m) m + 2,
                   function(m) m %*% rep(1, 3L), function(m) m[, 1:2])) {
      expect_error(f(unserialize(snapshot)), "unavailable|lost")
    }
  })
})
