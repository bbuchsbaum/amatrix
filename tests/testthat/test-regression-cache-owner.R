# Mote bd-01MAV1K0K3181CT9RTDHWDCSRN
# Deterministic (no seed), 1x1 cached Cholesky factors, CPU strict, cold.
# R 4.5.1, aarch64-apple-darwin20, Matrix 1.7-3.
test_that("invalidating one object leaves Cholesky entries with longer ids intact", {
  id <- paste0(.amatrix_next_object_id(), ":1")
  key <- paste0("chol:", id)
  other <- paste0(key, "0")
  on.exit(.amatrix_cache_remove(other), add = TRUE)
  on.exit(.amatrix_cache_remove(key), add = TRUE)
  .amatrix_cache_set(key, matrix(1))
  .amatrix_cache_set(other, matrix(2))

  .amatrix_cache_invalidate_object(id)
  expect_null(.amatrix_cache_get(key))
  expect_identical(.amatrix_cache_get(other), matrix(2))
})
