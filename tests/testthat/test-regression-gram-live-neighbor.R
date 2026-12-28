# Mote bd-01MAYZ0NJQ86BPEC1CPZDT34E7. Seed 8224. R 4.5.1, macOS
# aarch64-apple-darwin20, Matrix 1.7-3. Fresh 53x193 strict CPU
# double operand beside a resident 3x3 float32 recording backend object.
test_that("a fresh Gram product stays compact beside an unrelated device buffer", {
  set.seed(8224)
  calls <- new.env(parent = emptyenv())
  recorder <- make_recording_backend(calls, supported_ops = "matmul", precision_modes = "fast")
  amatrix_with_test_backend({
    other <- adgeMatrix(matrix(1:9 + 0, 3L), preferred_backend = "mlx", precision = "fast")
    .amatrix_prepare_resident_arg(other, "mlx")
    h <- matrix(rnorm(53L * 193L), 53L)
    x <- adgeMatrix(h, mode = "exact")
    g <- crossprod(x)
    ref <- base::crossprod(h)
    expect_equal(diag(g), diag(ref), tolerance = 1e-10)
    expect_equal(rowSums(g), base::rowSums(ref), tolerance = 1e-10)
    expect_true(.Call(am_force_host, g@x))
    expect_equal(as.matrix(g), ref, tolerance = 1e-10)
    expect_true(amatrix_residency_info(other)$live)
    # A copy with the same id can acquire a binding without touching
    # the original finalizer environment. The cached miss must expire.
    y <- adgeMatrix(h, preferred_backend = "mlx", precision = "fast")
    alias <- unserialize(serialize(y, NULL))
    .amatrix_prepare_resident_arg(alias, "mlx")
    expect_true(amatrix_residency_info(alias)$live)
    expect_null(.Call(am_cpu_read, .amatrix_state, y, NULL))
    amatrix_release_resident(alias)
    amatrix_release_resident(other)
  }, backend = recorder, name = "mlx")
})

# Same seed, shape, backend and precision. Here the upload intervenes
# between creation and the first read of an existing Gram result.
test_that("an intervening upload rechecks the owner before a partial read", {
  set.seed(8224)
  calls <- new.env(parent = emptyenv())
  recorder <- make_recording_backend(calls, supported_ops = "matmul", precision_modes = "fast")
  amatrix_with_test_backend({
    h <- matrix(rnorm(53L * 193L), 53L)
    g <- crossprod(adgeMatrix(h, mode = "exact"))
    other <- adgeMatrix(matrix(1:9 + 0, 3L), preferred_backend = "mlx", precision = "fast")
    .amatrix_prepare_resident_arg(other, "mlx")
    ref <- base::crossprod(h)
    expect_equal(diag(g), diag(ref), tolerance = 1e-10)
    expect_true(.Call(am_force_host, g@x))
    expect_equal(as.matrix(g), ref, tolerance = 1e-10)
    amatrix_release_resident(other)
  }, backend = recorder, name = "mlx")
})
