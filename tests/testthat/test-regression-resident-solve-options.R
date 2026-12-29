# Mote bd-01MAZE15304F1NVXQ8GA52DVVC. No RNG. 2x2 diagonal system,
# length-two RHS. Recording backend, strict double, cold then resident.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
test_that("key-only resident methods cannot silently drop tol or pivot", {
  local_fallback_log()
  counter <- new.env(parent = emptyenv())
  b <- make_recording_backend(counter, supported_ops = c("solve", "chol"))
  b$solve_resident <- function(a_key, b_key, out_key) {
    counter$key_solve <- TRUE
    a <- b$resident_materialize(a_key)
    ans <- if (is.null(b_key)) base::solve(a) else base::solve(a, b$resident_materialize(b_key))
    b$resident_store(out_key, ans)
    ans
  }
  b$chol_resident <- function(x_key, out_key) {
    counter$key_chol <- TRUE
    ans <- base::chol(b$resident_materialize(x_key))
    b$resident_store(out_key, ans)
    ans
  }
  amatrix_with_test_backend({
    a <- diag(c(1e-4, 1))
    x <- adgeMatrix(a, backend = "amatrix_test", precision = "strict")
    on.exit(amatrix_release_resident(x), add = TRUE)
    # Warm the resident binding, then request a stricter singularity test.
    warm <- solve(x, c(1, 2))
    expected <- solve(amatrix_materialize_host(x), c(1, 2))
    expect_identical(isS4(warm), isS4(expected))
    expect_equal(as.matrix(warm), as.matrix(expected))
    if (isS4(warm)) amatrix_release_resident(warm)
    expect_true(counter$key_solve)
    counter$key_solve <- FALSE
    expect_error(solve(x, c(1, 2), tol = .01), "singular")
    expect_error(solve(x, tol = .01), "singular")
    expect_false(counter$key_solve)
    expect_equal(as.matrix(chol(x, pivot = TRUE)), unname(base::chol(a, pivot = TRUE)[, ]))
    expect_null(counter$key_chol)
  }, backend = b)
})
