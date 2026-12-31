# Mote bd-01MAZTGW1PY2ARFPS52CG70PQ7. No RNG, 2x2 diagonal, length-2 RHS.
# Cold strict recording backend. R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
# A forced singular solve leaked into the later deferred product check.
test_that("intentional solve failures leave previous fallback telemetry intact", {
  state <- amatrix:::.amatrix_state
  saved <- state$fallback_log
  on.exit(state$fallback_log <- saved)
  amatrix_fallback_log_reset()
  amatrix:::.amatrix_log_fallback(op = "other", backend = "prior", reason = "retained")
  previous <- amatrix_fallback_log()
  (function() {
    local_fallback_log()
    backend <- make_recording_backend(new.env(parent = emptyenv()), supported_ops = "solve")
    amatrix_with_test_backend({
      a <- adgeMatrix(diag(c(1e-4, 1)), backend = "amatrix_test", precision = "strict")
      expect_error(solve(a, c(1, 2), tol = .01), "singular")
      expect_identical(amatrix_fallback_log()$op, "solve")
    }, backend = backend)
  })()
  expect_identical(amatrix_fallback_log(), previous)
})
