# Mote bd-01MAZDA4A83VW5WWJBHT1XD9EF. No RNG. A labelled 2x2 general
# dense matrix, a length-two RHS and a 2x2 RHS. Recording resident
# backend, strict double. R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
test_that("a resident solve releases unbound vectors and retains only live results", {
  record <- new.env(parent = emptyenv())
  backend <- make_recording_backend(record, supported_ops = "solve")
  backend$solve_resident <- function(a_key, b_key, out_key) {
    record$last <- out_key
    a <- backend$resident_materialize(a_key)
    b <- if (!is.null(b_key)) backend$resident_materialize(b_key)
    answer <- if (is.null(b_key)) base::solve(a) else base::solve(a, b)
    backend$resident_store(out_key, unname(answer))
    unname(answer)
  }
  amatrix_with_test_backend({
    m <- matrix(c(4, 2, 1, 5), 2L,
                dimnames = list(rows = c("u", "v"), cols = c("a", "b")))
    x <- adgeMatrix(m, backend = "amatrix_test", precision = "strict")
    on.exit(amatrix_release_resident(x), add = TRUE)
    for (v in list(c(1, 2), c(u = 1, v = 2))) {
      answer <- am_solve(x, v)
      expect_equal(answer, base::solve(m, v))
      expect_true(is.character(record$last))
      expect_false(backend$resident_has(record$last))
    }
    h <- amatrix_materialize_host(x)
    for (rhs in list(NULL, m)) {
      result <- if (is.null(rhs)) am_solve(x) else am_solve(x, rhs)
      expected <- if (is.null(rhs)) solve(h) else solve(h, rhs)
      expect_true(backend$resident_has(record$last))
      expect_equal(as.matrix(result), as.matrix(expected), tolerance = 1e-10)
      amatrix_release_resident(result)
      expect_false(backend$resident_has(record$last))
    }
    local({
      local_mocked_bindings(
        .amatrix_rewrap_value = function(...) stop("failed to wrap solve result"),
        .package = "amatrix"
      )
      expect_error(am_solve(x, m), "failed to wrap solve result")
      expect_false(backend$resident_has(record$last))
    })
    amatrix_release_resident(x)
    expect_identical(record$resident_drop, record$resident_store)
  }, backend = backend)
})

test_that("a hybrid solve sees the original coefficients and owns only the output", {
  record <- new.env(parent = emptyenv())
  backend <- make_recording_backend(record, supported_ops = "solve")
  backend$solve_resident <- function(...) stop("coefficient upload is unnecessary")
  backend$solve_host_resident <- function(a, b_key, out_key) {
    record$coefficients <- a
    record$key <- out_key
    record$rhs <- b_key
    out <- base::solve(as.matrix(a), backend$resident_materialize(b_key))
    backend$resident_store(out_key, out)
    if (isTRUE(record$reject)) stop("unsafe device precision")
    out
  }
  amatrix_with_test_backend({
    m <- matrix(c(4 + 1e-12, 2, 1, 5), 2L)
    x <- adgeMatrix(m, backend = "amatrix_test", precision = "strict")
    on.exit(amatrix_release_resident(x), add = TRUE)
    rhs <- matrix(c(1, 2, 3, 4), 2L)
    for (reject in c(FALSE, TRUE)) {
      record$reject <- reject
      value <- solve(x, rhs)
      expect_identical(as.matrix(record$coefficients), m)
      expect_equal(as.matrix(value), base::solve(m, rhs), tolerance = 1e-10)
      expect_false(backend$resident_has(record$rhs))
      expect_identical(backend$resident_has(record$key), !reject)
      amatrix_release_resident(value)
      expect_false(backend$resident_has(record$key))
    }
    expect_identical(record$resident_store, 4L)
    expect_identical(record$resident_drop, record$resident_store)
  }, backend = backend)
})
