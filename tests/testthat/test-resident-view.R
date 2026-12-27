test_that("automatic host views require a backend capability and respect explicit options", {
  calls <- new.env(parent = emptyenv())
  b <- make_recording_backend(calls, supported_ops = c("matmul", "crossprod", "tcrossprod"))
  for (op in c("matmul_resident", "crossprod_resident", "tcrossprod_resident")) {
    b[[op]] <- local({
      original <- b[[op]]
      function(..., defer = FALSE) {
        value <- original(...)
        calls$deferred <- defer
        if (defer) NULL else value
      }
    })
  }
  b$resident_view <- function(key, dim) {
    calls$view <- key
    m <- b$resident_materialize(key)
    stopifnot(identical(dim(m), dim))
    if (isTRUE(calls$invalid)) 1.0 else as.vector(m)
  }
  withr::local_options(amatrix.defer_host = NULL)
  amatrix_with_test_backend({
    m <- matrix(1:6 + 0, 2L, dimnames = list(letters[1:2], LETTERS[1:3]))
    x <- adgeMatrix(m, backend = "test_view", precision = "fast")
    y <- adgeMatrix(t(m), backend = "test_view", precision = "fast")
    for (f in list(`%*%`, crossprod, tcrossprod)) {
      z <- if (identical(f, `%*%`)) f(x, y) else f(x)
      ref <- if (identical(f, `%*%`)) f(m, t(m)) else f(m)
      expect_true(calls$deferred)
      expect_identical(calls$view, .amatrix_resident_key(z))
      expect_true(isTRUE(z@finalizer_env$host_view))
      expect_null(z@finalizer_env$host_deferred)
      expect_identical(z@x, as.vector(ref))
      expect_identical(as.matrix(z), ref)
      expect_true(amatrix_release_resident(z))
      expect_identical(as.matrix(z), ref)
    }
    for (defer in c(TRUE, FALSE)) {
      withr::with_options(list(amatrix.defer_host = defer), {
        calls$view <- NULL
        z <- x %*% y
        expect_identical(calls$deferred, defer)
        expect_null(calls$view)
        expect_identical(isTRUE(z@finalizer_env$host_deferred), defer)
        expect_identical(as.matrix(z), m %*% t(m))
        expect_true(amatrix_release_resident(z))
      })
    }
    calls$invalid <- TRUE
    expect_error(x %*% y, "invalid resident host view")
    expect_false(b$resident_has(calls$view))
    amatrix_release_resident(x)
    amatrix_release_resident(y)
  }, backend = b, name = "test_view")
})
