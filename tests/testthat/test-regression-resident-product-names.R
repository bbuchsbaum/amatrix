# Mote bd-01MAW27CGJS0Q7NZQ954ACRP48
# Deterministic 2 x 2 operands, no seed. R 4.5.1 aarch64-apple-darwin20.
# Recording GPU backend, fast, resident eager and deferred products.
test_that("resident products use the outer axes even when shape is unchanged", {
  calls <- new.env(parent = emptyenv())
  b <- make_recording_backend(calls, supported_ops = c("matmul", "crossprod", "tcrossprod"))
  for (op in c("matmul_resident", "crossprod_resident", "tcrossprod_resident")) {
    b[[op]] <- local({
      original <- b[[op]]
      function(..., defer = FALSE) {
        z <- original(...)
        if (defer) NULL else unname(z)
      }
    })
  }
  amatrix_with_test_backend({
    x <- adgeMatrix(matrix(1:4, 2, dimnames = list(rows = letters[1:2], inner = letters[3:4])),
                    backend = "named_device", precision = "fast")
    y <- adgeMatrix(matrix(5:8, 2, dimnames = list(other = LETTERS[1:2], cols = LETTERS[3:4])),
                    backend = "named_device", precision = "fast")
    h <- amatrix_materialize_host
    for (defer in c(FALSE, TRUE)) {
      withr::with_options(list(amatrix.defer_host = defer), {
        for (f in list(`%*%`, crossprod, tcrossprod)) {
          z <- f(x, y)
          expect_true(amatrix_residency_info(z)$live)
          expect_identical(z@Dimnames, f(h(x), h(y))@Dimnames)
          expect_equal(as.matrix(z), as.matrix(f(h(x), h(y))))
          amatrix_release_resident(z)
        }
      })
    }
    amatrix_release_resident(x)
    amatrix_release_resident(y)
  }, backend = b, name = "named_device")
})
