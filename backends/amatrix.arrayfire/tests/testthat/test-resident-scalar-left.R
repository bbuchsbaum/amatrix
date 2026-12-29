# Mote bd-01MB056DTGK1347SBZMJWHAZZ7. R 4.5.1 aarch64-apple-darwin20.
# Deterministic 2x3 general dense, fast, arrayfire resident.
test_that("resident subtraction and division keep a scalar on the left", {
  skip_if_not(amatrix_arrayfire_is_available(), "device unavailable")
  be <- amatrix_arrayfire_backend()
  x <- matrix(as.double(1:6), 2L, 3L)
  key <- "scalar-left-input"
  out <- "scalar-left-result"
  be$resident_store(key, x)
  on.exit({
    if (be$resident_has(out)) be$resident_drop(out)
    if (be$resident_has(key)) be$resident_drop(key)
  })
  for (op in c("-", "/")) {
    for (defer in c(FALSE, TRUE)) {
      value <- be$ewise_resident_left(key, 2, op, out, defer)
      if (defer) {
        expect_null(value)
        value <- be$resident_materialize(out)
      }
      expect_equal(value, do.call(op, list(2, x)), tolerance = 1e-4)
      be$resident_drop(out)
    }
  }
  expect_equal(be$resident_materialize(key), x, tolerance = 1e-4)
})
