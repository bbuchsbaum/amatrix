# Mote bd-01MB1FHEC3CJZB39TH2YBSBSTQ. No RNG. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. Cold strict CPU, named 3 x 3 SPD dense input. At 520266d
# arithmetic and extraction on a precomputed amChol errored in a
# class-preserving scope and f[] on an amQR exposed the wrapper's fields.
.operator_source <- function() {
  new("dgeMatrix", Dim = c(3L, 3L), x = c(8, 2, 1, 2, 6, 3, 1, 3, 7),
      Dimnames = list(rows = letters[1:3], columns = LETTERS[1:3]))
}

test_that("precomputed Cholesky arithmetic follows the installed triangular methods", {
  m <- .operator_source()
  f <- am_chol_factor(adgeMatrix(m, mode = "exact"))
  ref <- Matrix::chol(m)
  run <- with_amatrix(keep_classes = TRUE, code = {
    function(x, y) list(+x, -x, x + 1, 2 - x, x * 0.5, 3 * x, x / 2, x + x,
                        x - x, x * x, x + y, y - x, y * x, x / y, crossprod(x))
  })
  plain <- run
  environment(plain) <- environment()
  expect_identical(run(f, m), plain(ref, m))
  expect_identical(with_amatrix(keep_classes = TRUE, code = f * 2), ref * 2)
  expect_s4_class(f, "amChol")
})

test_that("factor subsets use Matrix drop, labels, missing indices and the native qr list", {
  m <- .operator_source()
  x <- adgeMatrix(m, mode = "exact")
  f <- am_chol_factor(x)
  ref <- Matrix::chol(m)
  take <- with_amatrix(keep_classes = TRUE, code = {
    function(r) list(r[], r[2:4], r[1L, ], r[, 2L, drop = FALSE],
                     r[1:2, 2:3], r["a", ], r[, "C"])
  })
  plain <- take
  environment(plain) <- environment()
  expect_identical(take(f), plain(ref))
  reads <- 0L
  expect_identical(with_amatrix(keep_classes = TRUE, code = f[, { reads <<- reads + 1L; 2L }]),
                   ref[, 2L])
  expect_identical(reads, 1L)
})

test_that("subsetting a precomputed dense QR returns the native list components", {
  x <- adgeMatrix(.operator_source(), mode = "exact")
  q <- am_qr(x)
  ref_q <- amatrix_materialize_host(q)
  expect_identical(with_amatrix(keep_classes = TRUE, code = q[]), ref_q[])
  expect_identical(with_amatrix(keep_classes = TRUE, code = q[c("qr", "pivot")]),
                   ref_q[c("qr", "pivot")])
})

# A non-function value named t forced the block to skip the local
# transpose while looking for a callable binding further up the chain.
test_that("factor transpose distinguishes a local variable from a function mask", {
  m <- .operator_source()
  f <- am_chol_factor(adgeMatrix(m, mode = "exact"))
  t <- 3L
  expect_identical(with_amatrix(keep_classes = TRUE, code = list(t, t(f))),
                   list(3L, Matrix::t(Matrix::chol(m))))
  t <- function(x) "local"
  expect_identical(with_amatrix(keep_classes = TRUE, code = t(f)), "local")
})

test_that("data and callable lookups force only the bindings that are used", {
  calls <- 0L
  outer <- new.env(parent = environment())
  makeActiveBinding("t", function() {
    calls <<- calls + 1L
    function(x) calls
  }, outer)
  inner <- new.env(parent = outer)
  inner$t <- 42L
  delayedAssign("qr", stop("unused mask"), assign.env = inner)
  expr <- quote(with_amatrix(keep_classes = TRUE, code = list(t, t(0), t(0))))
  expect_identical(eval(expr, inner), list(42L, 1L, 2L))
  expect_identical(calls, 2L)
  expect_identical(inner$t, 42L)
})

test_that("a wrapped second operand cannot change the triangular operation's result class", {
  m <- .operator_source()
  y <- adgeMatrix(m, mode = "exact")
  f <- am_chol_factor(y)
  ch <- Matrix::chol(m)
  run <- with_amatrix(keep_classes = TRUE, code = {
    function(x, y) list(x + y, y + x, y - x, y * x, x / y, x %*% y)
  })
  plain <- run
  environment(plain) <- environment()
  expect_identical(run(f, y), plain(ch, m))
  expect_s4_class(y, "adgeMatrix")
})
