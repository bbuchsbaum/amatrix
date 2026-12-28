# Mote bd-01MAZD3PFXGXAECBXVGJHM0JHY. R 4.5.1, aarch64-apple-darwin20,
# Matrix 1.7-3. Deterministic 2x2 dgeMatrix with both axes labelled, a
# length-two vector and a 2x2 RHS. CPU, strict double, cold dispatch.
test_that("a left vector keeps the installed Matrix column label", {
  h <- new("dgeMatrix", Dim = c(2L, 2L), x = c(4, 2, 1, 5),
           Dimnames = list(rows = c("u", "v"), cols = c("a", "b")))
  x <- adgeMatrix(h, mode = "exact")
  for (v in list(c(1, 2), c(a = 1, b = 2), 1:2)) {
    expect_identical(as.matrix(v %*% x), as.matrix(v %*% h))
  }
})

test_that("dense inverse and matrix solves preserve the installed Matrix margins", {
  h <- new("dgeMatrix", Dim = c(2L, 2L), x = c(4, 2, 1, 5),
           Dimnames = list(rows = c("u", "v"), cols = c("a", "b")))
  b <- matrix(c(1, 2, 2, 3), 2L,
              dimnames = list(ix = c("u", "v"), out = c("one", "two")))
  x <- adgeMatrix(h, mode = "exact")
  expect_equal(as.matrix(solve(x)), as.matrix(solve(h)), tolerance = 1e-10)
  for (rhs in list(b, unname(b), h)) {
    expect_equal(as.matrix(solve(x, rhs)), as.matrix(solve(h, rhs)), tolerance = 1e-10)
  }
  expect_equal(as.matrix(solve(x, x)), as.matrix(solve(h, h)), tolerance = 1e-10)
})
