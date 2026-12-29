# Mote bd-01MAZV75WTTPWS2H88972TT42C. No RNG, 3x3 requiring row
# pivoting, one to three RHS columns, cold strict CPU and factor reuse.
# R 4.3.2 x86_64-apple-darwin20, Matrix 1.5-0 has no solve(denseLU, matrix).
test_that("stored LU solves reuse pivoted factors across Matrix releases", {
  a <- matrix(c(0, 2, 6, 2, 1, 0, 3, 4, 1), 3L, dimnames = list(NULL, letters[1:3]))
  b <- matrix(1:9, 3L, dimnames = list(NULL, LETTERS[1:3]))
  f <- am_lu_factor(a)
  # Neither a change to the source nor a new RHS may refactor the system.
  before <- serialize(f@lu, NULL)
  for (rhs in list(b, b[, 1:2], b[, 1], b[, 3, drop = FALSE])) {
    expected <- solve(a, rhs)
    if (NCOL(rhs) == 1L) expected <- drop(expected)
    expect_equal(am_lu_solve(f, rhs), expected, tolerance = 1e-12)
  }
  expect_identical(serialize(f@lu, NULL), before)
  expect_identical(am_lu_solve(am_lu_factor(matrix(2, 1L)), 4), 2)
})

test_that("corrupt LU indices never reach the native solver", {
  f <- am_lu_factor(diag(3L))
  for (bad in c(NA_integer_, 0L, 1L, 4L)) {
    f@lu@perm[2] <- bad
    expect_error(am_lu_solve(f, 1:3), "pivot")
  }
  f@lu@perm <- 1:3
  f@lu@x <- 1 + 0
  expect_error(am_lu_solve(f, 1:3), "dimensions")
})
