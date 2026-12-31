# Mote bd-01MAZDH8MVREW1819R4GR34TEJ. No RNG. 2x2 coefficients, one
# and two RHS columns. Wide case uses seed 783, 512x512 and 512x4096.
# Native MLX, fast resident solve. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3.
test_that("resident solve uses both triangles and handles indefinite matrices", {
  skip_if_not(amatrix_mlx_native_available(), "native MLX unavailable")
  b <- amatrix_mlx_backend()
  keys <- paste0("general-solve-", 1:3)
  on.exit(lapply(keys, b$resident_drop), add = TRUE)
  for (a in list(matrix(c(4, 2, 1, 5), 2L), matrix(c(2, 3, 3, 2), 2L),
                 matrix(c(4, 1, 1, 5), 2L))) {
    b$resident_store(keys[1], a)
    for (rhs in list(matrix(c(1, 2)), matrix(c(1, 2, 3, 4), 2L))) {
      b$resident_store(keys[2], rhs)
      value <- b$solve_resident(keys[1], keys[2], keys[3])
      expected <- base::solve(a, rhs)
      expect_equal(value, expected, tolerance = 1e-4)
      expect_equal(b$resident_materialize(keys[3]), expected, tolerance = 1e-4)
      b$resident_drop(keys[3])
    }
  }
})

test_that("a singular resident solve raises an R error and leaves no result", {
  skip_if_not(amatrix_mlx_native_available(), "native MLX unavailable")
  b <- amatrix_mlx_backend()
  keys <- paste0("singular-solve-", 1:3)
  on.exit(lapply(keys, b$resident_drop), add = TRUE)
  b$resident_store(keys[1], matrix(1, 2L, 2L))
  b$resident_store(keys[2], matrix(c(1, 2)))
  expect_error(b$solve_resident(keys[1], keys[2], keys[3]), "singular")
  expect_false(b$resident_has(keys[3]))
})

test_that("a wide solve retains the RHS and rejects unsafe inverse products", {
  skip_if_not(amatrix_mlx_native_available(), "native MLX unavailable")
  b <- amatrix_mlx_backend()
  keys <- paste0("wide-solve-", 1:2)
  on.exit(lapply(keys, b$resident_drop), add = TRUE)
  set.seed(783L)
  n <- 512L
  a <- matrix(rnorm(n * n, sd = 0.002), n) + diag(n)
  a[1L, ] <- -a[1L, ]
  rhs <- matrix(rnorm(n * 4096L), n)
  b$resident_store(keys[1], rhs)
  value <- b$solve_host_resident(a, keys[1], keys[2])
  expect_identical(dim(value), dim(rhs))
  expect_lt(norm(a %*% value - rhs, "F") / norm(rhs, "F"), 1e-4)
  expect_identical(b$resident_materialize(keys[2]), value)
  b$resident_drop(keys[2])
  a[1L, ] <- a[1L, ] * 1e-5
  expect_error(b$solve_host_resident(a, keys[1], keys[2]), "unsafe float32")
  expect_false(b$resident_has(keys[2]))
  a[1L, ] <- 0
  expect_error(b$solve_host_resident(a, keys[1], keys[2]), "singular")
  expect_false(b$resident_has(keys[2]))
  expect_true(b$resident_has(keys[1]))
})
