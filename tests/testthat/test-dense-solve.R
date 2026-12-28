# Compare with an independent double solve and the shape used by the
# installed Matrix. Matrix 1.5 keeps a vector RHS as one matrix column.
expect_vector_solve <- function(actual, reference) {
  if (packageVersion("Matrix") < "1.6-0") {
    expect_s4_class(actual, "adgeMatrix")
    expect_equal(as.matrix(actual), as.matrix(reference), tolerance = 1e-10)
  } else {
    expect_identical(class(actual), "numeric")
    expect_equal(actual, reference, tolerance = 1e-10)
  }
}

test_that("one checked LU works across new RHS values, edits, copies and serialization", {
  withr::local_options(list(amatrix.cache_lu = TRUE, amatrix.optional_backends = FALSE))
  amatrix_gc()
  on.exit(amatrix_gc(), add = TRUE)
  m <- matrix(c(2, 5, 1, 7, 1, 0, 1, 3, 4), 3L)
  a <- adgeMatrix(m, mode = "exact")
  v <- c(3, -1, 8)
  before <- serialize(a, NULL)
  expect_vector_solve(solve(a, v), base::solve(m, v))
  first <- .amatrix_state$solve_cache
  expect_identical(amatrix_memory_stats()$cpu_solve$order, 3L)
  expect_gt(amatrix_memory_stats()$cpu_solve$bytes, 0)
  b <- matrix(1:6, 3L)
  expect_equal(as.matrix(solve(a, b)), base::solve(m, b), tolerance = 1e-10)
  expect_equal(as.matrix(solve(a)), base::solve(m), tolerance = 1e-10)
  expect_identical(.amatrix_state$solve_cache, first)
  expect_identical(serialize(a, NULL), before)
  alias <- a
  alias@x[1] <- 17
  alias_host <- m
  alias_host[1] <- 17
  expect_vector_solve(solve(alias, v), base::solve(alias_host, v))
  expect_false(identical(.amatrix_state$solve_cache, first))
  expect_vector_solve(solve(unserialize(before), v), base::solve(m, v))
  expect_vector_solve(solve(a, v), base::solve(m, v))
  expect_identical(as.matrix(a), m)
  amatrix_gc()
  expect_null(.amatrix_state$solve_cache)
  expect_identical(amatrix_memory_stats()$cpu_solve$bytes, 0)
})

test_that("double solve keeps the original precision, condition checks and fallback", {
  withr::local_options(list(amatrix.cache_lu = FALSE))
  on.exit(amatrix_gc(), add = TRUE)
  set.seed(279L)
  for (n in c(1L, 2L, 5L, 17L, 97L, 257L)) {
    h <- matrix(rnorm(n * n), n) + diag(2 * n, n)
    a <- adgeMatrix(h, mode = "exact")
    v <- rnorm(n)
    expect_vector_solve(solve(a, v), base::solve(h, v))
    expect_equal(as.matrix(solve(a)), base::solve(h), tolerance = 1e-10)
    rhs <- matrix(rnorm(n * 7L), n)
    for (b in list(rhs, adgeMatrix(rhs, mode = "exact"))) {
      value <- solve(a, b)
      expect_true(validObject(value))
      expect_equal(as.matrix(value), base::solve(h, rhs), tolerance = 1e-10)
    }
  }
  expect_null(.amatrix_state$solve_cache)
  singular <- adgeMatrix(matrix(1, 2L, 2L), mode = "exact")
  expect_error(solve(singular, c(1, 2)), "singular")
  small <- adgeMatrix(diag(c(1e-20, 1)), mode = "exact")
  expect_error(solve(small), "singular")
  expect_vector_solve(solve(small, c(1, 2), tol = 0), c(1e20, 2))
  expect_error(solve(a, v[-1L]))
  expect_error(solve(adgeMatrix(matrix(1:6, 2L), mode = "exact")))
})
