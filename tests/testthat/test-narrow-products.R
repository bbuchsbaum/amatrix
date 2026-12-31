test_that("row stripes preserve names and results under CPU thread limits", {
  skip_if_not(isTRUE(.amatrix_state$accelerate_narrow), "requires Accelerate on Apple Silicon")
  withr::local_seed(91343L)
  # Uneven stripes, a partial 64-row panel, and a final column after
  # the groups of 32. Exercise the lower end of the parallel range.
  m <- 1537L
  k <- 1281L
  a <- matrix(rnorm(m * k), m, dimnames = list(paste0("r", seq_len(m)), NULL))
  b <- matrix(rnorm(k), k, dimnames = list(NULL, "b"))
  compare <- function(a, b) {
    x <- adgeMatrix(a, mode = "exact")
    y <- adgeMatrix(b, mode = "exact")
    h <- amatrix_materialize_host(x)
    v <- amatrix_materialize_host(y)
    expected <- as.matrix(h %*% v)
    for (limit in 1:6) {
      withr::with_options(list(amatrix.cpu_threads = limit), {
        # The first eligible request uses BLAS, the second uses stripes.
        for (j in 1:2) expect_identical(as.matrix(x %*% y), expected)
      })
    }
    withr::with_envvar(c(OMP_NUM_THREADS = "1"), {
      expect_identical(as.matrix(x %*% y), expected)
    })
  }
  compare(a, b)
  a[c(1L, 512L, m - 1L, m), k] <- c(NA_real_, Inf, -Inf, NaN)
  b[k, 1L] <- 0
  compare(a, b)
})

test_that("vector timing samples never retain inputs or change dot order", {
  skip_if_not(isTRUE(.amatrix_state$accelerate_narrow), "requires Accelerate on Apple Silicon")
  withr::local_seed(1375L)
  withr::local_options(list(amatrix.cpu_threads = 6L))
  # Complete a sampling period, then exercise an unconditional large panel.
  for (n in c(1536L, 2560L)) {
    a <- matrix(rnorm(n * n), n)
    a[1L, ] <- 0
    a[1L, c(1L, 32L, 33L)] <- c(3, 1e20, -1e20)
    x <- adgeMatrix(a, mode = "exact")
    h <- amatrix_materialize_host(x)
    rhs <- list(rep(1, n), rnorm(n), rep(-2, n))
    ref <- lapply(rhs, function(y) as.matrix(h %*% y))
    for (i in seq_len(if (n == 1536L) 70L else 3L)) {
      j <- 1L + (i - 1L) %% length(rhs)
      expect_identical(as.matrix(x %*% rhs[[j]]), ref[[j]])
    }
  }
})
