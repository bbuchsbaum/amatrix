test_that("row stripes preserve names and results under CPU thread limits", {
  skip_if_not(isTRUE(.amatrix_state$accelerate_narrow), "requires Accelerate on Apple Silicon")
  withr::local_seed(91343L)
  # Uneven stripes, a partial 64-row panel, and a final column after
  # the groups of eight. Exercise the lower end of the parallel range.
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
    for (limit in c(1L, 2L, 3L, 4L, 5L)) {
      withr::with_options(list(amatrix.cpu_threads = limit), {
        expect_identical(as.matrix(x %*% y), expected)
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
