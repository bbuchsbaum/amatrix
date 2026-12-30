test_that("resident means share a missing mask across either physical layout", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix(c(NA, NaN, NA, NA, 1, 4, NA, -Inf, 2, NaN, Inf, NA), 3L)
  keys <- c("means-x", "means-t")
  on.exit(for (key in keys) b$resident_drop(key), add = TRUE)
  b$resident_store(keys[1L], x)
  b$transpose_resident(keys[1L], keys[2L])
  for (i in 1:2) {
    a <- if (i == 1L) x else t(x)
    for (margin in 1:2) {
      expected <- if (margin == 1L) rowMeans(a, na.rm = TRUE) else colMeans(a, na.rm = TRUE)
      expect_identical(b$mean_omit_resident(keys[i], margin, NaN), expected)
      expected[apply(is.na(a), margin, all)] <- NA_real_
      expect_identical(b$mean_omit_resident(keys[i], margin, NA_real_), expected)
    }
  }
})

test_that("a resident mean returns a vector without downloading the input", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  skip_if_not(capabilities("profmem"), "R memory profiling unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix(rep(c(NA_real_, 1, NaN, -3, 8), 257L * 53L), 257L)
  key <- "means-memory"
  b$resident_store(key, x)
  on.exit(b$resident_drop(key), add = TRUE)
  for (margin in 1:2) {
    expected <- if (margin == 1L) rowMeans(x, na.rm = TRUE) else colMeans(x, na.rm = TRUE)
    expect_identical(b$mean_omit_resident(key, margin, NaN), expected)
    path <- tempfile()
    utils::Rprofmem(path, threshold = 4L * length(x))
    got <- tryCatch(b$mean_omit_resident(key, margin, NaN), finally = utils::Rprofmem(NULL))
    expect_identical(got, expected)
    expect_false(any(grepl("^[0-9]+ ", readLines(path, warn = FALSE))))
  }
})

test_that("shared MLX margins handle tails, both physical strides and empty means", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  reduce <- attr(b, "amatrix.shared_margin")$reduce
  keys <- c("margin-plain", "margin-view")
  on.exit(for (key in keys) b$resident_drop(key), add = TRUE)
  expect_null(reduce("absent-margin", 0L, TRUE, NaN))
  for (n in c(1L, 7L, 8L, 9L, 63L, 64L, 65L, 257L)) {
    x <- matrix((seq_len(n * 13L) %% 31L) / 8, n, 13L)
    x[, 1] <- NaN
    x[1, ] <- NA_real_
    # MLX stores both kinds of missing input as a float NaN.
    b$resident_store(keys[1], x)
    b$transpose_resident(keys[1], keys[2])
    for (i in 1:2) {
      a <- if (i == 1L) x else t(x)
      a[is.na(a)] <- NaN
      for (k in 0:3) for (flag in c(FALSE, TRUE)) {
        f <- list(rowSums, colSums, rowMeans, colMeans)[[k + 1L]]
        expected <- f(a, na.rm = flag)
        expect_identical(reduce(keys[i], k, flag, NaN), expected)
        if (flag && k >= 2L) {
          expected[is.nan(expected)] <- NA_real_
          expect_identical(reduce(keys[i], k, flag, NA_real_), expected)
        }
      }
    }
  }
})

test_that("shared stripes preserve each sum across odd tails and thread limits", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  reduce <- attr(b, "amatrix.shared_margin")$reduce
  keys <- c("axis-striped", "axis-transposed")
  on.exit(for (key in keys) b$resident_drop(key), add = TRUE)
  old <- options(amatrix.cpu_threads = 1L)
  on.exit(options(old), add = TRUE)
  x <- matrix((seq_len(513L * 1031L) %% 17L) / 16, 513L)
  x[seq.int(3L, length(x), 57L)] <- NaN
  x[2L, ] <- NaN
  x[513L, ] <- 0
  x[513L, 1:4] <- c(2^70, 0, -2^70, 1)
  b$resident_store(keys[1L], x)
  b$transpose_resident(keys[1L], keys[2L])
  for (i in 1:2) {
    a <- if (i == 1L) x else t(x)
    for (k in 0:3) for (omit in c(FALSE, TRUE)) {
      f <- list(base::rowSums, base::colSums, base::rowMeans, base::colMeans)[[k + 1L]]
      expected <- f(a, na.rm = omit)
      for (cap in c(1L, 2L, 4L)) {
        options(amatrix.cpu_threads = cap)
        expect_identical(reduce(keys[i], k, omit, NaN), expected)
      }
    }
  }
})
