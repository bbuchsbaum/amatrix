# Deliberately poison unused triangles, including worker and tile boundaries.
test_that("ordinary symmetric conversions read only the stored triangle", {
  expand <- with_amatrix(keep_classes = TRUE, code = function(x) as.matrix(x))
  withr::local_options(list(amatrix.cpu_threads = 4L))
  for (n in c(0L, 1L, 3L, 7L, 8L, 9L, 13L, 16L, 257L, 513L, 1025L)) {
    vals <- rep(c(1, NA_real_, Inf, -3, -Inf, NaN, -0, 7), length.out = n * n)
    if (n) vals[seq.int(1L, n * n, by = n + 1L)] <- 10
    labels <- if (n %% 2L) paste0("c", seq_len(n))
    for (storage in c("U", "L")) for (cls in c("dpoMatrix", "dsyMatrix")) {
      obj <- new(cls, Dim = c(n, n), x = vals, uplo = storage, Dimnames = list(labels, labels))
      ref <- as.matrix(obj)
      got <- expand(obj)
      expect_identical(got, ref)
      if (n > 1L) {
        got[n, 1L] <- 4711
        expect_identical(obj@x, vals)
      }
    }
  }
})

test_that("symmetric name selection follows the installed Matrix", {
  expand <- with_amatrix(keep_classes = TRUE, code = function(x) as.matrix(x))
  x <- new("dpoMatrix", Dim = c(3L, 3L), x = as.double(1:9))
  for (dn in list(list(letters[1:3], LETTERS[1:3]), list(labels = letters[1:3], spare = NULL),
                  list(letters[1:3], letters[1:3]), list(i = NULL, j = NULL),
                  list(rows = letters[1:3], cols = LETTERS[1:3]))) {
    x@Dimnames <- dn
    expect_identical(expand(x), as.matrix(x))
  }
})
