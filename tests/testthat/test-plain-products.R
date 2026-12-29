test_that("an unwrapped argument needs no temporary identity for strict CPU products", {
  h <- matrix(seq_len(20) + 0, 4L, dimnames = list(rows = letters[1:4], cols = LETTERS[1:5]))
  s <- methods::as(h * (h %% 4 == 1), "dgCMatrix")
  set.seed(87129)
  for (sparse in c(FALSE, TRUE)) {
    a <- if (sparse) adgCMatrix(s, mode = "exact") else adgeMatrix(h, mode = "exact")
    ref <- amatrix_materialize_host(a)
    for (i in 1:3) for (left in c(FALSE, TRUE)) {
      op <- list(`%*%`, crossprod, tcrossprod)[[i]]
      k <- if (i == 2L || (i == 1L && !left)) 4L else 5L
      d <- if (i == 2L || (i == 1L && left)) c(k, 3L) else c(3L, k)
      u <- matrix(sample.int(10L, prod(d), TRUE), d[1L], d[2L])
      dimnames(u) <- list(height = as.character(seq_len(d[1L])), width = as.character(seq_len(d[2L])))
      for (b in list(u, u > 3L, u + 0, as(u + 0, "dgeMatrix"),
                     as((u + 0) * (u > 6L), "dgCMatrix"))) {
        expected <- if (left) op(ref, b) else op(b, ref)
        before <- .amatrix_state$object_counter
        result <- if (left) op(a, b) else op(b, a)
        expect_equal(.amatrix_state$object_counter - before, 1)
        expect_identical(result@precision, "strict")
        expect_identical(result@Dimnames, expected@Dimnames)
        expect_equal(as.matrix(result), as.matrix(expected), tolerance = 1e-10)
        expect_true(validObject(result))
      }
    }
  }
})

test_that("sparse cross-products switch storage only above half structural fill", {
  for (n in c(4L, 18L, 66L)) {
    identity <- sparseMatrix(i = seq_len(n), j = seq_len(n), x = rep(1, n))
    x <- adgCMatrix(identity, mode = "exact")
    for (extra in 0:1) {
      pos <- seq_len(n * n / 2 + extra) - 1L
      y <- sparseMatrix(i = pos %% n + 1L, j = pos %/% n + 1L, dims = c(n, n),
                        x = c(pos[-1L] + 0, 0))
      for (op in list(crossprod, tcrossprod)) {
        expected <- op(identity, y)
        for (b in list(y, adgCMatrix(y, mode = "exact"))) {
          z <- op(x, b)
          expect_s4_class(z, if (extra) "adgeMatrix" else "adgCMatrix")
          expect_true(validObject(z))
          expect_equal(as.matrix(z), as.matrix(expected))
          if (!extra) {
            expect_identical(z@p, expected@p)
            expect_identical(z@i, expected@i)
            expect_identical(z@x, expected@x)
          }
        }
      }
    }
    filled <- adgCMatrix(matrix(1, n, n), mode = "exact")
    expect_s4_class(crossprod(filled), "adgCMatrix")
    expect_s4_class(tcrossprod(filled), "adgCMatrix")
  }
})

test_that("ordinary operands still require matching shapes and valid CSC addresses", {
  h <- matrix(1:12 + 0, 3L)
  a <- adgeMatrix(h, mode = "exact")
  b <- as(t(h), "dgCMatrix")
  candidate <- function(x, y) .Call(am_cpu_product, .amatrix_state, x, y, 0L)
  expect_null(candidate(h, b))
  expect_null(candidate(a, h))
  expect_null(candidate(t(h)[, 1:2], a))
  expect_null(candidate(a, structure(t(h), class = "custom_matrix")))
  for (bad in c(NA_integer_, -1L, 4L)) {
    z <- b
    z@i[2L] <- bad
    expect_null(candidate(a, z))
    expect_null(candidate(z, a))
  }
  b@p[2L] <- 1234L
  expect_null(candidate(a, b))
  expect_null(candidate(b, a))
})
