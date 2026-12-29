test_that("dense and CSC diagonals agree across empty, square and rectangular shapes", {
  set.seed(4126)
  take <- with_amatrix(policy = "cpu", keep_classes = TRUE,
                       code = function(x) list(diag(x), diag(x, names = FALSE)))
  for (shape in list(c(0L, 0L), c(0L, 3L), c(3L, 0L), c(1L, 1L), c(7L, 7L),
                     c(9L, 5L), c(5L, 9L), c(127L, 131L))) {
    m <- matrix(sample(c(0, 0, 0, -1, 3, NA_real_, Inf, -Inf, NaN),
                       prod(shape), replace = TRUE), shape[1L], shape[2L])
    if (length(m)) m[, 1L] <- 0
    for (named in c(FALSE, TRUE)) {
      labels <- function(n) if (named && n) paste0("a", seq_len(n))
      a <- new("dgeMatrix", Dim = shape, x = as.double(m),
               Dimnames = list(row = labels(shape[1L]), col = labels(shape[2L])))
      for (x in list(a, as(a, "CsparseMatrix"))) {
        expected <- list(diag(x), diag(x, names = FALSE))
        expect_identical(take(x), expected)
        if (length(m)) {
          y <- if (is(x, "dgCMatrix")) adgCMatrix(x, mode = "exact") else
            adgeMatrix(x, mode = "exact")
          expect_identical(list(diag(y), diag(y, names = FALSE)), expected)
        }
      }
    }
  }
})

test_that("diagonal reads preserve pending storage and creation semantics", {
  x <- new("dgeMatrix", Dim = c(17L, 23L), x = as.double(seq_len(17L * 23L)))
  y <- with_amatrix(keep_classes = TRUE, code = {
    z <- t(x)
    list(diag(z), z)
  })
  expect_identical(y[[1L]], diag(x))
  expect_true(.Call(am_force_host, y[[2L]]@x))
  z <- Matrix::Diagonal(5L)
  outcome <- function(expr) tryCatch(expr, error = conditionMessage)
  expected <- list(outcome(diag()), diag(3L), diag(1:4), diag(nrow = 5L, ncol = 3L),
                   diag(x = 0, nrow = 2L), diag(matrix(1:12, 3L)), diag(z),
                   diag(crossprod(x)), diag(x, , , FALSE))
  expect_identical(with_amatrix(keep_classes = TRUE, code = {
    list(outcome(diag()), diag(3L), diag(1:4), diag(nrow = 5L, ncol = 3L),
         diag(x = 0, nrow = 2L), diag(matrix(1:12, 3L)), diag(z),
         diag(crossprod(x)), diag(x, , , FALSE))
  }), expected)
  diag <- function(x) "caller"
  expect_identical(with_amatrix(keep_classes = TRUE, code = diag(x)), "caller")
})
