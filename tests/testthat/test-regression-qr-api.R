# Mote bd-01MB087BXY1WAD2NRTX3RQZ3B4. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3, cold strict CPU and factor reuse. Seed 41273, 1x1, 4x4
# and 9x3, vector and 5-column responses. R CMD check --as-cran flagged
# two LINPACK symbols despite declarations in the local Applic.h.
test_that("QR projections avoid R's private fitted and residual routines", {
  path <- testthat::test_path("..", "..", "src", "cpu_qr.c")
  skip_if_not(file.exists(path), "source package check")
  calls <- readLines(path, warn = FALSE)
  expect_false(any(grepl("F77_CALL\\s*\\(\\s*(dqrrsd|dqrxb)\\s*\\)", calls)))
})

test_that("the registered qr.X method has a help alias", {
  path <- testthat::test_path("..", "..", "man", "amatrix-methods-internal.Rd")
  skip_if_not(file.exists(path), "source package check")
  rd <- tools::parse_Rd(path)
  aliases <- Filter(function(x) identical(attr(x, "Rd_tag"), "\\alias"), rd)
  expect_true("qr.X,amQR-method" %in% unlist(aliases, use.names = FALSE))
})

test_that("both projections of a full rank QR match R for all response columns", {
  set.seed(41273)
  for (shape in list(c(1L, 1L), c(4L, 4L), c(9L, 3L))) {
    m <- shape[[1L]]
    a <- matrix(rnorm(prod(shape)), m)
    x <- methods::new("dgeMatrix", x = as.vector(a), Dim = shape)
    qr0 <- base::qr(a)
    for (y in list(rnorm(m), matrix(rnorm(m * 5L), m))) {
      expected <- list(base::qr.fitted(qr0, y), base::qr.resid(qr0, y))
      got <- with_amatrix(policy = "cpu", precision = "strict", keep_classes = TRUE,
                          code = {
                            factor <- qr(x)
                            list(qr.fitted(factor, y), qr.resid(factor, y))
                          })
      expect_identical(got, expected)
    }
  }
})
