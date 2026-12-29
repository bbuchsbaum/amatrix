# Mote bd-01MAZZMH565R2RCMBYVX3JJBVE. R 4.3.2 x86_64-apple-darwin20
# Matrix 1.5-0. No seed. Cold strict CPU, general dense 0x1.
# DSYRK may reject lda = 0 in the installed Matrix.
test_that("class-preserving scopes follow the running release for empty products", {
  a <- new("dgeMatrix", Dim = c(0L, 1L))
  outcome <- function(expr) tryCatch(expr, error = conditionMessage)
  expect_identical(outcome(with_amatrix(keep_classes = TRUE, code = crossprod(a))),
                   outcome(crossprod(a)))
})
