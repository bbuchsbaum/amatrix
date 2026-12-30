# Mote bd-01MB23E5VHK415443F2QT9RKDR. No RNG. Cold CPU, strict,
# class-preserving scope. R 4.3.2 x86_64-apple-darwin20, Matrix 1.5-0
# (nested 3 x 3 triangular input), and R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3 (a failing promise before the input has a shape).
test_that("factor calls preserve Matrix errors when evaluating the first argument", {
  calls <- function() {
    list(qr = function(x) qr(x), chol = function(x) chol(x),
         Cholesky = function(x) Cholesky(x), chol2inv = function(x) chol2inv(x),
         lu = function(x) lu(x), BunchKaufman = function(x) BunchKaufman(x),
         Schur = function(x) Schur(x), nested = function(x) chol2inv(chol(x)))
  }
  ordinary <- calls()
  scoped <- with_amatrix(policy = "cpu", precision = "strict", keep_classes = TRUE, code = {
    f <- calls
    environment(f) <- environment()
    f()
  })
  observe <- function(expr) tryCatch(expr, error = conditionMessage)
  for (op in names(ordinary)) {
    n <- 0L
    got <- observe(scoped[[op]]({ n <- n + 1L; stop("factor input") }))
    expect_identical(got, observe(ordinary[[op]](stop("factor input"))), info = op)
    expect_identical(n, 1L, info = op)
  }
  m <- Matrix::triu(Matrix::Matrix(matrix(c(8, 2, 1, 2, 6, 3, 1, 3, 7), 3), sparse = FALSE))
  expect_identical(observe(scoped$nested(m)), observe(ordinary$nested(m)))
})
