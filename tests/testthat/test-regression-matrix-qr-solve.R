# Mote bd-01MB02491ATA6ZVNGR79F52KGN. R 4.5.1 aarch64-apple-darwin20.
# Deterministic 2 x 2 dense QR with two response columns, cold strict CPU.
# The exported generic was mistaken for a caller's override.
test_that("the ordinary scope can bind qr.solve after attaching amatrix", {
  local({
    qr.solve <- amatrix::qr.solve
    direct <- with_amatrix(keep_classes = TRUE, code = qr.solve)
    expect_false(identical(direct, qr.solve))
    a <- matrix(c(3, -2, 1, 4), 2L)
    factor <- qr(a)
    expect_identical(direct(factor, a), qr.solve(factor, a))
    expect_identical(direct(factor), qr.solve(factor))
    wrapped <- qr(adgeMatrix(a, mode = "exact"))
    expect_equal(as.matrix(direct(wrapped, a)), as.matrix(qr.solve(wrapped, a)))
    qr.solve <- function(...) "override"
    expect_identical(with_amatrix(keep_classes = TRUE, code = qr.solve(factor, a)), "override")
  })
})
