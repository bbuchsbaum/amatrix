# Mote bd-01MAZ0EGR9Z5THHZ8NTKNHRZVD. No RNG. 3x2 CPU strict, cold.
# R 4.3.2 x86_64-apple-darwin20. Install amatrix with Matrix 1.5-4.1,
# then load the same build with 1.6-5. validObject() looked up mMatrix.
# R 4.5.1 aarch64-apple-darwin20. Install with 1.6-5 and load with
# 1.7-3. A stale class union added replValueSp to the dense wrappers.
test_that("wrapped classes inherit the running Matrix hierarchy", {
  parents <- c(adgeMatrix = "dgeMatrix", adgCMatrix = "dgCMatrix",
               adlgeMatrix = "lgeMatrix", adlgCMatrix = "lgCMatrix")
  for (cls in names(parents)) {
    parent <- parents[[cls]]
    expect_setequal(methods::extends(cls),
                    c(cls, "aMatrix", methods::extends(parent)))
  }
  m <- matrix(c(2, 0, 1, 0, 0, 3), 3)
  for (x in list(adgeMatrix(m, mode = "exact"), adgCMatrix(m, mode = "exact"),
                 new_adlgeMatrix(m > 0, preferred_backend = "cpu", precision = "strict"),
                 new_adlgCMatrix(m > 0, preferred_backend = "cpu", precision = "strict"))) {
    expect_true(validObject(x))
    expect_true(is(x, parents[[class(x)[1L]]]))
  }
})
