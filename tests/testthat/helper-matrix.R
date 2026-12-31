# Compare with an independent double solve and the shape used by the
# installed Matrix. Matrix 1.5 keeps a vector RHS as one matrix column.
expect_vector_solve <- function(actual, reference, info = NULL) {
  if (packageVersion("Matrix") < "1.6-0") {
    expect_s4_class(actual, "adgeMatrix")
    expect_equal(as.matrix(actual), as.matrix(reference), tolerance = 1e-10, info = info)
  } else {
    expect_identical(class(actual), "numeric")
    expect_type(actual, "double")
    expect_null(dim(actual))
    expect_equal(actual, reference, tolerance = 1e-10, info = info)
  }
}

.factor_outcome <- function(expr) {
  # Matrix 1.5 warns about sparse row permutations in qr.R().
  messages <- character()
  value <- withCallingHandlers(expr, warning = function(w) {
    messages <<- c(messages, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
  list(value = value, warnings = messages)
}
