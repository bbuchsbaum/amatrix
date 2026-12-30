test_that("short groups use R's list names, evaluation order and summary methods", {
  a <- new("dgeMatrix", Dim = c(2L, 2L), x = c(2, 5, -3, 7),
           Dimnames = list(letters[1:2], LETTERS[1:2]))
  expected <- list(rows = rowSums(a), cols = colMeans(a),
                   c(total = sum(rowSums(a)), peak = max(abs(colMeans(a)))),
                   root = sqrt(abs(min(rowMeans(a)))))
  grouped <- with_amatrix(keep_classes = TRUE, code = {
    list(rows = rowSums(a), cols = colMeans(a),
         c(total = sum(rowSums(a)), peak = max(abs(colMeans(a)))),
         root = sqrt(abs(min(rowMeans(a)))))
  })
  expect_identical(grouped, expected)
  reads <- 0L
  local({
    makeActiveBinding("operand", function() {
      reads <<- reads + 1L
      if (reads == 1L) a else t(a)
    }, environment())
    got <- with_amatrix(keep_classes = TRUE, code = list(v = rowSums(operand),
                                                       v = rowSums(operand)))
    expect_identical(got, list(v = rowSums(a), v = rowSums(t(a))))
  })
  expect_identical(reads, 2L)
  values <- with_amatrix(wrap = "a", code = list(first = a, second = a, rows = rowSums(a)))
  expect_s4_class(values$first, "adgeMatrix")
  expect_identical(values$first, values$second)
  expect_identical(values$rows, expected$rows)
  expect_identical(class(a)[1L], "dgeMatrix")
  result <- NULL
  out <- withVisible(with_amatrix(keep_classes = TRUE, code = {
    result <- list(mean = colMeans(a))
  }))
  expect_identical(out, withVisible(invisible(list(mean = colMeans(a)))))
  expect_null(result)
})

test_that("a masked combiner keeps lazy arguments and dynamic lookup", {
  a <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 1, 1, 2))
  reads <- 0L
  local({
    makeActiveBinding("list", function() {
      reads <<- reads + 1L
      function(x, ...) invisible(x)
    }, environment())
    got <- withVisible(with_amatrix(keep_classes = TRUE,
                                   code = list(rowMeans(a), colMeans(unbound))))
    expect_identical(got, withVisible(invisible(rowMeans(a))))
  })
  expect_identical(reads, 1L)
  local({
    delayedAssign("max", stop("unused"))
    expect_identical(with_amatrix(keep_classes = TRUE, code = list(rowSums(a))),
                     list(rowSums(a)))
  })
  local({
    # A masked function can ask its caller for a name absent from the syntax.
    list <- function(...) eval.parent(quote(qr(a)))
    x <- adgeMatrix(a, mode = "exact")
    a <- x
    got <- with_amatrix(keep_classes = TRUE, code = list(rowMeans(a)))
    expect_identical(got, qr(amatrix_materialize_host(x)))
  })
})

test_that("nested summaries resolve each call and operand in evaluation order", {
  a <- new("dgeMatrix", Dim = c(2L, 2L), x = c(2, -2, 1, -5))
  b <- a + 3
  local({
    here <- environment()
    # The first sum has already been selected when this promise runs.
    delayedAssign("x", {
      assign("sum", function(...) 99, here)
      assign("x", b, here)
      a
    })
    got <- with_amatrix(keep_classes = TRUE, code = c(
      total = sum(rowSums(x)), peak = max(abs(colMeans(x))), last = sum(colSums(x))
    ))
    expect_identical(got, c(total = base::sum(rowSums(a)), peak = max(abs(colMeans(b))),
                            last = 99))
  })
  local({
    here <- environment()
    makeActiveBinding("x", function() {
      assign("max", function(z) substitute(z), here)
      a
    }, here)
    got <- with_amatrix(keep_classes = TRUE, code = c(
      total = sum(rowSums(x)), peak = max(abs(colMeans(unbound)))
    ))
    expect_identical(got, list(total = sum(rowSums(a)), peak = quote(abs(colMeans(unbound)))))
  })
})

test_that("grouped warnings keep the original summary call", {
  observe <- function(value) {
    warnings <- list()
    result <- withCallingHandlers(value, warning = function(w) {
      warnings[[length(warnings) + 1L]] <<- list(conditionCall(w), conditionMessage(w))
      invokeRestart("muffleWarning")
    })
    list(result, warnings)
  }
  a <- new("dgeMatrix", Dim = c(2L, 1L), x = c(-2, -3))
  b <- new("dgeMatrix", Dim = c(0L, 2L))
  expect_identical(
    observe(with_amatrix(keep_classes = TRUE, code = c(sqrt(colMeans(a)), min(rowSums(b))))),
    observe(c(sqrt(colMeans(a)), min(rowSums(b))))
  )
})

test_that("flat result lists preserve partial names, duplicates and ordinary inputs", {
  x <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 1, 1, 2),
           Dimnames = list(letters[1:2], LETTERS[1:2]))
  for (a in list(x, as(x, "CsparseMatrix"), as.matrix(x))) {
    expected <- list(rowSums(a), v = colMeans(a), crossprod(a), v = a %*% a, a)
    actual <- withVisible(with_amatrix(keep_classes = TRUE, code =
      list(rowSums(a), v = colMeans(a), crossprod(a), v = a %*% a, a)))
    expect_identical(actual, withVisible(expected))
    z <- a %*% a
    got <- with_amatrix(keep_classes = TRUE, code = {
      local_product <- a %*% a
      list(value = local_product, cols = colMeans(local_product))
    })
    expect_identical(got, list(value = z, cols = colMeans(z)))
    expect_false(exists("local_product", inherits = FALSE))
  }
  # The final list can refer to a name redefined in the same frame.
  expect_identical(with_amatrix(keep_classes = TRUE, code = {
    rowSums <- colMeans
    list(rowSums(x))
  }), list(colMeans(x)))
  expect_identical(with_amatrix(keep_classes = TRUE, code = {
    list <- c
    list(rowSums(x), colMeans(x))
  }), c(rowSums(x), colMeans(x)))
  many <- as.call(c(list(quote(list)), rep(list(quote(rowSums(x))), 65L)))
  got <- eval(substitute(with_amatrix(keep_classes = TRUE, code = expr), list(expr = many)))
  expect_identical(got, eval(many))
})

test_that("fallthrough and a failing grouped input do not replay earlier arguments", {
  old <- list(amatrix_default_policy(), amatrix_default_precision())
  reads <- integer()
  x <- matrix(1:4, 2L)
  local({
    for (i in 1:3) {
      makeActiveBinding(paste0("operand", i), local({
        k <- i
        function() {
          reads <<- c(reads, k)
          if (k == 2L) stop("middle operand")
          x
        }
      }), environment())
    }
    expect_error(with_amatrix(policy = "cpu", precision = "strict", keep_classes = TRUE,
      code = list(rowSums(operand1), crossprod(operand2), colMeans(operand3))),
      "middle operand")
  })
  expect_identical(reads, 1:2)
  expect_identical(list(amatrix_default_policy(), amatrix_default_precision()), old)
})
