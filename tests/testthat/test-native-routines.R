# The library sets R_forceSymbols(), so .Call("name") is an error. Some callers
# catch errors and use slower R code instead, which would hide the mistake.

native_call_targets <- function(ns) {
  targets <- list()
  walk <- function(x, where) {
    if (is.call(x)) {
      if (identical(x[[1L]], quote(.Call)) && length(x) > 1L) {
        targets[[length(targets) + 1L]] <<- list(where = where, routine = x[[2L]])
      }
      for (j in seq_along(x)) {
        if (!identical(x[[j]], quote(expr = ))) walk(x[[j]], where)
      }
    } else if (is.pairlist(x) || is.expression(x)) {
      for (j in seq_along(x)) {
        if (!identical(x[[j]], quote(expr = ))) walk(x[[j]], where)
      }
    }
  }
  for (name in ls(ns, all.names = TRUE)) {
    fn <- get(name, envir = ns)
    if (is.function(fn) && !is.primitive(fn) && identical(environment(fn), ns)) {
      walk(formals(fn), name)
      walk(body(fn), name)
    }
  }
  targets
}

test_that("native routines are called by symbol, not by name", {
  targets <- native_call_targets(asNamespace("amatrix"))
  expect_gt(length(targets), 20L)
  by_name <- Filter(function(x) is.character(x$routine), targets)
  expect_identical(vapply(by_name, `[[`, "", "where"), character())
})

test_that("block routines with an R fallback reach their compiled code", {
  ns <- asNamespace("amatrix")
  set.seed(11)
  z <- matrix(rnorm(24), 8L)
  basis <- qr.Q(qr(matrix(rnorm(16), 8L)))
  expect_identical(
    ns$.amatrix_block_reorth(z, basis, TRUE),
    .Call(ns$amatrix_block_reorth_bridge, z, basis, TRUE)
  )
  expect_identical(
    ns$.amatrix_block_reorth_prefix(z, basis, 1L, TRUE),
    .Call(ns$amatrix_block_reorth_prefix_bridge, z, basis, 1L, TRUE)
  )
  expect_identical(
    ns$.amatrix_block_thin_qr(z),
    .Call(ns$amatrix_block_thin_qr_bridge, z)
  )
})
