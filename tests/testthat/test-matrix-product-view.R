# Mote bd-01MB06XH93CDBWV6WWNVJP132J. Deterministic 3 x 2 by 2 x 4.
# R 4.5.1 (aarch64-apple-darwin20), recording MLX, fast, cold inputs.
test_that("ordinary products release their keys on success and driver errors", {
  withr::local_options(list(amatrix.defer_host = NULL,
                           amatrix.uncalibrated_min_elements = 0,
                           amatrix.mlx.available = TRUE))
  a <- methods::new("dgeMatrix", Dim = c(3L, 2L), x = as.double(1:6),
                    Dimnames = list(row = letters[1:3], k = letters[1:2]))
  b <- methods::new("dgeMatrix", Dim = c(2L, 4L), x = as.double(1:8),
                    Dimnames = list(k = letters[1:2], col = LETTERS[1:4]))
  wanted <- a %*% b
  route <- list(preferred = "mlx", precision = "fast", policy = "mlx")
  counter <- new.env(parent = emptyenv())
  be <- make_recording_backend(counter, c("matmul", "crossprod", "tcrossprod"))
  attr(be$supports, "amatrix.mlx.managed_upload") <- TRUE
  be$reusable_view <- function(x) FALSE
  store <- be$resident_store
  keys <- character()
  be$resident_store <- function(key, x) {
    keys <<- c(keys, key)
    store(key, x)
    if (length(keys) == 2L && failure == "store") stop("upload failed")
  }
  be$resident_view <- function(key, dim) {
    keys <<- c(keys, key)
    if (failure == "view") stop("view failed")
    if (failure == "shape") return(1.0)
    as.vector(be$resident_materialize(key))
  }
  amatrix_with_test_backend({
    for (failure in c("none", "store", "view", "shape")) {
      for (op in c("%*%", "crossprod", "tcrossprod")) {
        x <- if (op == "crossprod") t(a) else a
        y <- if (op == "tcrossprod") t(b) else b
        args <- .amatrix_scope_inputs(list(x, y), "mlx", "fast", "mlx")
        keys <- character()
        got <- .amatrix_matrix_product_view(x, y, args[[1L]], args[[2L]], op)
        if (failure == "none") {
          expect_identical(got, wanted)
        } else {
          expect_null(got)
        }
        expect_length(keys, if (failure == "store") 2L else 3L)
        expect_false(any(vapply(keys, be$resident_has, logical(1L))))
      }
    }
    # A transient failure must leave the normal execution path usable.
    failure <- "store"
    keys <- character()
    expect_identical(.amatrix_matrix_compute(route, a, b, "%*%"), wanted)
    expect_false(any(vapply(keys, be$resident_has, logical(1L))))
  }, backend = be, name = "mlx")
})
