# Mote bd-01MB2DCAVWJK131029WRCMHRJT. R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
# No RNG. 2 x 3 dense double, fast automatic, resident recording MLX.
test_that("shared reductions never relabel the driver's reusable output", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.test.force = NULL))
  a <- matrix(as.double(1:6), 2L, dimnames = list(c("a", "b"), NULL))
  buffer <- unname(rowSums(a))
  b <- make_recording_backend(new.env(parent = emptyenv()), "rowSums", precision_modes = "fast")
  b$rowSums_resident <- function(...) buffer
  attr(b, "amatrix.fast_probe") <- list(
    available = b$available, precision_modes = b$precision_modes,
    ready = b$available, override = quote(amatrix.test.force)
  )
  attr(b, "amatrix.shared_margin") <- list(
    methods = b["rowSums_resident"],
    reduce = function(key, kind, remove, empty) buffer
  )
  amatrix_with_test_backend(local({
    x <- amatrix_bind_resident(adgeMatrix(a, mode = "fast", policy = "auto"), "mlx")
    on.exit(amatrix_release_resident(x), add = TRUE)
    expect_identical(rowSums(x), rowSums(a))
    expect_null(names(buffer))
  }), backend = b, name = "mlx")
})
