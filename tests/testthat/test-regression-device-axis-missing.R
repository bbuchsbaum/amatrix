# Mote bd-01MB2CWNJ1Q9634DBSBNWBYM15. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No RNG. 4 x 2 dense, fast, cold and resident.
# MLX reduced NA, NaN and Inf - Inf to the same float NaN.
test_that("device sums and means preserve Matrix's missing and arithmetic NaNs", {
  withr::local_options(list(amatrix.optional_backends = FALSE,
                            amatrix.uncalibrated_min_elements = 0))
  backend <- make_recording_backend(new.env(parent = emptyenv()),
    supported_ops = c("rowSums", "colSums"), precision_modes = "fast")
  as_device <- function(v) {
    v[is.na(v)] <- NaN
    unname(v)
  }
  backend$rowSums <- function(x, ...) as_device(base::rowSums(as.matrix(x), ...))
  backend$colSums <- function(x, ...) as_device(base::colSums(as.matrix(x), ...))
  backend$rowSums_resident <- function(key, ...)
    as_device(base::rowSums(backend$resident_materialize(key), ...))
  backend$colSums_resident <- function(key, ...)
    as_device(base::colSums(backend$resident_materialize(key), ...))
  a <- new("dgeMatrix", Dim = c(4L, 2L), x = c(NA, NaN, Inf, -Inf, 1, 2, -Inf, 3),
           Dimnames = list(letters[1:4], LETTERS[1:2]))
  summarize <- function(x)
    list(rowSums(x), colSums(x), rowMeans(x), colMeans(x))
  ref <- summarize(a)
  amatrix_with_test_backend({
    cold <- adgeMatrix(a, policy = "mlx", precision = "fast")
    expect_identical(summarize(cold), ref)
    bound <- amatrix_bind_resident(cold, backend = "mlx")
    on.exit(amatrix_release_resident(bound), add = TRUE)
    expect_identical(summarize(bound), ref)
  }, backend = backend, name = "mlx")
})
