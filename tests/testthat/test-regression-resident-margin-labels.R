# Mote bd-01MB05PWC2RRZ6REBSNB4KJ48H. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No seed. General 2x3 dense, fast, cold and resident.
test_that("axis reductions preserve Matrix labels when a driver returns bare doubles", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.defer_host = FALSE,
                            amatrix.uncalibrated_min_elements = 0))
  count <- new.env(parent = emptyenv())
  backend <- make_recording_backend(count, supported_ops = c("rowSums", "colSums"),
                                    precision_modes = "fast")
  backend$rowSums <- function(x, ...) unname(base::rowSums(as.matrix(x)))
  backend$colSums <- function(x, ...) unname(base::colSums(as.matrix(x)))
  backend$rowSums_resident <- function(key, ...)
    unname(base::rowSums(backend$resident_materialize(key)))
  backend$colSums_resident <- function(key, ...)
    unname(base::colSums(backend$resident_materialize(key)))
  a <- new("dgeMatrix", Dim = c(2L, 3L), x = as.double(1:6),
           Dimnames = list(person = letters[1:2], day = letters[3:5]))
  ref <- list(rowSums(a), colSums(a), rowMeans(a), colMeans(a))
  amatrix_with_test_backend({
    got <- with_amatrix(policy = "mlx", precision = "fast", keep_classes = TRUE,
                        code = list(rowSums(a), colSums(a), rowMeans(a), colMeans(a)))
    expect_identical(got, ref)
    m <- adgeMatrix(a, policy = "mlx", precision = "fast")
    .amatrix_prepare_resident_arg(m, "mlx")
    on.exit(amatrix_release_resident(m), add = TRUE)
    expect_identical(list(rowSums(m), colSums(m), rowMeans(m), colMeans(m)), ref)
  }, backend = backend, name = "mlx")
})
