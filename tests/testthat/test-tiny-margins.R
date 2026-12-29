test_that("tiny summaries survive R replacement, reuse, serialization and collection", {
  a <- new("dgeMatrix", x = c(1, 2, -3, 4, 5, 6), Dim = c(2L, 3L))
  x <- adgeMatrix(a, mode = "exact")
  for (op in list(rowSums, colSums, rowMeans, colMeans)) {
    reference <- op(a)
    for (i in seq_len(18L)) v <- op(x)
    expect_identical(v, reference)
    v[1] <- 1e10
    names(v) <- seq_along(v)
    expect_identical(op(x), reference)
    # These copies share the same object id and finalizer environment.
    changed <- x
    changed@x[2L] <- 100
    reshaped <- x
    reshaped@Dim <- rev(x@Dim)
    titled <- x
    titled@Dimnames <- list(rows = letters[1:2], cols = LETTERS[1:3])
    roundtrip <- unserialize(serialize(x, NULL))
    for (other in list(changed, reshaped, titled, roundtrip)) {
      expect_identical(op(other), op(amatrix_materialize_host(other)))
      expect_identical(op(x), reference)
    }
    expect_identical(op(x, na.rm = TRUE), op(a, na.rm = TRUE))
  }
  # Weak records must not retain a discarded input in a long R session.
  collected <- FALSE
  exercise <- function() {
    z <- adgeMatrix(a, mode = "exact")
    reg.finalizer(z@finalizer_env, function(e) collected <<- TRUE)
    for (i in seq_len(16L)) invisible(rowSums(z))
    invisible(NULL)
  }
  exercise()
  gc()
  gc()
  expect_true(collected)
})

test_that("warm summaries recheck live device overrides, drivers and residency", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.test.force = NULL,
                            amatrix.uncalibrated_min_elements = 0))
  count <- new.env(parent = emptyenv())
  backend <- make_recording_backend(count, supported_ops = c("rowSums", "colSums"),
                                    precision_modes = "fast")
  backend$supports <- function(op, x, y = NULL) isTRUE(getOption("amatrix.test.force"))
  attr(backend$supports, "amatrix.dense_min_dim") <-
    list(override = quote(amatrix.test.force), rowSums = 32L, colSums = 32L)
  h <- matrix(c(1, 2, -3, 4, 5, 6), 2L)
  ops <- function(x) list(rowSums(x), colSums(x), rowMeans(x), colMeans(x))
  amatrix_with_test_backend({
    x <- adgeMatrix(h, precision = "fast", backend = "mlx")
    for (i in 1:16) result <- ops(x)
    expect_identical(result, ops(h))
    expect_null(count$rowSums)
    unrelated <- amatrix_bind_resident(adgeMatrix(h + 1, precision = "fast",
                                                 backend = "mlx"), "mlx")
    on.exit(amatrix_release_resident(unrelated), add = TRUE)
    for (i in 1:16) result <- ops(x)
    expect_identical(result, ops(h))
    expect_null(count$rowSums)
    withr::with_options(list(amatrix.test.force = TRUE), {
      expect_identical(ops(x), ops(h))
      expect_identical(count$rowSums, 2L)
      expect_identical(count$colSums, 2L)
    })
    expect_identical(ops(x), ops(h))
    other <- new.env(parent = emptyenv())
    replacement <- make_recording_backend(other, supported_ops = c("rowSums", "colSums"))
    amatrix_with_test_backend({
      expect_identical(ops(x), ops(h))
      expect_identical(other$rowSums, 2L)
      expect_identical(other$colSums, 2L)
    }, backend = replacement, name = "mlx")
    withr::with_options(list(amatrix.test.force = TRUE), {
      x <- amatrix_bind_resident(x, "mlx")
      on.exit(amatrix_release_resident(x), add = TRUE)
      expect_identical(ops(x), ops(h))
      expect_true(amatrix_residency_info(x)$live)
    })
  }, backend = backend, name = "mlx")
})
