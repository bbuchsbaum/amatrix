# Mote bd-01MAZ7V3XYMB6GYX3X64CVD81R
# Seed 7081, 129 x 65 double matrix, named axes, fast precision.
# Cold upload and explicit resident binding with a recording backend.
# R 4.5.1, arm64-apple-darwin20. Native upload probes use the same input.
test_that("dense uploads can request base storage without changing other backends", {
  set.seed(7081)
  source <- matrix(rnorm(129L * 65L), 129L,
                   dimnames = list(r = as.character(1:129), c = NULL))
  for (ask_matrix in c(TRUE, FALSE)) {
    counter <- new.env(parent = emptyenv())
    backend <- make_recording_backend(counter)
    store <- backend$resident_store
    backend$resident_store <- function(key, x) {
      counter$received <- x
      store(key, x)
    }
    if (ask_matrix) attr(backend$resident_store, "amatrix.base_matrix") <- TRUE
    with_registered_backend("host_view_test", backend, {
      for (explicit in c(TRUE, FALSE)) {
        wrapped <- adgeMatrix(source, preferred_backend = "host_view_test", precision = "fast")
        if (explicit) {
          amatrix_bind_resident(wrapped, "host_view_test")
        } else {
          .amatrix_prepare_resident_arg(wrapped, "host_view_test")
        }
        if (ask_matrix) {
          expect_identical(counter$received, source)
        } else {
          expect_identical(class(counter$received)[[1L]], "dgeMatrix")
        }
        expect_identical(as.matrix(counter$received), source)
        expect_identical(as.matrix(wrapped), source)
        amatrix_release_resident(wrapped)
      }
      expect_identical(counter$resident_store, 2L)
    })
  }
})

# Run explicitly in a fresh hardware worker so the probe and the
# allocation profiler do not interfere with unrelated package tests.
if (nzchar(Sys.getenv("AMATRIX_TEST_UPLOAD_BACKEND"))) {
  test_that("native dense upload does not detach read-only double inputs", {
    skip_if_not(capabilities("profmem"))
    name <- match.arg(Sys.getenv("AMATRIX_TEST_UPLOAD_BACKEND"),
                      c("mlx", "metal", "opencl", "arrayfire"))
    # ArrayFire's CPU runtime has the same upload path but is refused by
    # amatrix_use_gpu(), so switch its probe on directly.
    if (name == "arrayfire") {
      expect_true(getFromNamespace("amatrix_arrayfire_enable_probe", "amatrix.arrayfire")())
    } else {
      expect_identical(amatrix_use_gpu(name, quiet = TRUE), name)
    }
    backend <- .amatrix_get_backend(name)
    set.seed(7081)
    original <- matrix(rnorm(129L * 65L), 129L)
    key <- paste0("upload-test-", name)
    on.exit(backend$resident_drop(key), add = TRUE)
    backend$resident_store(key, original)
    backend$resident_drop(key)
    log <- tempfile()
    on.exit(unlink(log), add = TRUE)
    for (via_binding in c(FALSE, TRUE)) {
      x <- adgeMatrix(original, preferred_backend = name, precision = "fast")
      view <- as.matrix(x)
      utils::Rprofmem(log, threshold = 8 * length(original) - 1)
      tryCatch({
        if (via_binding) amatrix_bind_resident(x, name) else backend$resident_store(key, view)
      }, finally = utils::Rprofmem(NULL))
      large <- grep("^[0-9]+ ", readLines(log), value = TRUE)
      expect_length(large, 0L)
      data <- if (via_binding) as.matrix(amatrix_materialize_host(x)) else
        backend$resident_materialize(key)
      expect_equal(data, original, tolerance = 1e-4)
      expect_identical(view, original)
      if (via_binding) amatrix_release_resident(x) else backend$resident_drop(key)
    }
  })
}
