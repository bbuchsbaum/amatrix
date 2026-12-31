# Mote bd-01MAW5QR579WD4JTRWRPMSVQSX. No RNG, R 4.5.1 aarch64-apple-darwin20.
# CPU placeholder and recording device, strict deferred resident path.
# Shapes 3 x 5, 1024 x 1024 and 65536 x 32768 (2^31 elements).
test_that("a deferred intermediate costs no dense host vector, including on disk", {
  make <- function(dim) new_adgeMatrix_deferred(dim, preferred_backend = "cpu")
  x <- make(c(1024L, 1024L))
  bytes <- serialize(x@x, NULL, version = 3L)
  expect_lt(length(bytes), 4096)
  expect_equal(length(x@x), 1024^2)
  expect_true(all(is.nan(x@x[c(1L, 9L, 1024L^2)])))
  expect_true(is.nan(unserialize(bytes)[1L]))
  # Only attempt long lengths with a compact representation. A regression
  # to a materialized placeholder must never allocate 16 GiB during tests.
  if (length(bytes) < 4096 && .Machine$sizeof.pointer == 8L) {
    big <- make(c(65536L, 32768L))
    expect_identical(length(big@x), 2^31)
    expect_true(is.nan(big@x[[2^31]]))
    expect_lt(length(serialize(big@x, NULL)), 4096)
  }
})

test_that("deferred placeholder reads, writes and serialization retain vector semantics", {
  x <- new_adgeMatrix_deferred(c(3L, 5L), preferred_backend = "cpu")
  expect_true(validObject(x))
  expect_identical(x@x, rep(NaN, 15))
  y <- x@x
  y[3L] <- 7
  expect_identical(unserialize(serialize(y, NULL)), replace(rep(NaN, 15), 3, 7))
  expect_true(all(is.nan(x@x)))
  expect_length(new_adgeMatrix_deferred(c(0L, 3L))@x, 0L)
  expect_error(new_adgeMatrix_deferred(c(-1L, 2L)))
  expect_error(new_adgeMatrix_deferred(c(1L, NA_integer_)))
})

test_that("repeated access to a downloaded deferred result reuses its host data", {
  if (!isTRUE(capabilities("profmem"))) skip("R was built without memory profiling")
  calls <- new.env(parent = emptyenv())
  with_registered_backend("host_cache", make_recording_backend(calls), {
    m <- matrix(rep(c(1, 2), 2^19), 1024L)
    d <- new_adgeMatrix_deferred(dim(m), preferred_backend = "host_cache")
    key <- .amatrix_next_resident_key("host_cache")
    .amatrix_get_backend("host_cache")$resident_store(key, m)
    .amatrix_bind_resident(d, "host_cache", key)
    first <- amatrix_materialize_host(d)
    expect_identical(as.matrix(first), m)
    log <- tempfile()
    on.exit(unlink(log), add = TRUE)
    utils::Rprofmem(log, threshold = 8 * length(m) - 1)
    host <- tryCatch(amatrix_materialize_host(d), finally = utils::Rprofmem(NULL))
    expect_identical(host, first)
    expect_length(grep("^[0-9]+ ", readLines(log, warn = FALSE)), 0L)
    amatrix_release_resident(d)
  })
})
