# Mote bd-01MB2H5B8ZZJ4GN45W8D1VH7DC, https://github.com/bbuchsbaum/amatrix/actions/runs/52672859540
# R 4.6.2, aarch64-apple-darwin, x86_64 Linux and Windows. No RNG.
# One character ID on a cold strict CPU result. The ALTREP Dataptr
# method used DATAPTR, no longer declared by R 4.6's public headers.
test_that("the result identity implementation builds with public R headers", {
  skip_on_cran()
  src <- testthat::test_path("..", "..", "src", "cpu_fast.c")
  skip_if_not(file.exists(src), "requires a source checkout")
  # A source checkout can also qualify another installed R without loading
  # its shared library into this process. Use its include directory only.
  headers <- Sys.getenv("AMATRIX_TEST_R_INCLUDE", R.home("include"))
  cc <- unname(Sys.which("cc"))
  skip_if_not(nzchar(cc), "requires a C compiler")
  out <- suppressWarnings(system2(cc, c("-fsyntax-only", "-Werror=implicit-function-declaration",
                                       "-I", shQuote(headers), shQuote(src)),
                                  stdout = TRUE, stderr = TRUE))
  expect_null(attr(out, "status"), info = paste(out, collapse = "\n"))
})
