# Mote bd-01MB1T63V7C2YASHQ20927M1E9. No RNG or input matrix. Cold MLX
# certification startup, before precision selection. R 4.5.1 on
# aarch64-apple-darwin20 with Matrix 1.7-8. The installed DESCRIPTION
# was mistaken for a source checkout and pkgload failed in the child.
test_that("MLX certification finds actual R and C sources when using an installed build", {
  root <- .amatrix_source_tree_dir()
  expect_true(is.null(root) || file.exists(file.path(root, "DESCRIPTION")))
  if (!is.null(root)) {
    expect_true(file.exists(file.path(root, "R", "zzz.R")))
    expect_true(file.exists(file.path(root, "src", "init.c")))
  }
  if (file.exists(test_path("..", "..", "src", "init.c"))) {
    expect_identical(root, normalizePath(test_path("..", ".."), winslash = "/"))
  }
})
