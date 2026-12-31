# Mote bd-01MAZWD2430V0XGCGY8SD6F2D0. No RNG / matrix dimensions.
# R 4.3.2 x86_64-apple-darwin20 on Apple Silicon, Matrix 1.5-0, cold
# MLX fast build. Linking an arm64 Homebrew dylib left _mlx_add unresolved.
test_that("MLX detection follows the target R architecture", {
  skip_on_os("windows")
  package <- test_path("..", "..", "backends", "amatrix.mlx")
  skip_if_not(file.exists(file.path(package, "configure")), "needs the MLX source checkout")
  root <- withr::local_tempdir()
  dir.create(file.path(root, "src"))
  dir.create(file.path(root, "include", "mlx", "c"), recursive = TRUE)
  dir.create(file.path(root, "lib"))
  file.create(file.path(root, "include", "mlx", "c", "mlx.h"),
              file.path(root, "lib", "libmlxc.dylib"))
  file.copy(file.path(package, "configure"), root)
  file.copy(file.path(package, "src", "Makevars.in"), file.path(root, "src"))
  withr::local_dir(root)
  withr::local_envvar(c(MLX_C_PREFIX = root, MLX_PREFIX = root))
  for (target in c("x86_64-apple-darwin20", "aarch64-unknown-linux-gnu", "aarch64-apple-darwin20")) {
    withr::local_envvar(c(R_PLATFORM = target))
    messages <- system2("sh", "configure", stdout = TRUE, stderr = TRUE)
    expect_null(attr(messages, "status"), info = paste(messages, collapse = "\n"))
    config <- readLines("src/Makevars")
    expect_identical(any(grepl("-DHAVE_MLXC", config, fixed = TRUE)),
                     target == "aarch64-apple-darwin20", info = target)
  }
})
