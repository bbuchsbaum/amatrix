# amatrix.mlx 0.2.0

* The package now contains MLX 0.31.1, so `install.packages("amatrix.mlx")` is
  enough on Apple Silicon with macOS 14 or later. Homebrew is no longer needed.
  The binaries published as 0.1.0 were built without MLX and could not use the
  GPU.
* When building from source, `MLX_C_PREFIX` still selects an installed mlx-c.
  `AMATRIX_MLX_DOWNLOADS` names a directory that keeps the downloads.
* Requires `amatrix` 0.2.0 and declares the driver interface it implements.

# amatrix.mlx 0.1.0

* First tagged release of the MLX backend for `amatrix` (Apple Silicon GPU).
* Dense float32 products, Cholesky/QR/SVD paths, and resident (GPU-memory)
  execution; activates automatically on first use via `amatrix`'s contained
  probe.
* Source builds succeed on any platform: without `mlx-c` a mock bridge is
  compiled and the backend reports itself unavailable.
