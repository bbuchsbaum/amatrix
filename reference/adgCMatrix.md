# Create a backend-aware sparse matrix

Converts a sparse or dense matrix to an `adgCMatrix` with the specified
backend, policy, and precision. This is the primary user-facing
constructor for sparse amatrix objects.

## Usage

``` r
adgCMatrix(
  x,
  mode = NULL,
  backend = NULL,
  preferred_backend = NULL,
  policy = NULL,
  precision = NULL
)
```

## Arguments

- x:

  A `dgCMatrix`, other `sparseMatrix`, or base R `matrix`.

- mode:

  One of `"exact"`, `"fast"` or its explicit alias `"float32"`; sets
  `backend`, `policy` and `precision` together (`NULL` uses the
  individual arguments). `"exact"` computes in double precision on the
  CPU. `"fast"` / `"float32"` **permits single-precision (float32)
  arithmetic**, about 7 significant digits instead of 16, so that an
  available accelerator can be used; results then differ from base R at
  roughly the `1e-6` relative level. With no accelerator available it
  falls back to the CPU in double precision.

- backend:

  Alias for `preferred_backend`; ignored when `preferred_backend` is
  non-`NULL`.

- preferred_backend:

  Single string naming the preferred compute backend.

- policy:

  Single string; one of `"auto"`, `"cpu"`, `"mlx"`, `"metal"`,
  `"arrayfire"`, `"opencl"`.

- precision:

  Single string; `"strict"` (double precision) or `"fast"` (single
  precision permitted).

## Value

An `adgCMatrix` with the data from `x` and the requested backend
metadata.

## Examples

``` r
m <- matrix(c(1, 0, 0, 2), nrow = 2)
S <- adgCMatrix(m)
S
#> An amatrix sparse matrix [cpu|policy=auto|precision=strict]
#> 2 x 2 sparse Matrix of class "adgCMatrix"
#>         
#> [1,] 1 .
#> [2,] . 2
```
