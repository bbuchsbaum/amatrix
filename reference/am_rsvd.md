# Randomized truncated SVD (Halko et al. 2011)

Computes the leading singular values and vectors by random projection.
An `adgeMatrix` in `"fast"` precision can use a GPU backend, except in a
strict block or with `policy = "cpu"`. All other input uses
`irlba::svdr()`, or
[`svd()`](https://bbuchsbaum.github.io/amatrix/reference/svd-methods.md)
if 'irlba' isn't installed. For a sparse or transposed matrix, `svdr()`
calls this package's products, which follow their own rules.

## Usage

``` r
am_rsvd(x, k, n_oversamples = 10L, n_iter = 2L, ...)
```

## Arguments

- x:

  An `adgeMatrix` or plain numeric matrix.

- k:

  Number of singular values/vectors to compute.

- n_oversamples:

  Extra columns for the random projection (default 10). Increasing this
  improves accuracy at modest cost.

- n_iter:

  Number of power-iteration passes (default 2). More passes give better
  accuracy for matrices with slowly decaying spectra.

- ...:

  Ignored (for forward compatibility).

## Value

A list with components `u` (m x k), `d` (length-k singular values,
decreasing), and `v` (n x k).

## Details

With the MLX backend, the products with `x` run on the GPU in single
precision. The smaller steps between them run on the CPU in double
precision. `x` stays on the GPU afterwards, so another call with the
same matrix doesn't copy it again. Small problems are faster on the CPU
and stay there: those where `nrow(x) * ncol(x) * (k + n_oversamples)` is
below `getOption("amatrix.mlx.rsvd_min_work", 5e6)`. Set that option to
0 to always use MLX. Inside a `"gpu-required"` block the limit is
ignored.

## References

Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). Finding structure
with randomness: Probabilistic algorithms for constructing approximate
matrix decompositions. *SIAM Review*, 53(2), 217-288.

## See also

[`am_block_lanczos`](https://bbuchsbaum.github.io/amatrix/reference/am_block_lanczos.md),
[`am_eigh`](https://bbuchsbaum.github.io/amatrix/reference/am_eigh.md)

## Examples

``` r
A <- matrix(rnorm(200), nrow = 20)
res <- am_rsvd(A, k = 3L)
length(res$d)
#> [1] 3
```
