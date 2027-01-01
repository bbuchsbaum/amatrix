# Using amatrix in Your Own Package

This article is for authors of packages that do matrix-heavy work and
want their users to be able to run it on a GPU, without the package
itself taking on any GPU code or system requirements.

## What do you actually have to change?

Usually three things: write the hot kernels with `amatrix` functions,
depend on `amatrix`, and convert results back at the end. Here is a
complete ridge regression that follows the pattern.

``` r

ridge_coef <- function(X, y, lambda) {
  xtx <- am_crossprod_add_diag(X, lambda)   # X'X + lambda * I
  xty <- crossprod(X, y)                    # X'y
  as.numeric(as.matrix(solve(xtx, xty)))    # back to a plain vector
}
```

There is no backend code in it, and it works on a plain matrix:

``` r

set.seed(1)
X <- matrix(rnorm(200 * 5), 200, 5)
y <- rnorm(200)

beta_plain <- ridge_coef(X, y, lambda = 0.5)
beta_ref <- as.numeric(solve(crossprod(X) + 0.5 * diag(5), crossprod(X, y)))
all.equal(beta_plain, beta_ref)
#> [1] TRUE
```

Acceleration is the *caller’s* choice. They wrap the design matrix once
and call the same function:

``` r

X_am <- adgeMatrix(X)                      # double precision, CPU-safe
all.equal(ridge_coef(X_am, y, 0.5), beta_ref)
#> [1] TRUE

X_fast <- adgeMatrix(X, mode = "float32")  # may use an accelerator
all.equal(ridge_coef(X_fast, y, 0.5), beta_ref, tolerance = 1e-4)
#> [1] TRUE
```

On a machine with no accelerator the last call simply runs on the CPU.

## Which functions should you learn first?

The exported API uses two prefixes: `amatrix_*` for session, backend and
diagnostic functions, and `am_*` for everything that computes. A package
author rarely needs more than these:

| Need | Use |
|----|----|
| Wrap a matrix | [`adgeMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/adgeMatrix.md), [`adgCMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/adgCMatrix.md), [`as_adgeMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/as_adgeMatrix.md) |
| Products | `%*%`, [`crossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md), [`tcrossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md), [`am_gemm()`](https://bbuchsbaum.github.io/amatrix/reference/am_gemm.md) |
| Weighted Gram matrices | [`am_crossprod_weighted()`](https://bbuchsbaum.github.io/amatrix/reference/am_crossprod_weighted.md), [`am_xty_weighted()`](https://bbuchsbaum.github.io/amatrix/reference/am_xty_weighted.md), [`am_crossprod_add_diag()`](https://bbuchsbaum.github.io/amatrix/reference/am_crossprod_add_diag.md) |
| Factor once, solve many times | [`am_chol_factor()`](https://bbuchsbaum.github.io/amatrix/reference/am_chol_factor.md) + [`am_chol_solve()`](https://bbuchsbaum.github.io/amatrix/reference/am_chol_solve.md), [`am_qr()`](https://bbuchsbaum.github.io/amatrix/reference/am_qr.md), [`am_svd_factor()`](https://bbuchsbaum.github.io/amatrix/reference/am_svd_factor.md) |
| Many regressions on one design | [`am_many_lm()`](https://bbuchsbaum.github.io/amatrix/reference/am_many_lm.md), [`am_lm_fit()`](https://bbuchsbaum.github.io/amatrix/reference/am_lm_fit.md), [`am_ridge_path()`](https://bbuchsbaum.github.io/amatrix/reference/am_ridge_path.md) |
| Truncated SVD | [`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md), [`am_block_lanczos()`](https://bbuchsbaum.github.io/amatrix/reference/am_block_lanczos.md), [`am_irlba()`](https://bbuchsbaum.github.io/amatrix/reference/am_irlba.md) |
| Back to base R | [`as.matrix()`](https://rdrr.io/r/base/matrix.html), [`as.numeric()`](https://rdrr.io/r/base/numeric.html) |
| See what ran where | [`amatrix_explain()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_explain.md), [`amatrix_backend_plan()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_plan.md), [`amatrix_fallback_log()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_fallback_log.md) |

## What goes in DESCRIPTION and NAMESPACE?

    Imports:
        amatrix

The optional backend packages do not belong in your `Imports`. Your
users install the one that matches their hardware; your package works
without any.

Operators such as `%*%`, `+` and `[` dispatch on amatrix objects with no
further setup. Ordinary functions are different: if your code calls one
of the following on an object that may be an amatrix matrix, import the
method so that R finds it from inside your namespace.

    crossprod  tcrossprod  solve  chol  qr  svd  eigen  diag  t
    rowSums  colSums  rowMeans  colMeans  norm  sweep  mean  which
    isSymmetric  kronecker  as.matrix

With roxygen2 that is one line per function you use:

``` r

#' @importMethodsFrom amatrix crossprod solve
#' @importFrom amatrix am_crossprod_add_diag
```

## Who decides about precision?

`mode = "float32"` (also spelled `mode = "fast"`) permits
single-precision arithmetic so that an accelerator can be used. Results
then carry about 7 significant digits instead of 16.

- **Prefer leaving the choice to the caller.** If your function accepts
  whatever matrix it is given, as `ridge_coef()` does, a user who cannot
  tolerate float32 simply does not ask for it.
- **If your package wraps internally**, expose the choice as an argument
  and default to double precision.
- **Check that your algorithm tolerates it.** Forming `X'X` squares the
  condition number, and iterative refinement or convergence tests with
  tolerances below about `1e-6` will not behave the same way in float32.

``` r

X_am@precision
#> [1] "strict"
X_fast@precision
#> [1] "fast"
```

## When is wrapping worth it, and when does it hurt?

Every amatrix operation carries a small fixed cost. On an Apple M3 Max,
a product of two wrapped 4 x 4 matrices takes about 2 microseconds,
against 0.3 for base R. Some `am_*` functions take tens of microseconds.

- **Worth it:** large matrices, the same matrix used many times (factor
  caching), and iterative algorithms that keep their data on the device.
- **Not worth it:** loops over many small matrices. Leave those in base
  R.

The *Performance* article has a recorded table of speed-ups by
operation, size and backend. The short version is that the gains are
largest for iterative, resident workloads and for the largest sizes, and
that a single dense product of moderate size is often no faster than a
tuned CPU BLAS.

Inside a loop, avoid pulling results back to R on every iteration.
[`as.matrix()`](https://rdrr.io/r/base/matrix.html) and
[`as.numeric()`](https://rdrr.io/r/base/numeric.html) copy from the
device; arithmetic between amatrix objects does not.

``` r

A <- adgeMatrix(crossprod(X) + diag(5))
fac <- am_chol_factor(A)          # factor once

B <- matrix(rnorm(15), 5, 3)
sol <- am_chol_solve(fac, B)      # reuse for every right-hand side
dim(sol)
#> [1] 5 3
```

## How do you test without a GPU?

Your continuous integration almost certainly has no accelerator. Three
tools cover that.

**1. Test numerical results on plain matrices.** They run everywhere,
and amatrix’s CPU path is the reference implementation.

**2. Check that your code really dispatches through a backend.**
[`amatrix_test_backend()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_test_backend.md)
builds a stand-in backend that computes on the CPU and counts calls;
[`amatrix_with_test_backend()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_with_test_backend.md)
registers it for the duration of a block.

``` r

backend <- amatrix_test_backend()

beta <- amatrix_with_test_backend({
  X_test <- adgeMatrix(X, backend = "amatrix_test")
  ridge_coef(X_test, y, 0.5)
}, backend = backend)

all.equal(beta, beta_ref)
#> [1] TRUE
backend$calls$crossprod      # the backend was used
#> [1] 2
```

**3. Guard expectations that need real hardware.**

``` r

test_that("device path keeps the factor resident", {
  amatrix_skip_if_no_accelerator()
  # ...
})
```

When you compare a float32 result with a double-precision reference, use
a tolerance around `1e-4`, not the default.

## How do you find out what happened?

``` r

amatrix_backend_plan(X_am, "matmul")$chosen
#> [1] "cpu"
nrow(amatrix_fallback_log())
#> [1] 0
```

`amatrix_explain(x, op)` prints the candidates and the reason for the
choice. A non-empty
[`amatrix_fallback_log()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_fallback_log.md)
means a backend was asked to do something and the CPU did it instead.

## Which hardware can your users expect to work?

Be specific with your own users. At the time of writing:

- **CPU**: always available and the reference for correctness.
- **Apple Silicon** (`amatrix.mlx`): the main accelerator; used
  automatically for `mode = "float32"` when installed.
- **NVIDIA, AMD and Intel GPUs** (`amatrix.arrayfire`,
  `amatrix.opencl`): the backends exist but have so far been certified
  only on Apple hardware. They are enabled on request with
  [`amatrix_use_gpu()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md).

[`amatrix_gpu_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)
reports what is installed and usable on the current machine.

## A short checklist

1.  Hot kernels use `am_*` functions or operators; no backend names in
    your code.
2.  `amatrix` is in `Imports`; backend packages are not.
3.  Methods for non-operator generics are imported.
4.  Results are converted with
    [`as.matrix()`](https://rdrr.io/r/base/matrix.html) /
    [`as.numeric()`](https://rdrr.io/r/base/numeric.html) at the
    boundary, not inside loops.
5.  Precision is the caller’s choice, or an argument that defaults to
    double.
6.  Tests pass on plain matrices, and one test uses
    [`amatrix_with_test_backend()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_with_test_backend.md).
