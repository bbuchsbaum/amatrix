# Using amatrix in Your Own Package

This article is for authors of packages that do matrix-heavy work and
want their users to be able to run it on a GPU, without the package
itself taking on any GPU code or system requirements.

## What do you actually have to change?

Usually four things: put the calculation in one
[`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md)
block, write the hot kernels with `amatrix` functions, let the caller
choose the precision, and convert results back at the end. Here is a
complete ridge regression that follows the pattern.

``` r

ridge_fit <- function(X, Y, lambda, precision = "strict", policy = NULL) {
  if (is.null(dim(Y))) Y <- matrix(Y, ncol = 1L)
  amatrix::with_amatrix(precision = precision, policy = policy,
                        wrap = c("X", "Y"), code = {
    G <- amatrix::am_crossprod_add_diag(X, lambda)   # X'X + lambda * I
    as.matrix(solve(G, crossprod(X, Y)))             # back to a plain matrix
  })
}
```

There is no backend code in it, and it works on plain matrices. The
result has one column per response. By default it computes in double
precision:

``` r

set.seed(1)
X <- matrix(rnorm(200 * 5), 200, 5)
y <- rnorm(200)

beta_ref <- as.numeric(solve(crossprod(X) + 0.5 * diag(5), crossprod(X, y)))
all.equal(as.numeric(ridge_fit(X, y, 0.5)), beta_ref)
#> [1] TRUE
```

The caller decides whether to allow acceleration:

``` r

beta_fast <- ridge_fit(X, y, 0.5, precision = "fast")   # allow acceleration
all.equal(as.numeric(beta_fast), beta_ref, tolerance = 1e-4)
#> [1] TRUE
```

`precision = "fast"` allows a GPU but does not promise one. Products go
to the GPU only where `amatrix` expects to save time. Your users also
need a GPU package. On an Apple M3 Max with MLX, this function ran
entirely on the CPU for an 8,000 x 300 matrix. At 20,000 x 600, both
products ran on the GPU. With no accelerator, everything runs on the
CPU.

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
| See what ran where | [`amatrix_trace()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md), [`amatrix_explain()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_explain.md), [`amatrix_backend_plan()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_plan.md) |

Take care with
[`am_block_lanczos()`](https://bbuchsbaum.github.io/amatrix/reference/am_block_lanczos.md),
[`am_irlba()`](https://bbuchsbaum.github.io/amatrix/reference/am_irlba.md)
and
[`am_sinkhorn()`](https://bbuchsbaum.github.io/amatrix/reference/am_sinkhorn.md).
Their `mode` argument allows single precision by default for plain
matrices, even in a block with `precision = "strict"`. Wrap their
inputs, as `ridge_fit()` does, or pass `mode = "exact"`.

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

- **Make it an argument that defaults to double**, as `ridge_fit()`
  does. The function then gives the same precision whatever the session
  settings are.
- **Check that your algorithm tolerates it.** Forming `X'X` squares the
  condition number, and iterative refinement or convergence tests with
  tolerances below about `1e-6` will not behave the same way in float32.

The argument takes priority over other ways of asking for float32:

| The caller | `ridge_fit()` computes in |
|----|----|
| Passes a plain matrix | double |
| Has called `amatrix_use_gpu(precision = "fast")` | double |
| Passes a matrix wrapped with `mode = "fast"` | double, from a local copy |
| Sets `precision = "fast"` | float32 where a GPU is used |
| Sets `precision = "fast"`, but wrapped `X` as strict | double |

So turning on fast precision for the session does not speed up a
function that defaults to `"strict"`, and nothing warns the caller. Say
so in your help page, and tell readers to set `precision = "fast"`. A
double copy of a fast matrix cannot restore digits that were already
lost.

Name every matrix argument in `wrap`. The block takes its double copies
only of the inputs you name there.

### A function that follows the caller’s matrix

The alternative is to leave out the block and the argument:

``` r

ridge_coef <- function(X, y, lambda) {
  xtx <- am_crossprod_add_diag(X, lambda)
  xty <- crossprod(X, y)
  as.numeric(as.matrix(solve(xtx, xty)))
}

X_am <- adgeMatrix(X)                      # double precision
X_fast <- adgeMatrix(X, mode = "float32")  # allows acceleration
all.equal(ridge_coef(X_am, y, 0.5), beta_ref)
#> [1] TRUE
all.equal(ridge_coef(X_fast, y, 0.5), beta_ref, tolerance = 1e-4)
#> [1] TRUE
```

Here the wrapped matrix decides, so `ridge_coef(X_fast, ...)` can use
float32 where `ridge_fit(X_fast, ...)` does not. Use this form when
callers wrap a matrix once and pass it to many functions, as in a
fitting loop. Use `ridge_fit()` for a function that most people call on
plain matrices. Avoid mixing the two in one package, because the same
call would then give different precision from one function to the next.

## How does the caller choose a GPU?

Through `policy`. Keep `policy = NULL` as your default, which inherits
the session’s choice, including a preference for the CPU.

`policy = "gpu"` prefers an eligible GPU and permits CPU execution. It
does not change the precision: with `precision = "strict"`, all the work
stays on the CPU.

`policy = "gpu-required"` is for hardware tests. It needs
`precision = "fast"`, skips the size limits for supported products, and
stops with an error unless at least one operation is confirmed on a GPU.
It also stops if a GPU operation fails or is declined once started, and
the CPU takes over. MLX can decline a solve this way when the system is
poorly conditioned. Planned CPU work is allowed. In `ridge_fit()`, the
diagonal update always runs on the CPU and the solve may do so too. The
error lists what ran and, where known, why it ran on the CPU. The check
happens when the block ends, so it cannot undo side effects.

``` r

ridge_fit(X, y, 0.5, precision = "fast", policy = "gpu-required")
```

## When is wrapping worth it, and when does it hurt?

Every amatrix operation carries a small fixed cost. On an Apple M3 Max,
a product of two wrapped 4 x 4 matrices takes about 2 microseconds,
against 0.3 for base R. Some `am_*` functions take tens of microseconds.

- **Worth it:** large matrices, the same matrix used many times (factor
  caching), and iterative algorithms that keep their data on the device.
- **Not worth it:** loops over many small matrices. Leave those in base
  R.

[`vignette("performance", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/performance.md)
has timings by operation and size. GPU gains are largest for some
iterative methods and for the largest dense products. A single product
of moderate size is often no faster than on the CPU with a fast BLAS.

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

[`amatrix_trace()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md)
runs a call and lists the operations that completed:

``` r

run <- amatrix_trace(ridge_fit(X, y, 0.5))
run$events[c("op", "backend", "device", "reason")]
#>          op backend device         reason
#> 1 crossprod     cpu    cpu   strict block
#> 2  add_diag     cpu    cpu host-only step
#> 3 crossprod     cpu    cpu   strict block
#> 4     solve     cpu    cpu           <NA>
```

A device of `"unknown"` means that the driver could not confirm where
the operation ran. Older drivers may need an update to report it. Some
functions are not traced.
[`?amatrix_trace`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md)
lists what is covered.

Two other tools help with planning, but neither proves that a GPU was
used:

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
- **Apple Silicon** (`amatrix.mlx`): the main accelerator. Once it is
  installed, large calculations can use it whenever single precision is
  allowed.
- **Other GPUs** (`amatrix.arrayfire` for NVIDIA, `amatrix.opencl` for
  the rest): these backends exist but have so far been tested only on
  Apple hardware. The user turns one on by name, for example with
  `amatrix_use_gpu("opencl")`.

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
5.  Precision is an argument that defaults to double, and the help page
    says so.
6.  Tests pass on plain matrices, and one test uses
    [`amatrix_with_test_backend()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_with_test_backend.md).
