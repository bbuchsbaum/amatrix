# Getting started with backend-aware matrices in amatrix

``` r

library(amatrix)
```

`amatrix` speeds up matrix calculations in R and can run large ones on a
GPU. You wrap a matrix once, and then use it with familiar functions
such as `%*%`,
[`crossprod()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md)
and [`solve()`](https://rdrr.io/r/base/solve.html). Everything in this
article runs on the CPU, so you don’t need a GPU to follow it.

The example is a common one: many regressions that share one design
matrix. You will fit them in one call, reuse the work for a second set
of responses, and see where each calculation ran. If you already have
code that uses the Matrix package, start with
[`vignette("matrix-code", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/matrix-code.md)
instead.

## What do your inputs look like?

``` r

c(
  observations = nrow(X),
  predictors = ncol(X),
  responses = ncol(Y)
)
#> observations   predictors    responses 
#>          120            6            8
```

`X` is an ordinary R matrix with one row per observation and one column
per predictor. Each column of `Y` is a separate response, and all of
them share the same `X`. The data are simulated, so we know that a
linear model fits.

## How do I fit many regressions at once?

``` r

X_am <- adgeMatrix(X)
fit <- am_many_lm(X_am, Y, method = "qr", include_fitted = TRUE, include_residuals = TRUE)
dim(coef(fit))
#> [1] 6 8
```

[`adgeMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/adgeMatrix.md)
wraps a dense matrix. For a sparse one, use
[`adgCMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/adgCMatrix.md).
[`am_many_lm()`](https://bbuchsbaum.github.io/amatrix/reference/am_many_lm.md)
then fits every column of `Y` in one call. The coefficients have one row
per predictor and one column per response. It doesn’t add an intercept
unless you set `intercept = TRUE`.

## Can I reuse the work for new responses?

Yes. Most of the work in a regression is factorizing `X`. If `X` stays
the same, `amatrix` keeps the factorization and uses it again:

``` r

X_cache_am <- adgeMatrix(X)
fit_a <- am_many_lm(X_cache_am, Y[, 1:4, drop = FALSE], method = "qr", cache = TRUE)
fit_b <- am_many_lm(X_cache_am, Y[, 5:8, drop = FALSE], method = "qr", cache = TRUE)

c(first_call = fit_a$cache_reused, second_call = fit_b$cache_reused)
#>  first_call second_call 
#>       FALSE        TRUE
```

The first call computes the QR factorization, and the second one reuses
it. Pass the same wrapped object each time.

## How well do the models fit?

``` r

r2 <- 1 - fit$rss / colSums(Y^2)

summary_tbl <- data.frame(
  response = colnames(Y),
  rss = round(fit$rss, 3),
  sigma2 = round(fit$sigma2, 4),
  r2 = round(r2, 3)
)

knitr::kable(summary_tbl, align = "lrrr", row.names = FALSE)
```

| response   |   rss | sigma2 |    r2 |
|:-----------|------:|-------:|------:|
| response_1 | 4.402 | 0.0386 | 0.980 |
| response_2 | 6.406 | 0.0562 | 0.964 |
| response_3 | 3.696 | 0.0324 | 0.961 |
| response_4 | 4.614 | 0.0405 | 0.992 |
| response_5 | 4.157 | 0.0365 | 0.990 |
| response_6 | 3.890 | 0.0341 | 0.994 |
| response_7 | 4.913 | 0.0431 | 0.956 |
| response_8 | 4.789 | 0.0420 | 0.949 |

`rss` is the residual sum of squares and `sigma2` is the estimated error
variance. We simulated errors with a variance of 0.04, and the estimates
are close to that. Because the models have no intercept, `r2` here is
relative to zero and not to the mean.

![](amatrix_files/figure-html/fitted-response-plot-1.png)

The points fall close to the dashed line, where the fitted and observed
values are equal.

## Where did it run?

[`amatrix_trace()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md)
runs some code and lists the operations that `amatrix` carried out:

``` r

run <- amatrix_trace(crossprod(X_am))
run$events[c("op", "backend", "device", "precision", "reason")]
#>          op backend device precision       reason
#> 1 crossprod     cpu    cpu    strict strict input
```

This one ran on the CPU in double precision, which is the default. The
reason `strict input` means that the matrix doesn’t allow single
precision, so `amatrix` didn’t consider a GPU.

[`amatrix_gpu_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)
lists the GPU packages and whether each one works on your computer.

## How do I use a GPU?

Install a GPU package, then allow single precision. The simplest way is
to wrap the matrix with `mode = "fast"`. The rest of the code stays the
same:

``` r

X_fast <- adgeMatrix(X, mode = "fast")
fit_fast <- am_many_lm(X_fast, Y)
```

There are two other ways. A
[`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md)
block works on ordinary matrices, and
[`amatrix_use_gpu()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md)
changes the default for the session:

``` r

fit_fast <- with_amatrix(wrap = "X", precision = "fast", code = am_many_lm(X, Y))

amatrix_use_gpu(precision = "fast")   # applies to matrices you wrap afterwards
fit_fast <- am_many_lm(adgeMatrix(X), Y)
```

The session default doesn’t change calls on plain R or Matrix objects.

These examples use the default `method = "normal"`, because its products
can run on a GPU. With `amatrix.mlx`, `method = "qr"` is computed on the
CPU. The normal equations are less accurate when predictors are nearly
collinear, more so in single precision, so check the results on your own
data.

For products, `amatrix` uses the GPU only when it expects that to be
faster. The small matrices in this article would stay on the CPU either
way.
[`vignette("gpu", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/gpu.md)
covers installation, all three routes, and what to do if the GPU isn’t
used.

## Where next?

- [`vignette("matrix-code", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/matrix-code.md):
  speed up code that already uses Matrix
- [`vignette("gpu", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/gpu.md):
  run large calculations on a GPU
- [`vignette("performance", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/performance.md):
  when `amatrix` is faster
- [`vignette("package-authors", package = "amatrix")`](https://bbuchsbaum.github.io/amatrix/articles/package-authors.md):
  use it in your own package
- [`?am_many_lm`](https://bbuchsbaum.github.io/amatrix/reference/am_many_lm.md),
  [`?am_ridge_path`](https://bbuchsbaum.github.io/amatrix/reference/am_ridge_path.md)
  and
  [`?am_rsvd`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md):
  more model fitting and decompositions
