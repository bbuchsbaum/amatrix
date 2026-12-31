# Row and column means

Compute row or column means of a matrix or `aMatrix`, dispatching to an
accelerated backend when one is available.

## Usage

``` r
am_rowmeans(x, na.rm = FALSE)

am_colmeans(x, na.rm = FALSE)
```

## Arguments

- x:

  A matrix or `aMatrix` object.

- na.rm:

  Logical; if `TRUE`, `NA` values are excluded before averaging. Default
  `FALSE`.

## Value

A numeric vector of length `nrow(x)` (`am_rowmeans`) or `ncol(x)`
(`am_colmeans`).

## Examples

``` r
m <- matrix(1:12, 3, 4)
am_rowmeans(m)
#> [1] 5.5 6.5 7.5
am_colmeans(m)
#> [1]  2  5  8 11
```
