# Segment sum by group labels

Sum rows of `x` grouped by integer `labels`, dispatching to GPU when
available.

## Usage

``` r
am_segment_sum(x, labels, K)
```

## Arguments

- x:

  A numeric matrix or `adgeMatrix`.

- labels:

  Integer vector of group labels (1-based).

- K:

  Number of groups.

## Value

A `K`-by-`ncol(x)` matrix of group sums.

## See also

[`am_segment_mean`](https://bbuchsbaum.github.io/amatrix/reference/am_segment_mean.md),
[`am_scatter_mean`](https://bbuchsbaum.github.io/amatrix/reference/am_scatter_mean.md)

## Examples

``` r
x <- matrix(1:12, 6, 2)
labels <- c(1L, 2L, 1L, 3L, 2L, 1L)
am_segment_sum(x, labels, K = 3L)
#>      [,1] [,2]
#> [1,]   10   28
#> [2,]    7   19
#> [3,]    4   10
```
