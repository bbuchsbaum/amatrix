# Is an accelerator backend usable in this session?

Reports whether at least one registered non-CPU backend says it is
available, confirms GPU hardware and has not been marked unhealthy.

## Usage

``` r
amatrix_has_accelerator()
```

## Value

`TRUE` or `FALSE`.

## See also

[`amatrix_skip_if_no_accelerator`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_skip_if_no_accelerator.md),
[`amatrix_gpu_status`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)

## Examples

``` r
amatrix_has_accelerator()
#> [1] FALSE
```
