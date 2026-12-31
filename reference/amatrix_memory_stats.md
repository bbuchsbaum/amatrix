# Report GPU residency, CPU workspace and model cache usage

Returns a snapshot of GPU device memory usage and model cache occupancy
for the current session. Backends that expose a `memory_usage()` method
contribute device byte counts; backends without that method show `NA`
for byte fields.

## Usage

``` r
amatrix_memory_stats()
```

## Value

An object of class `amatrix_memory_stats` with components

- residency:

  data.frame with one row per registered backend and columns `backend`
  (character), `resident_objects` (integer count of GPU-resident R
  objects), `bytes_used` (numeric, device bytes in use, or `NA`), and
  `bytes_total` (numeric, total device capacity, or `NA`).

- model_cache:

  List with `n_entries` (integer, number of cached matrix factors) and
  `max_size` (integer or `Inf`, the cache size limit).

- cpu_workspace:

  List giving the number of idle buffers, their total `bytes`, the
  `max_bytes` limit and the cumulative number of `reuses` in this
  session.

- cpu_solve:

  Order of the last cached linear system and its total storage in bytes,
  both zero when the cache is empty.

## Details

On Apple Silicon, x86-64 Linux and x86-64 Windows, amatrix can reuse up
to 64 MiB of idle storage for dense results between 512 KiB and 8 MiB.
Other platforms default to zero. Set
`options(amatrix.cpu_workspace_mb = 0)` to disable reuse or choose a
limit in MiB up to 64. The limit is applied on the next eligible
allocation, memory report or
[`amatrix_gc()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gc.md)
call. A buffer becomes eligible only after R collects its last owner.

Dense CPU solves can reuse one double-precision LU factorization up to
order 2048. A private copy of the coefficients is checked before every
reuse. The two arrays use at most 64 MiB plus 8 KiB of pivots. Set
`options(amatrix.cache_lu = FALSE)` to disable this cache. Call
[`amatrix_gc()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gc.md)
to release it immediately.

## See also

[`amatrix_gc`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gc.md),
[`amatrix_residency_info`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_residency_info.md)

## Examples

``` r
stats <- amatrix_memory_stats()
print(stats)
#> -- amatrix memory stats ----------------------------------------
#>   model cache: 0 entries (max: unlimited)
#>   CPU workspace: 0.0 / 64.0 MiB idle (0 buffers, 0 reuses)
#>   residency:
#>     cpu           0 resident object(s)
#> ----------------------------------------------------------------
```
