# amatrix Quality Tracking: Accuracy & Performance

This document is the authoritative methodology reference for verifying that
amatrix is numerically correct and fast. Read it before adding a new op, before
interpreting a test failure, and before comparing benchmark numbers.

---

## 1. Two Pillars

| Pillar | Mechanism | Runs in CI? |
|--------|-----------|-------------|
| **Accuracy** | testthat conformance suite | Yes — every `devtools::test()` |
| **Performance** | `tools/benchmark-regression.R` | No — run manually by developer |

Every exported op must appear in both pillars. The coverage table in §4 tracks
current status.

---

## 2. Accuracy Methodology

### 2.1 Principle

Every exported op has a named base-R reference function. The test asserts:

```
max|am_result − ref| / max(|ref|, 1e-12)  <  tol
```

`expect_equal(..., tolerance = tol)` in testthat implements this as a relative
comparison.

### 2.2 Tolerances

| Context | Tolerance | Rationale |
|---------|-----------|-----------|
| GPU backends (MLX, ArrayFire) | `1e-4` | Float32 arithmetic; a GEMM over p columns accumulates O(p) ULPs. 1e-4 is conservative but not loose. |
| CPU backend | `1e-10` | Native float64; no precision gap. |
| Factorisation output (eigenvectors, singular vectors) | residual-based | Vectors are sign/rotation-ambiguous. Test `‖A·V − V·Λ‖_F / ‖A‖_F` instead. Threshold: `sqrt(tol)`. |
| Statistical ops (`am_covariance`) | same as above | Float32 covariance deviates ≈1e-6 vs `cov()` on typical data; 1e-4 GPU tol comfortably covers this. |
| `am_dist` vs `dist()` | `max(tol, 1e-6)` | `am_dist` uses the GEMM identity (‖x‖²+‖y‖²−2x·y); `dist()` uses direct element-wise sum. Both are float64-correct but differ by ≈1e-6, so CPU tolerance is floored at 1e-6 rather than 1e-10. |
| Algorithm convergence (am_rsvd, block Lanczos) | reconstruction error | `‖A − Â‖_F / ‖A‖_F ≤ 10 × optimal + 0.15` |

### 2.3 Test Organisation

```
tests/testthat/
  test-cross-backend-conformance.R   # primary per-op × per-backend harness
  test-conformance.R                 # basic dense/sparse alignment (1e-10)
  test-chol-factor.R                 # Cholesky factor lifecycle
  test-svd-factor.R                  # SVD factor, PCA, projection
  test-block-lanczos.R               # Block Lanczos convergence
  test-backend-integration.R         # QR decomposition across backends
  test-dispatch-primitives.R         # S4 dispatch correctness
  test-residency-lifecycle.R         # GPU residency management
  test-gemm-dist.R                   # .am_gemm, tiled am_dist
```

The cross-backend harness runs `.run_backend_conformance(backend, tol)` for every
available backend. GPU backends are auto-skipped when not installed.

### 2.4 Adding a New Op

1. Add a check inside `.run_backend_conformance()` with a clearly named
   `label = tag("<op_name>")`.
2. Name the base-R reference in the comment immediately above the check.
3. Update the coverage table in §4.
4. If the op is algorithm-level (iterative, non-deterministic), add a dedicated
   `test_that(...)` block and test reconstruction/residual, not raw values.

### 2.5 Interpreting Failures

- **GPU failure, CPU pass:** likely a float32 precision issue. Check if tol=1e-4
  is actually tight enough for this op at this problem size.
- **CPU failure:** genuine bug. The CPU backend is pure float64; numerical
  disagreement with base R at 1e-10 is always a defect.
- **Both fail:** API mismatch (wrong reference function, wrong `dimnames`, etc.)
  or a constructor/dispatch regression.

---

## 3. Performance Methodology

### 3.1 Protocol

| Parameter | Value |
|-----------|-------|
| Reps | 7 for dense, 5 for sparse products, 3 for sparse iterative methods |
| Metric | `median_ms` (median wall time in milliseconds) |
| Comparison | `speedup_vs_cpu = cpu_ms / backend_ms` |
| Clock | `bench::hires_time()` if available, otherwise `Sys.time()` |

The worker runs one untimed call for dense operations and requests
garbage collection before starting each timer.

**Standard suites**

- `dense`: `matmul`, `crossprod`, `covariance`, `dist`, `chol`, `solve_rhs`,
  `eigen_sym`, `many_lm`, `rsvd`, `svd`, `sinkhorn`
- `sparse`: `spmv`, `spmm`, `block_lanczos`, `svd_factor_subspace`

The CPU supplies the reference. Workers can request MLX, OpenCL and Metal.
Metal supports the sparse suite. ArrayFire requires explicit opt-in and
is subject to the platform safety checks.

On Apple Silicon, `mlx` workers are enabled by default. Set
`AMATRIX_BENCHMARK_MLX_WORKERS=0` to disable them. For a specific installed
build, set `AMATRIX_BENCHMARK_LIBRARY` to its library directory. The worker
checks that the loaded package matches that path. Set
`AMATRIX_BENCHMARK_GIT_SHA` to the commit used for that installation.
Without it, the history records the installed revision as unknown.
The default uses the source checkout and captures its commit at startup.

Each GPU worker checks native availability before applying benchmark
overrides. Set `AMATRIX_MLX_PROBE_GPU=0`, `AMATRIX_METAL_PROBE_GPU=0`,
`AMATRIX_OPENCL_PROBE_GPU=0` or `AMATRIX_ARRAYFIRE_PROBE_GPU=0` to skip
the corresponding probe. A failed or disabled probe leaves the requested
rows unavailable, even if a backend was already registered.

Each backend and operation runs in its own `Rscript` worker. A segfault
or native abort is recorded as a `crash` incident. Other workers can
continue.

For MLX spectral benchmarks, prefer fresh one-shot `Rscript -e` cells per
operation rather than combined file-entry workers. See
`planning_docs/mlx-spectral-benchmark-instability.md`.

**Dense sizes**

| Label | n | p | Notes |
|-------|---|---|-------|
| small | 256 | 32 | Cold-start / threshold regime |
| medium | 1024 | 128 | Main workload |
| large | 4096 | 128 | Memory-pressure regime |
| xlarge | 4096 | 1024 | Wide dense inputs |

`am_dist` input is capped at 512 rows. `am_sinkhorn` uses square positive
inputs of order 128, 512, 1024 and 2048 for 25 iterations.

Sparse inputs have 4,000 × 1,000 or 8,000 × 2,000 entries. Products use
densities of 0.1%, 0.5%, 1% and 5%, with a vector or 8 or 32 dense columns
on the right. Iterative methods use 5% density.

`tools/benchmark-regression.R` also auto-discovers repo-local optional backend
builds from `.tmp/opencl-lib`, `.tmp/lib`, `.tmp/backends-lib`, and
`.tmp/metal-lib`, so MLX, OpenCL, and Metal can be benchmarked directly from
this checkout when those backend packages are present.

### 3.2 Baseline File

```
tools/baseline.csv                     <- machine-local baseline snapshot
tools/benchmark-results/<timestamp>/   <- per-run artifacts
```

- The baseline stores canonical key columns plus `median_ms` for successful
  rows only.
- Each run writes:
  - `raw-results.csv` with one row per benchmark cell
  - `summary.csv` with CPU-relative speedups and baseline ratios
  - `incidents.csv` with `error`, `crash`, and `unavailable` rows
  - `metadata.rds` with host and runtime metadata
- **Baseline is machine-specific.** Numbers from a MacBook M3 are not comparable
  to numbers from an AWS g4dn instance. Regenerate after hardware changes.

### 3.3 Workflow

```bash
# First run on a machine (or after hardware change / major refactor):
Rscript tools/benchmark-regression.R --update

# Subsequent runs — compare to saved baseline:
Rscript tools/benchmark-regression.R

# Focus a run while debugging:
Rscript tools/benchmark-regression.R --backends=cpu,mlx --suites=sparse
```

The script prints a regression summary, an incident summary, and the artifact
paths for the run. Regressions are reported with
`ratio_vs_baseline = current_ms / baseline_ms`.

### 3.4 Regression Threshold

**>20% slower** than baseline triggers a manual review. This is intentionally
loose to absorb OS scheduling noise. A genuine regression (algorithm change,
extra allocation, routing regression) typically appears as >50%.

Do not update the baseline to mask a regression. Fix the code first.

The cold path constructs fresh `adgeMatrix` or `adgCMatrix` inputs inside
the timed closure. Warm dense rows reuse inputs. Warm sparse products
use the `resident` variant. Sparse iterative methods reuse their left
operand on the warm path. MLX, Metal and ArrayFire also bind it to the
selected backend before the timed loop. OpenCL does not pre-bind it in
this harness. The `svd_factor_subspace` timing clears the factor cache
on each warm call. It covers only the sparse subspace method, so
`am_svd_factor` retains partial benchmark coverage in section 4.2.4.

### 3.5 Interpreting Speedup

`speedup_vs_cpu` is the ratio of CPU median time to this backend's median time.
Values < 1.0 mean the backend is *slower* than CPU (common at small sizes due to
PCIe/Metal overhead). This is expected and not a bug — the routing thresholds in
`planning_docs/backend-benchmarks.md` exist precisely to avoid GPU dispatch below
the crossover point.

---

### 3.6 CPU comparison with Matrix

The [paired comparison](benchmarks/matrix-core-20261229.csv) uses
preconstructed inputs on an Apple M3 Max with R 4.5.1, Matrix 1.7-3
and Apple Accelerate. The original 28 cases cover 14 operations on
32 × 32 and 512 × 512 matrices. The full set adds sizes 1, 2, 4, 8 and
16. A win means the median paired ratio of Matrix time to amatrix time
exceeds one. No tolerance band or rounding is applied to decide a win.

| Call path | Original wins | All wins | Median speedup | Minimum speedup | Rounds faster |
|---|---:|---:|---:|---:|---:|
| Ordinary classes, strict | 28/28 | 98/98 | 3.19× | 1.132× | 5,863/5,880 |
| Ordinary classes, automatic | 28/28 | 98/98 | 2.84× | 1.080× | 5,864/5,880 |
| Wrapped block, strict | 28/28 | 98/98 | 2.53× | 1.151× | 5,871/5,880 |
| Wrapped block, automatic | 28/28 | 98/98 | 2.23× | 1.092× | 5,869/5,880 |
| Wrapped S4 methods, strict | 28/28 | 90/98 | 1.71× | 0.962× | 5,424/5,880 |
| Wrapped S4 methods, automatic | 28/28 | 88/98 | 1.51× | 0.815× | 5,216/5,880 |

`keep` and `auto-keep` in the CSV use `keep_classes = TRUE` on the same
ordinary Matrix operands as the reference. The check requires identical
classes and dimension labels, valid S4 results and matching compressed
indices. `scoped` and `auto` use `wrap = TRUE`. Both kinds of block bind
the operators once. The last two rows use S4 directly on wrapped objects.
Plain re-exported constructors outside either block retain Matrix behavior.

All S4 ties and losses were dense `rowSums()` and `colMeans()` at sizes
1 through 8 in strict mode and through 16 in automatic mode. The only
tie was strict `rowSums()` at size 8. Automatic mode allows float32 and
had MLX available. Section 3.7 measures routing and transfers independently.

Six fresh processes per mode at `43bdfd0` each ran
ten rounds per case, alternating call order. Each round used the median
of 500 iterations for sizes through 32 or 40 iterations at size 512.
Construction, entry into the block, first dispatch and the correctness
check are outside the timer. Inputs use seed 42, general dense storage
even at size 1, and compressed sparse storage at 1% density for the
original sizes or 1/n for the added sizes. The script compares values
and attributes after conversion to ordinary matrices with tolerances
of 1e-10 in strict mode and 1e-4 in automatic mode. Timed automatic calls
disable deferred device downloads. Times and R allocation counts are
separate medians. Device allocations are outside R's allocation counter.

To check consistency across sessions, the CSV also reports how many
processes had a median ratio above one and the range of those medians.
Each of the four block modes won all 98 cases in each of six processes.
The lowest within-process median across those modes was 1.048×.
For direct S4, automatic column means at size 32 came close to a tie
in one process (1.00004×). Use the unrounded ratios to count wins.

Install the package and `bench`, set `R_LIBS` to the library under test,
and run each command in a fresh process. On Apple Silicon use a top-level
`Rscript -e` entry for MLX workers.

```sh
export AMATRIX_BENCH_ROUNDS=10
Rscript --vanilla tools/benchmark-matrix-core.R --paired --tiny
Rscript --vanilla tools/benchmark-matrix-core.R --paired --tiny --scoped
Rscript --vanilla -e 'source("tools/benchmark-matrix-core.R")' --paired --tiny --scoped --auto
Rscript --vanilla tools/benchmark-matrix-core.R --paired --tiny --keep-classes
Rscript --vanilla -e 'source("tools/benchmark-matrix-core.R")' --paired --tiny --keep-classes --auto
Rscript --vanilla -e 'source("tools/benchmark-matrix-core.R")' --paired --tiny --auto
Rscript --vanilla tools/benchmark-matrix-setup.R --blocks
```

To check every case, save the paired CSV from each process and summarize
files from one mode at a time. Set the same `AMATRIX_BENCH_ROUNDS` for
both commands. Omit `--tiny` on both to check only the original 28 cases.
The optional `--require-faster` flag gives a nonzero exit status if any
case has a median paired ratio at or below 1. The full CSV is still
written. Missing or duplicate measurements fail validation.

```sh
export AMATRIX_BENCH_ROUNDS=10
for run in 1 2 3 4 5 6; do
  Rscript --vanilla tools/benchmark-matrix-core.R --paired --tiny --scoped > "scoped-$run.csv"
done
Rscript --vanilla tools/summarize-matrix-core.R --tiny --require-faster scoped-[1-6].csv > summary.csv
```

The [original unpaired script](benchmarks/matrix-original-20261229.csv)
had lower amatrix medians in all 28 cases over six processes. Run it
without flags. The median speedup was 1.75×, with 166 wins out of 168
individual comparisons. Scaling at size 512 took 90.4 µs against
154.6 µs for Matrix. The closest result, the 512 × 512 dense product,
took 495.7 µs against 497.5 µs. The 1.004× ratio is close enough to
parity that the order could easily change on another run.
The [earlier comparison with `eb6c612`](benchmarks/matrix-legacy-20261228.csv)
records the starting point for the original workload.

#### Startup and conversion costs

`tools/benchmark-matrix-setup.R --blocks` times a whole function, including
entry and exit. The [short loop comparison](benchmarks/matrix-blocks-20261229.csv)
used three fresh processes per revision and seven rounds per process.
Across sizes 1, 4 and 16, the median for one product fell from 11.85 µs at
`5e02537` to 9.82 µs at `dc4c70c` and 7.75 µs at `6083889`. The first
two builds ran in interleaved order. At `43bdfd0` one product took
7.79 µs against 2.99 µs for Matrix. At all three sizes the block won
at eight products or more. The table gives the last run.

| Products per 4 × 4 block | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Matrix (µs) | 2.99 | 5.45 | 10.17 | 19.50 | 38.15 | 75.60 |
| Ordinary classes, strict (µs) | 7.79 | 8.65 | 10.46 | 13.86 | 20.77 | 34.32 |
| Median paired speedup | 0.39× | 0.64× | 0.98× | 1.41× | 1.84× | 2.19× |

The [function comparison](benchmarks/matrix-prepared-20261229.csv)
runs the same loop at `6083889` with `--prepared`, creating both functions outside
the timer. It repeats `--blocks` alongside it in three fresh processes
per mode, seven rounds each. At sizes 1, 4 and 16 the reusable function
won all 18 comparisons, with a median speedup of 2.75×. A single 4 × 4
product took 1.23 µs versus 2.99 µs for Matrix, or 7.83 µs when the call
also created the block.

The same script's [`--inputs` test](benchmarks/matrix-inputs-20261229.csv)
times conversion and the first write separately. Computing column means
from a 1024 × 1024 base matrix inside a named-input block took 126 µs,
including adoption, versus 661 µs for base R and 1,281 µs for explicit
Matrix construction and reduction. Writing to the wrapper allocated an
independent payload. The [`--outputs` test](benchmarks/matrix-outputs-20261229.csv)
uses 4 × 4 host inputs. Materializing an ordinary dense or compressed
Matrix took 0.57 and 0.62 µs, respectively. Explicit S4 coercion took
about 19.15 µs for each.

#### Mixed products and factorizations

Three independent processes tested each of the following sets of
operations on CPU. The speedup for a case is the median of the three
within-process median ratios. Times and error bounds are in the CSV files.

| Set | Faster cases | Median speedup |
|---|---:|---:|
| [Sparse and dense products](benchmarks/matrix-mixed-20261229.csv) | 72/72 | 4.30× |
| [Widths near panel boundaries](benchmarks/matrix-mixed-edges-20261229.csv) | 126/126 | 3.11× |
| [One wrapped operand](benchmarks/matrix-plain-20261229.csv) | 138/138 | 1.67× |
| [Wrapped QR and LU helpers](benchmarks/matrix-factors-20261229.csv), unnamed / named | 44/44 each | 1.96× / 2.06× |
| [Ordinary QR and LU helpers](benchmarks/matrix-factors-20261229.csv), unnamed / named | 44/44 each | 4.39× / 4.47× |

Run `tools/benchmark-matrix-mixed.R` without flags, with `--edges` and
with `--plain`. Set `AMATRIX_BENCH_ROUNDS=11` and use `AMATRIX_BENCH_SEED`
values 251219 through 251221. For `tools/benchmark-matrix-factors.R`,
use 12 rounds, seeds 736211 through 736213 and each combination of
`--named` and `--keep-classes`. The factor comparison uses separate
input objects and caches for each package. QR and LU application use
precomputed factors. Validation and host conversion are outside the timer.

#### Choosing CPU settings on Apple Silicon

Two experiments on the M3 Max compared implementations within amatrix.
The [sparse panel experiment](benchmarks/matrix-sparse-panels-20261229.csv)
used a compressed `S` with dimensions `m × k` and a wrapped dense `X`
with dimensions `n × k`. It varied the width and alignment in one build,
checking every result against Matrix before timing. For the eight shapes
eligible for the wider panel, a 128-byte aligned row of 16 doubles beat
eight doubles in all 48 comparisons. Median speedups were 1.16× for
`tcrossprod(S, X)` and 1.14× for `tcrossprod(X, S)`. Each shape and order
ran with worker caps of 1, 3 and 6. Each of seven rounds randomized the
order of the kernels. The cap is an upper bound. Small products can use
one worker throughout.

The [arithmetic experiment](benchmarks/matrix-arithmetic-workers-20261229.csv)
varied the worker cap in a trial build that allowed parallel execution
at every size in the table. Each of 11 rounds rotated the implementations
in random order, ran garbage collection before each group of 17 calls
and counted buffer reuses. The times are medians of the group medians.
At 512 × 512, addition of two different matrices took 55.0 µs with one
worker and 43.7 µs with four. Scaling took 39.7 µs with one worker and
42.0 µs with four. By 640 × 640 all three operations benefited from
parallel execution. These measurements informed the thresholds in
[`cpu_fast.c`](../src/cpu_fast.c). They do not estimate single-call latency
in an empty session.

A [separate allocation test](benchmarks/matrix-arithmetic-allocation-20261229.csv)
compared worker caps of 1 and 4 with 14 calls per group. With the workspace
disabled, the four-worker version won all 16 comparisons. For 512 × 512
scaling, the median fell from 167.2 to 96.6 µs. With the 64 MiB pool it
rose from 37.9 to 42.6 µs. The CSV gives total reuses across all groups.
The first call after clearing the pool needs fresh storage.

On Apple Silicon, commit `43bdfd0` starts parallel arithmetic at 1 MiB
of output when the allocator has to supply new storage. When it can
reuse storage, the threshold is 2 MiB for a second matrix operand and
3 MiB for a scalar. Both choices obey the session's CPU worker limit.
The pool cannot recycle a buffer while a matrix, a slot or a host view
still holds it. Most eligible outputs range from 512 KiB to 8 MiB.
Materialized transposes can also reuse buffers as small as 64 KiB.

### 3.7 Automatic GPU routing and host reads

#### Automatic discovery in a fresh session

The [discovery check](benchmarks/matrix-auto-devices-20261229.csv) starts
with strict double precision and the automatic policy. It sets
`precision = "fast"` only inside `with_amatrix()`. It leaves both probe
variables unset at startup and never calls `amatrix_use_gpu()`. With the
native Apple Silicon add-ons, the first two products on ordinary inputs
returned `dgeMatrix` objects. A 4096 × 4096 CSC matrix with one million
entries multiplied by 128 dense columns used Metal. A dense 1536 × 1536
product used MLX. Relative Frobenius errors were 2.83e-7 and 7.04e-7.

The first calls run without instrumentation. The check repeats the
operations on wrapped inputs and reads the device holding each result.
It then counts calls to the live drivers during the ordinary-class
products. It requires both drivers, compares all six results with Matrix,
checks for fallbacks and verifies restoration of the session settings.
Run from the source directory with both native add-ons available.

```sh
Rscript --vanilla -e 'source("tools/benchmark-matrix-routing.R")' --check-auto
```

#### Timings after enabling fast precision for the session

[Routing results](benchmarks/matrix-routing-20261229.csv) at `43bdfd0` use
`amatrix_use_gpu()` once, host inputs and ordinary product syntax.
The timer includes the final host read. A cold product releases its
inputs before each run. Reuse retains them, a chain computes two
products, and a Gram product computes `crossprod(x)`. Each result is
released after timing. The recorded device held the result. No
measured operation fell back. Maximum relative Frobenius error against
Matrix was 1.41e-6 or less across the two read modes.

| Output via `as.matrix()` on both sides | Cases faster | Median speedup | Individual wins |
|---|---:|---:|---:|
| CPU | 26/26 | 1.53× | 1,794/1,806 |
| MLX dense | 44/44 | 2.38× | 1,106/1,188 |
| Metal sparse by dense | 8/8 | 26.39× | 212/216 |

Across all 78 full matrix reads, the median paired speedup was 2.23×.
The slowest relative result was 1.06×. The separate slot-read test
won 71/78 cases. All 52 GPU cases won on this run. The seven CPU losses
were all four operations at size 32 and three cold products with
1536 or 2048 rows. The lowest ratio was 0.861×.

The slot test checks whether a wrapped result needs materialization and
forces any pending download. Matrix can leave one triangle of a
self-product implicit. Use the full `as.matrix()` comparison to measure
the cost of reading every entry of the result.

Repeat each group in three fresh processes. Set `AMATRIX_ROUTE_AS_MATRIX=1`
for full matrix output and unset it for slot reads. Each process uses
seed 42, 101 paired repetitions for size 32 and nine for larger inputs.
The CSV gives the median of the three within-process median ratios.

```sh
route() { Rscript --vanilla -e 'source("tools/benchmark-matrix-routing.R")'; }
export AMATRIX_ROUTE_AS_MATRIX=1
AMATRIX_ROUTE_SIZES=32,512,1024,1152,1280,1408 route
AMATRIX_ROUTE_SIZES=1536,2048,3072 AMATRIX_ROUTE_WIDTHS=1,8,64,192,256,320,384,448,512,1024 route
AMATRIX_ROUTE_SIZES=4096 AMATRIX_ROUTE_SPARSE_NNZ=1000000 AMATRIX_ROUTE_WIDTHS=1,16,64,128,256,512 route
```

#### Ordinary inputs, solves and follow-on operations

The [named input comparison](benchmarks/matrix-named-inputs-20261229.csv)
includes entering a fresh block and adopting the inputs on every call.
The [ordinary-class comparison](benchmarks/matrix-keep-20261229.csv)
defines the expression once in a block, then runs it on unwrapped inputs.
Both won 24/24 cases. Median speedups were 2.37× and 2.30×, respectively.
Each used the CPU in nine cases, MLX in eleven and
Metal in four. These checks include a full matrix read.

[Wrapped solves](benchmarks/matrix-solve-20261229.csv) won 48/48 cases
with a median speedup of 2.37×. [Ordinary-class solves](benchmarks/matrix-keep-solve-20261229.csv)
won 24/24 with a median of 2.16×. The general systems are well conditioned.
Matrix sizes range from 256 to 2048, with 1, 128, 4096 or 8192 columns
on the right. The wrapped grid includes both cold and repeated inputs.
MLX handled 18 wrapped and nine ordinary cases. The rest ran on CPU.

Use the same `route` function in a clean environment. Run each command
three times and use `tools/summarize-matrix-routing.R` with `named`,
`keep`, `solve` or `keep-solve` as the first argument and all CSV files
for that comparison as the remaining arguments.

```sh
for mode in NAMED KEEP_CLASSES; do
  ( export "AMATRIX_ROUTE_$mode=1"
    AMATRIX_ROUTE_SIZES=32,512,1024,1280,1536,2048 route
    AMATRIX_ROUTE_SIZES=4096 AMATRIX_ROUTE_SPARSE_NNZ=1000000 AMATRIX_ROUTE_WIDTHS=1,16,64,128,256,512 route
  )
done
AMATRIX_ROUTE_SOLVE=1 route
AMATRIX_ROUTE_SOLVE=1 AMATRIX_ROUTE_KEEP_CLASSES=1 route
```

The [follow-on test](benchmarks/matrix-continuations-20261229.csv) starts
each call with a cold product of two ordinary matrices and ends with a
host read. It covers scaling, addition, scalar-first division, adding a
new operand, chained arithmetic, row sums and column means. All 49 cases
won, with a median speedup of 1.90×. Independent execution traces showed
MLX in 28 cases and CPU in 21. The maximum relative error was 7.0e-7.
The [transpose test](benchmarks/matrix-transpose-20261229.csv) includes
reading the result as well as applying products and reductions directly
to a pending transpose. All 35 strict and 42 automatic cases won.
The median speedups were 2.61× and 2.41×, respectively.

```sh
export AMATRIX_BENCH_ROUNDS=15
AMATRIX_ROUTE_SIZES=32,512,896,1024,1280,1536,2048 Rscript --vanilla -e 'source("tools/benchmark-matrix-continuations.R")'
Rscript --vanilla tools/benchmark-matrix-transpose.R
Rscript --vanilla -e 'source("tools/benchmark-matrix-transpose.R")' --auto
```

#### Sparse and dense products with automatic routing

For [two wrapped operands](benchmarks/matrix-mixed-auto-20261229.csv)
and [one wrapped operand](benchmarks/matrix-plain-auto-20261229.csv),
the automatic path beat Matrix on all 48 and 36 cases, respectively,
both cold and on reuse. Median cold speedups were 10.30× and 6.51×.
All 42 cases assigned to Metal were also faster
than a forced amatrix CPU run with the same inputs, including transfers.
The median cold speedup over forced CPU was 1.78× for two wrappers and
2.24× for one. On the other 42 cases the planner selected the CPU. Its
median cold speedups over forced CPU were 0.99× and 0.97×, respectively.
The maximum relative error against Matrix was 3.27e-7.

```sh
export AMATRIX_BENCH_SEED=402719 AMATRIX_BENCH_ROUNDS=11
Rscript --vanilla -e 'source("tools/benchmark-matrix-mixed-auto.R")'
Rscript --vanilla -e 'source("tools/benchmark-matrix-mixed-auto.R")' --plain
```

#### Other kernels and package regressions

[Sinkhorn results](benchmarks/sinkhorn-20261228.csv) compare the previous
and revised amatrix kernels. Each input is a square matrix of exponentiated
standard normals, seed 9827 + n. Each call runs 25 iterations at zero
tolerance, returns diagnostics, reads the full host matrix and releases
the result. Medians include garbage collection. At size 2048 the CPU
time fell from 1,587 to 229 ms, MLX from 111 to 35 ms and OpenCL from
150 to 40 ms. The benchmark explicitly selected each backend. Automatic
routing was checked separately at sizes 128, 512 and 1024.

The [December 29 regression run](benchmarks/matrix-regression-full-20261229.csv)
tested the `43bdfd0` library on CPU, MLX and Metal with the native
probe checks in `tools/benchmark-regression.R` and `tools/benchmark-helpers.R`.
Of 432 combinations, 290 ran (144 CPU, 90 MLX and 56 Metal) and 142
were unsupported. For each completed case the harness reported the
requested backend and no fallback.
All 258 cases with an entry in `tools/baseline.csv` beat the recorded
time. The highest ratio was 0.9204. Another 32
completed cases had no baseline.

This test explicitly requests each backend. Only 27 of its 146 completed
GPU timings were faster than the corresponding amatrix CPU timing.
These include a different mix of workloads from the automatic comparison.
For example, this test requests a GPU for sparse products with eight
or 32 dense columns and solves with three right-hand sides. Transfer
costs can outweigh GPU computation for those shapes.

A [separate OpenCL run](benchmarks/matrix-regression-opencl-20261229.csv)
used the same installed library and the native CLBlast backend on the
M3 Max. It included its own 144 CPU timings. OpenCL completed 88 cases
and was unsupported for 56. No operation fell back. All 202 completed
cases with matching baselines beat those times. OpenCL was faster than
the corresponding amatrix CPU call in 12 of its 88 cases. The two
regression runs share the CPU grid, so the CPU counts overlap.

An earlier run at `dc4c70c` flagged eight cases over 1.20 times their
baseline. The [repeated measurements](benchmarks/matrix-regression-20261229.csv)
cover all sizes, densities and variants for the affected groups, CPU
SVD, MLX randomized SVD and MLX sparse by dense multiplication.
Four additional runs alternated builds in the order A B B A B A A B,
where A was `5ce06c6` and B was `dc4c70c`. All eight initial flags
occurred once in five runs of B. None of the 46 five-run medians crossed
the threshold. The largest ratio of the four-run medians B/A was 1.14.
This comparison measures changes in amatrix. The comparisons with Matrix
above count wins at a threshold of 1.0.

### 3.8 Compatibility checks

The [December 29 compatibility run](https://github.com/bbuchsbaum/amatrix/actions/runs/52484245924)
at `43bdfd0` passed 63 [version and platform combinations](benchmarks/matrix-hosted-20261229.csv). Each Matrix
version in the table ran on Ubuntu, macOS and Windows. The final column
identifies the Matrix version loaded from R's bundled library after
installing amatrix with the selected version.

| R | Selected Matrix | Workflows per attachment order | Matrix functions and classes | Bundled Matrix |
|---|---|---:|---:|---|
| 4.3.3 | 1.5-0, 1.5-1 | 84 | 256 | 1.6-5 |
| 4.3.3 | 1.5-3 | 87 | 260 | 1.6-5 |
| 4.3.3 | 1.5-4, 1.5-4.1 | 87 | 281 | 1.6-5 |
| 4.3.3 | 1.6-0 | 91 | 292 | 1.6-5 |
| 4.3.3 | 1.6-1 | 91 | 304 | 1.6-5 |
| 4.3.2 | 1.6-1.1 | 91 | 304 | 1.6-1.1 |
| 4.3.3 | 1.6-2 through 1.6-5 | 93 | 310 | 1.6-5 |
| 4.5.1 | 1.7-0 | 93 | 310 | 1.7-3 |
| 4.4.3 | 1.7-1, 1.7-2 | 93 | 310 | 1.7-2 |
| 4.5.1 | 1.7-3 through 1.7-7 | 93 | 310 | 1.7-3 |
| 4.6.2 | 1.7-8 | 93 | 310 | 1.7-6 |

The [workflow](../.github/workflows/matrix-compatibility.yaml) normally
checks ten releases on all three systems. Select `all_releases` for a
manual run, or include `[matrix-all]` in the head commit of a push that
changes one of the workflow's monitored paths. The `current` entry uses
the Matrix version available from CRAN at run time. The optional
`timings` input or `[matrix-bench]` push marker adds the strict S4 and
both scoped comparisons on release R, with 12 rounds per case. Each system
saves the raw paired measurements and summaries for 30 days. Incorrect
or incomplete measurements fail the check. Shared runner timings are
advisory. The additional timing jobs cover mixed sparse products, one
wrapped operand, arithmetic, QR and LU helpers, and transposes.

The [hosted core timings](benchmarks/matrix-hosted-timings-20261229.csv)
use strict double precision on R 4.6.2 with Matrix 1.7-8. Each entry
gives the number of cases faster than Matrix and the median speedup
over all 98 cases. Both kinds of block won every case. Direct S4 won
the original 28 on Ubuntu and Windows and 27 on macOS. The macOS
exception was 512 × 512 scaling at 0.825×, with six of twelve rounds
faster. The other 20 losses and three ties across the three runners
were tiny dense row sums or column means through direct S4 dispatch.
Ubuntu reported OpenBLAS and macOS reported R’s bundled BLAS. Windows
returned an empty library path.

| Runner | Ordinary classes in a block | Wrapped in a block | Direct S4 |
|---|---:|---:|---:|
| Ubuntu | 98/98, 3.04× | 98/98, 2.38× | 90/98, 1.51× |
| macOS | 98/98, 3.24× | 98/98, 2.58× | 90/98, 1.68× |
| Windows | 98/98, 3.37× | 98/98, 2.60× | 90/98, 1.52× |

The [additional operation timings](benchmarks/matrix-hosted-operations-20261229.csv)
cover 433 comparisons per system. Windows and macOS won all 433.
Ubuntu won 432. An ordinary 257 × 513 dense matrix times a wrapped
513 × 512 dense matrix ran at 0.993×, with four of twelve rounds faster.
The arithmetic rows compare a two-worker cap with Matrix and with
a one-worker cap. That script records median ratios only.

[Five hosted runs](benchmarks/matrix-hosted-history-20261229.csv) covered
the same 2,181 cases per revision. The [exceptions](benchmarks/matrix-hosted-exceptions-20261229.csv)
list every case that tied or lost at least once. For example, macOS
scaling at 512 × 512 won on the four previous revisions while the Ubuntu
product ranged from 0.993× to 1.016×. The Windows 512 × 511 transpose
improved from 0.52× to 7.70×. Shared runners vary in hardware and load.
These results alone cannot isolate the effects of a code change.

[Local macOS checks](benchmarks/matrix-compatibility-20261229.csv) tested
all 144 build/runtime pairs among the 12 releases from 1.5-0 through
1.6-5 with x86_64 R 4.3.2. The arm64 R 4.5.1 run checked all 100 pairs
among 1.6-5 and the nine 1.7 releases. These 22 installations covered
21 distinct releases and 42,240 wrapped vector products. The hosted
jobs exercise Matrix compatibility on CPU. The local x86_64 R ran
under Rosetta. GPU timings apply to the local Mac.

Run `Rscript --vanilla tools/check-matrix-compatibility.R` after installation.
It checks fresh sessions with each attachment order, exact classes for
ordinary results both inside and outside `with_amatrix(keep_classes = TRUE)`,
exported functions, S4 metadata, and a package that
imports classes, methods and helpers through amatrix. It also compares
1,920 wrapped products with named and unnamed vectors on either side.
Older releases can preserve names in sparse outer products and reject
`sparseResult` on dense summaries. The tests use each installed release
as the reference. For Matrix 1.5-4.1 and 1.6-1.1 the zero-row self-product
test uses base R as the numeric reference because the Matrix method
can call BLAS with an invalid leading dimension.

`Rscript --vanilla tools/check-matrix-runtime.R` tests the same installed
amatrix against R's bundled Matrix. To test a different combination, pass
two library directories, first the one containing amatrix and then the
one containing Matrix. The test compares each inherited method to the
active implementation, validates all four wrapped double and logical
classes against the live hierarchy, and runs Matrix operations before
loading amatrix, while it is loaded and after unloading. Scripts using explicit
`Matrix::` calls retain Matrix dispatch. A script that needs exact Matrix
classes can keep ordinary inputs throughout the calculation. For supported
dense solves this path keeps an LU factor privately, so an inspection of
`x@factors` can differ from Matrix.

Wrapped subclasses have different storage and result classes. For example,
a wrapped QR factor is an `amQR`. Its dense `$qr` component is the numeric
factor matrix. `amatrix_materialize_host()` converts the factor to a `qr` or
`sparseQR`. A wrapped sparse `qr.R()` forwards optional arguments to
the installed version. This includes `backPermute` where supported and
the installed method's argument error on older versions. Sparse rank follows the installed `Matrix::qr2rankMatrix()`
tolerance. A rank inferred by applying an SVD to R can differ for a nearly
singular matrix.

## 4. Coverage Matrix

Every exported *operation* (excluding management / introspection APIs listed
in §4.1) must appear in this matrix. For release, every row must have all four
test-type columns populated and a benchmark row. This matrix is the authoritative
schema; the PR-gate test `tests/testthat/test-coverage-table.R` reads `NAMESPACE`
and fails if an op is missing a row, and — when `AMATRIX_COVERAGE_STRICT=1` — if
any row has a gap.

**Legend:**

- `✓` present and verified
- `○` partial (present but not at full rigor — e.g. Oracle test exists but uses a non-canonical reference, or only a subset of the input space is covered)
- `—` gap: will be closed by Tracks 3 (tests) / 4 (benchmarks) / 5 (tiers)

**Status columns:**

| Column | Meaning |
|---|---|
| Oracle | Differential test against a named base-R / Matrix / reference function (§2.1) |
| Metamorphic | Algebraic-invariant / property test (`chol(A) %*% t(chol(A)) == A`, etc.). See Track 3 task 2. |
| Adversarial | Evil-input coverage: empty, 1×1, rank-deficient, `Inf`/`NaN`, extreme scale/conditioning. See Track 3 task 3. |
| Regression | Dedicated minimal repro for any bug ever filed against this op. See Track 6 task 1. |
| Benchmark | Row in `tools/benchmark-regression.R`. |
| Tiers | Per-backend status. Format: `C<status> M<status> A<status> O<status> X<status>` where C=CPU, M=MLX, A=ArrayFire, O=OpenCL, X=Metal. See §8 for tier definitions and current backend tier. |

> **Current honest state (2026-04-13):** Most ops have Oracle coverage via the
> cross-backend conformance harness and a benchmark row, but Metamorphic /
> Adversarial / Regression are almost entirely gaps — that is Track 3's mandate.
> Per-backend tier columns use `?` where the backend is registered but its tier
> under the op is not yet proven by the gate. See §8.

### 4.1 Excluded from coverage (management / introspection / constructors)

These exports are not linear-algebra operations. They are covered by dedicated
test files and are intentionally excluded from the coverage matrix. New exports
matching these patterns are exempt by the coverage-table test:

- `amatrix_*` — policy, calibration, residency, dispatch, memory, warmup, execution, explain, register, backend-query, cache (`test-backend-integration.R`, `test-residency-lifecycle.R`, `test-dispatch-*.R`)
- `with_amatrix` — scope helper
- `amatrix_trace` — dispatch diagnostics, covered by `test-gpu-policy-trace.R` and hardware regressions
- `adgeMatrix`, `adgCMatrix`, `as_adgeMatrix`, `as_adgCMatrix` — constructors / coercions (`test-constructors.R`)
- `resident_handle`, `as.matrix.resident_handle`, `ncol.resident_handle`, `nrow.resident_handle`, `rh_rowSums`, `rh_colSums` — resident-handle helpers (`test-bind-resident.R`, `test-residency-lifecycle.R`)
- `kron_matrix`, `as.matrix.KronMatrix` — KronMatrix wrappers (the op `kron` is covered below)

### 4.2 Operations matrix

#### Matrix re-exports

These bindings use Matrix's own implementations. The regression test in
`test-regression-matrix-core.R` verifies binding identity. Backend tiers
and kernel benchmarks do not apply to these exports.

| Export | Oracle | Metamorphic | Adversarial | Regression | Benchmark | Tiers |
|---|---|---|---|---|---|---|
| `Matrix`, `sparseMatrix`, `Diagonal`, `bdiag`, `rsparsematrix`, `sparseVector`, `bandSparse`, `sparse.model.matrix` | ○ | — | — | ✓ | n/a | Matrix |
| `band`, `isDiagonal`, `isTriangular`, `pack`, `unpack`, `symmpart`, `skewpart` | ○ | — | — | ○ | n/a | Matrix |
| `expand`, `expm`, `Schur`, `BunchKaufman`, `KhatriRao`, `fac2sparse`, `spMatrix` | ○ | — | — | ○ | n/a | Matrix |
| `condest`, `qrR`, `updown`, `readHB`, `dmperm`, `diagN2U`, `diagU2N`, `isLDL`, `onenormest`, `Hilbert` | ○ | — | — | ○ | n/a | Matrix |
| `rowScale`, `colScale`, `dimScale`, `fac2Sparse`, `facmul`, `mat2triplet`, `anyDuplicatedT` | ○ | — | — | ✓ | n/a | Matrix |
| `qr2rankMatrix`, `invPerm`, `MatrixClass`, `T2graph`, `graph2T` | ○ | — | — | ✓ | n/a | Matrix |
| `formatSparseM`, `formatSpMatrix`, `printSpMatrix`, `printSpMatrix2`, `abIseq`, `abIseq1`, `rep2abI` | ○ | — | — | ✓ | n/a | Matrix |
| `..2dge`, `.C2nC`, `.CR2RC`, `.CR2T`, `.M2diag`, `.M2sym`, `.M2tri`, `.SuiteSparse_version` | ○ | — | — | ✓ | n/a | Matrix |
| `.T2CR`, `.T2Cmat`, `.asmatrix`, `.bdiag`, `.dense2g`, `.dense2kind`, `.dense2m`, `.dense2sparse` | ○ | — | — | ✓ | n/a | Matrix |
| `.dense2sy`, `.dense2v`, `.diag.dsC`, `.diag2dense`, `.diag2mat`, `.diag2sT`, `.diag2sparse`, `.diag2tT` | ○ | — | — | ✓ | n/a | Matrix |
| `.diagN2U`, `.diagU2N`, `.dsy2dsp`, `.dsy2mat`, `.dxC2mat`, `.formatSparseSimple`, `.m2dense`, `.m2dgC` | ○ | — | — | ✓ | n/a | Matrix |
| `.m2lgC`, `.m2ngC`, `.m2ngCn`, `.m2ngTn`, `.m2sparse`, `.n2dgT`, `.nC2d`, `.nC2l` | ○ | — | — | ✓ | n/a | Matrix |
| `.solve.dgC.chol`, `.solve.dgC.lu`, `.solve.dgC.qr`, `.sparse2dense`, `.sparse2g`, `.sparse2kind`, `.sparse2m`, `.sparse2v` | ○ | — | — | ✓ | n/a | Matrix |
| `.sparseDiagonal`, `.symDiagonal`, `.tCR2RC`, `.trDiagonal`, `.updateCHMfactor`, `.validateCsparse` | ○ | — | — | ✓ | n/a | Matrix |
| `.M2C`, `.M2R`, `.M2T`, `.M2gen`, `.M2kind`, `.M2m`, `.M2packed`, `.M2unpacked` | ○ | — | — | ✓ | n/a | Matrix |
| `.M2v`, `.ind2dense`, `.ind2sparse`, `.tCRT` | ○ | — | — | ✓ | n/a | Matrix |
| `.M2V`, `.m2V` | ○ | — | — | ✓ | n/a | Matrix |
| `Matrix.Version` | ○ | — | — | ✓ | n/a | Matrix |
| `aggregateT`, `asUniqueT`, `isUniqueT` | ○ | — | — | ✓ | n/a | Matrix |
| `expand1`, `expand2` | ○ | — | — | ✓ | n/a | Matrix |
| `asPerm`, `invertPerm`, `isPerm`, `signPerm` | ○ | — | — | ✓ | n/a | Matrix |
| `drop`, `"%&%"` | ○ | — | — | ○ | n/a | Matrix |
| `summary`, `diff`, `rcond`, `chol2inv`, `det`, `determinant` | ○ | — | — | ✓ | n/a | Matrix |
| `all.equal`, `format`, `head`, `tail`, `image`, `print`, `unname`, `zapsmall` | ○ | — | — | ✓ | n/a | Matrix |
| `qr.X`, `toeplitz`, `update`, `diag<-`, `c.sparseVector`, `is.null.DN`, `uniqTsparse` | ○ | — | — | ✓ | n/a | Matrix |
| `cBind`, `rBind` (defunct bindings) | ✓ | n/a | n/a | ✓ | n/a | Matrix |
| `Arith`, `Compare`, `Logic`, `Math`, `Math2`, `Ops`, `Summary`, `cbind2`, `rbind2`, `coerce`, `show` | ○ | — | — | ✓ | n/a | Matrix |
| `drop0`, `nnzero`, `forceSymmetric`, `tril`, `triu`, `rankMatrix`, `Cholesky`, `lu`, `nearPD`, `readMM`, `writeMM` | ○ | — | — | ✓ | n/a | Matrix |

#### 4.2.1 Dense products and GEMM family

| Export | Oracle | Metamorphic | Adversarial | Regression | Benchmark | Tiers |
|---|---|---|---|---|---|---|
| `am_matmul` / `%*%` method | ✓ | ✓ | ✓ | — | ✓ | C✓ M? A? O? X— |
| `am_gemm` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_addmm` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_dot` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `crossprod` method | ✓ | ✓ | ✓ | — | ✓ | C✓ M? A? O? X— |
| `tcrossprod` method | ✓ | ✓ | ✓ | — | ✓ | C✓ M? A? O? X— |
| `am_crossprod_add_diag` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_crossprod_weighted` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_tcrossprod_weighted` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_xty_weighted` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_quad_form` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_kron` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `sparse %*%` (adgCMatrix method) | ✓ | — | — | — | ✓ | C✓ M? A? O? X— |

#### 4.2.2 Reductions, scaling, element-wise

| Export | Oracle | Metamorphic | Adversarial | Regression | Benchmark | Tiers |
|---|---|---|---|---|---|---|
| `am_rowsums` / `rowSums` method | ✓ | ✓ | ✓ | — | ✓ | C✓ M? A? O? X— |
| `am_colsums` / `colSums` method | ✓ | ✓ | ✓ | — | ✓ | C✓ M? A? O? X— |
| `am_rowmeans` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_colmeans` | ○ | — | — | — | — | C✓ M? A? O? X— |
| Dense `sum`, `prod`, `min`, `max`, `range`, `mean` methods | ✓ | — | ✓ | ✓ | ✓ | C✓ M? A? O? X— |
| Dense `anyNA`, `nnzero`, `is.na`, `is.nan`, `is.finite`, `is.infinite` methods | ✓ | — | ✓ | ✓ | ✓ | C✓ M? A? O? X— |
| Dense `as.integer`, `as.logical`, `rep` methods | ✓ | — | ✓ | ✓ | ✓ | C✓ M? A? O? X— |
| `am_rowscale` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_colscale` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_sym` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_trace` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_trace_estim` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_ewise` | ✓ | ✓ | — | — | ✓ | C✓ M? A? O? X— |
| `am_ewise_inplace` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_sweep` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_sweep_inplace` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_segment_sum` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_segment_mean` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_scatter_mean` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_rowargmax` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_rowargmin` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_colargmax` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_colargmin` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `t()` method | ○ | ✓ | — | — | — | C✓ M? A? O? X— |

#### 4.2.3 Solvers and factorizations

| Export | Oracle | Metamorphic | Adversarial | Regression | Benchmark | Tiers |
|---|---|---|---|---|---|---|
| `solve` method | ✓ | ○ | ○ | — | ✓ | C✓ M? A? O? X— |
| `am_solve_triangular` | ○ | ✓ | — | — | — | C✓ M? A? O? X— |
| `chol` method | ✓ | — | — | — | ✓ | C✓ M? A? O? X— |
| `am_chol_factor` | ✓ | ✓ | ✓ | ✓ | — | C✓ M? A? O? X— |
| `am_chol_solve` | ✓ | — | — | — | — | C✓ M? A? O? X— |
| `am_chol_solve_batches` | ✓ | — | — | — | — | C✓ M? A? O? X— |
| `am_chol_diag` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_chol_logdet` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_batch_chol` | ○ | ✓ | — | — | — | C✓ M? A? O? X— |
| `am_batch_solve` | ○ | ✓ | — | — | — | C✓ M? A? O? X— |
| `am_batch_crossprod` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_lu_factor` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_lu_solve` | ○ | ✓ | — | — | — | C✓ M? A? O? X— |
| `am_qr` | ✓ | ✓ | — | ✓ | ✓ | C✓ M? A? O? X— |
| `am_qr_info` | ○ | ✓ | — | — | — | C✓ M? A? O? X— |
| `am_qr_downdate` | ✓ | — | ✓ | — | — | C✓ M? A? O? X— |

#### 4.2.4 Spectral and iterative

| Export | Oracle | Metamorphic | Adversarial | Regression | Benchmark | Tiers |
|---|---|---|---|---|---|---|
| `svd` method | ✓ | — | — | — | ✓ | C✓ M? A? O? X— |
| `am_svd_factor` | ✓ | — | — | — | ○ | C✓ M? A? O? X— |
| `am_svd_project` | ✓ | — | — | — | — | C✓ M? A? O? X— |
| `am_svd_reconstruct` | ✓ | — | — | — | — | C✓ M? A? O? X— |
| `am_eigh` | ✓ | — | — | — | ✓ | C✓ M? A? O? X— |
| `am_rsvd` | ✓ | — | — | — | ✓ | C✓ M? A? O? X— |
| `am_irlba` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_irlba_native` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_block_lanczos` | ✓ | ✓ | ✓ | — | ✓ | C✓ M? A? O? X— |
| `am_block_svd` | ✓ | — | — | — | ✓ | C✓ M? A? O? X— |
| `am_sqrtm` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_powm` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_logm` | ○ | — | — | — | — | C✓ M? A? O? X— |

#### 4.2.5 Statistical models

| Export | Oracle | Metamorphic | Adversarial | Regression | Benchmark | Tiers |
|---|---|---|---|---|---|---|
| `am_lm_fit` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_many_lm` | ✓ | ✓ | — | — | ✓ | C✓ M? A? O? X— |
| `am_array_lm` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_lm_loo_cv` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_wls_fit` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_ridge_fit` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_ridge_path` | ○ | ✓ | ✓ | — | — | C✓ M? A? O? X— |
| `am_pca_coef` | ○ | — | — | — | — | C✓ M? A? O? X— |

### 4.2.7 Composed workflow tests

Workflow tests chain multiple exported ops in a user-facing pattern that
matches the "plain R" idiom. They are the highest-value cross-backend
conformance tests because they verify that a shared factor or resident
tensor survives intact across multiple consumer ops. The ops are already
covered individually in §4.2.x; these rows document the end-to-end
chain test.

| Workflow | Ops chained | Test location | Backends covered |
|---|---|---|---|
| Gaussian Process regression (fit + predict + log marginal likelihood) | `kernel_matrix` → `chol_factor` → `chol_solve` (reused) → `matmul` → `chol_logdet` + `quad_form` | `tests/testthat/test-cross-backend-conformance.R::.run_gp_conformance` (and per-backend `test_that` blocks) | cpu (1e-10), mlx (1e-4), arrayfire (1e-4), opencl (1e-4 when installed) |

The GP conformance runner asserts: posterior mean vs base-R reference,
posterior variance vs base-R reference, log marginal likelihood vs
reference, `K α = y` metamorphic invariant, and non-negative predictive
variance. The reference is a 15-line plain-R GP via
`chol` / `backsolve` / `forwardsolve`.

#### 4.2.6 Distances, kernels, covariance, sinkhorn, Woodbury

| Export | Oracle | Metamorphic | Adversarial | Regression | Benchmark | Tiers |
|---|---|---|---|---|---|---|
| `am_dist_matrix` | ✓ | ✓ | — | — | ✓ | C✓ M? A? O? X— |
| `am_pairwise_sqdist_argmin` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_kernel_matrix` | ✓ | ✓ | ✓ | — | — | C✓ M? A? O? X— |
| `am_covariance` | ✓ | ✓ | — | — | ✓ | C✓ M? A? O? X— |
| `am_correlation` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_sinkhorn` | ✓ | ✓ | ✓ | ✓ | ✓ | C✓ M✓ A? O✓ X— |
| `am_woodbury_solve` | ○ | — | — | — | — | C✓ M? A? O? X— |
| `am_woodbury_logdet` | ○ | — | — | — | — | C✓ M? A? O? X— |

---

## 5. How to Run

### Run full accuracy suite
```r
devtools::test()
# or just the cross-backend harness:
devtools::test(filter = "cross-backend-conformance")
```

### Capture a fresh performance baseline
```bash
Rscript tools/benchmark-regression.R --update
```

### Check for performance regressions
```bash
Rscript tools/benchmark-regression.R
```

### Run the install/load smoke gate
Use this after touching `NAMESPACE`, exports, S3/S4 registrations, or package
startup/registration code.
```bash
Rscript tools/smoke-install-load.R
```

### Run a specific subsystem benchmark (deep-dive)
```bash
Rscript tools/benchmark-dense-products.R
Rscript tools/benchmark-opencl-qr.R
Rscript tools/benchmark-sinkhorn.R
Rscript tools/benchmark-flagship-many-y.R
# ... see tools/ for the full list
```

---

## 6. Keeping This Document Current

- When a new op is added to NAMESPACE: add a row to §4 with gaps marked `—`.
  The PR-gate test `tests/testthat/test-coverage-table.R` will fail until the
  row exists.
- When a test is added: update the relevant cell in §4 from `—` / `○` to `✓`.
- When a benchmark is added: update §4 Benchmark column.
- When a backend earns or loses a tier for an op: update the Tiers column for
  that op. Tier labels in §8 are also updated.
- When tolerances change: update §2.2 and add a one-line rationale.

The doc is prose, not code — it does not auto-update. Treat a stale coverage
table as a test failure.

---

## 7. Stop-Ship Rules

A release of the core package needs one green nightly on the commit being
released. Seven consecutive green nightlies are required only to call a GPU
backend "supported" (§8), because the core ships with none of them.

The release gate (Track 2) blocks shipping if any of the following are true.
These are hard rules, not guidelines. Overriding requires a written, signed-off
justification recorded in `cran-comments.md`.

1. **CPU correctness failure.** Any test in the cross-backend conformance suite
   that fails on the `cpu` backend. CPU is the authoritative reference (§8);
   a CPU failure is always a genuine numerical defect.
2. **Supported-tier backend crash.** Any backend listed as `supported` in §8
   segfaults, aborts, or produces a non-finite result on any op at any of the
   three size classes (small / main / xlarge). Experimental-tier backends are
   exempt from this rule but still must not leak state into later tests.
3. **Unexplained performance regression.** Any op × backend × size row in
   `tools/benchmark-regression.R` whose `median_ms` is > 20% slower than
   `tools/baseline.csv` on release hardware **without** a written explanation
   landed in the same commit as a baseline update. Baseline updates that silently
   absorb a regression are a stop-ship rule violation.
4. **Missing coverage row.** Any entry in `NAMESPACE` that qualifies as an
   operation (per §4.1 exclusions) and is absent from the §4 matrix. This is
   mechanically enforced by `test-coverage-table.R` on every PR.
5. **Orphan repro outside the active suite.** Any file under
   `tests/testthat/_problems/` at release time. Every known failing case must
   either be fixed and promoted into the active suite (as `test-regression-*.R`)
   or explicitly deleted with a commit message explaining the decision.
6. **Residency tripwire trip.** Any host-copy of a GPU-resident tensor during a
   conformance run with `options(amatrix.residency.tripwire = TRUE)`. A trip
   means S4 dispatch fell through to a base-R generic and silently copied the
   tensor home — which is a correctness-visible performance bug.
7. **Non-empty fallback log after a clean conformance run.** `amatrix_fallback_log()`
   must be empty after `devtools::test()` completes. A non-empty log means a
   backend claimed to support an op it cannot actually execute.
8. **Backend tier label drift.** The tier labels in §8 and `README.md` must be
   generated from gate evidence (Track 5 task 6), not hand-edited. A PR that
   hand-edits the tier section without corresponding gate evidence is rejected.

---

## 8. Backend Tiers (Honest Assessment)

The release makes explicit support claims per backend. A backend only claims
a tier it has earned, and the label is generated from gate evidence (7 green
nightlies + benchmark net-benefit on its intended workloads), not from
aspiration.

### 8.1 Tier definitions

| Tier | User-visible claim | Gate requirement |
|---|---|---|
| **Authoritative** | Reference of record for correctness. Always available. | Passes Correctness Contract (§2) at the tightest tolerance (`1e-10`) for every op. CPU is the only authoritative backend and is the numerical oracle for all others. |
| **Supported** | First-class: listed in README as fast path. Conformance-clean, crash-free, benchmarked as net-beneficial. | Green on every Correctness cell for the op × size classes it claims, zero crashes across 7 consecutive nightly runs, benchmark evidence that the backend is ≥ 0.9× CPU (§3.4 floor) on its intended workloads, auto-fallback (Track 5 task 4) empty after a clean conformance run. |
| **Experimental** | Available, opt-in, warns on first use. Not polished, not blocked. | Registered and loadable. README explicitly labels as experimental. Health probe (Track 5 task 1) may mark it unhealthy; in that case the dispatcher routes away silently. |

### 8.2 Current tier (2026-04-13, pre-release)

These tiers are **honest provisional assessments**, not final release claims.
The release gate (Track 2) will re-evaluate against real nightly evidence and
the README tier matrix will be regenerated from that evidence (Track 5 task 6).
The current backend-specific evidence ledger lives in
`planning_docs/backend-certification.md`.

| Backend | Tier | Basis |
|---|---|---|
| `cpu` | **Authoritative** | Base R / Matrix BLAS. Pure float64. CPU failures are genuine defects. Reference for all Oracle tests. |
| `mlx` | **Provisional Supported** | Primary fast path on Apple Silicon. Conformance-green on macOS. **Caveat:** multi-worker isolation is unstable (see `planning_docs/mlx-spectral-benchmark-instability.md`); default `amatrix.mlx.workers = 1`. Benchmark fast-path status needs re-measurement under Track 4 gates before the tier is confirmed. |
| `arrayfire` | **Provisional Supported** | Portable GPU option. Has known backend-specific gotchas (non-resident `tcrossprod` requires `nrow(X) == nrow(Y)`; see `feedback_af_tcrossprod` memory). Needs crash-free 7-nightly run before the tier is confirmed. |
| `opencl` | **Experimental** | Registered via `amatrix.opencl`. Limited op coverage, limited hardware coverage in CI. Opt-in via `getOption("amatrix.optional_backends", TRUE)`. |
| `metal` | **Experimental** | Sparse-product-only path via `amatrix.metal`. Limited scope; not a general fast path. |

> **Aspiration vs enforcement.** The aspiration is that all five backends
> reach Supported by release. The enforcement is that a backend ships in the
> tier the evidence proves at gate time. Anything labelled Provisional above
> will either be promoted to Supported or demoted to Experimental by the
> release gate — without apology.

### 8.3 What the tier buys you

- **Authoritative backend**: never skipped, always run, always the oracle.
- **Supported backend**: tested at every gate (PR + nightly), documented in
  README, appears in the fast-path routing table, subject to the speed floor
  (§3.4 and Track 4 task 2). A regression here is stop-ship (§7).
- **Experimental backend**: exists, may work, may not. Health probe gates
  routing. README explicitly says so. Not subject to §7 crash rule. Users who
  care about it opt in explicitly.

---

## 9. Machinery

The following artifacts enforce the contracts in this document:

- `tests/testthat/test-coverage-table.R` — reads `NAMESPACE` and §4, enforces
  row existence. With `AMATRIX_COVERAGE_STRICT=1`, also enforces no gaps.
- `tools/audit-dispatch.R` (Track 3 task 7) — enforces dispatch hermeticity.
- `tools/benchmark-regression.R` — the performance harness; the §3.4 threshold
  and §3 baseline discipline are the teeth.
- `amatrix_backend_status()`, `amatrix_fallback_log()` (Track 5) — runtime
  telemetry that the conformance suite asserts on.
- `.github/workflows/R-CMD-check.yaml` (PR gate), `nightly-stress.yaml` (nightly
  gate), `release-gate.yaml` (release gate) — the CI lanes (Track 2).
