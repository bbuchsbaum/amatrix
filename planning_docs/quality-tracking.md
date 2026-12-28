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
| Reps | 10 timed iterations (bench::mark default warmup) |
| Metric | `median_ms` (median wall time in milliseconds) |
| Comparison | `speedup_vs_cpu = cpu_ms / backend_ms` |
| Tool | `bench::mark(iterations=10, check=FALSE, memory=FALSE)` |

**Standard suites:**

- `dense`: `matmul`, `crossprod`, `covariance`, `dist`, `chol`, `solve_rhs`,
  `eigen_sym`, `many_lm`, `rsvd`, `sinkhorn`
- `sparse`: `spmv`, `spmm`, `block_lanczos`, `svd_factor_subspace`

Backends are probed systematically from the checkout:
- `cpu`
- `opencl`
- `metal` for sparse products only
- `arrayfire` only when explicitly enabled for benchmark runs and not hard-gated by platform safety policy

On Apple Silicon, `mlx` workers are enabled by default. Set
`AMATRIX_BENCHMARK_MLX_WORKERS=0` to disable them. For a specific installed
build, set `AMATRIX_BENCHMARK_LIBRARY` to its library directory. The worker
checks that the loaded package matches that path. The default uses the
source checkout.

Each backend/op family runs in its own `Rscript` worker. That isolates hard
backend failures: a segfault or native abort is recorded as a `crash` incident
in the output instead of taking down the entire benchmark session.

For MLX spectral benchmarks, prefer fresh one-shot `Rscript -e` cells per
operation rather than combined file-entry workers. See
`planning_docs/mlx-spectral-benchmark-instability.md`.

**Standard sizes:**

| Label | n | p | Notes |
|-------|---|---|-------|
| small | 256 | 32 | Cold-start / threshold regime |
| medium | 1024 | 128 | Main workload |
| large | 4096 | 128 | Memory-pressure regime |

Op-specific caps:
- `am_dist` input is capped at 512 rows to prevent OOM even at `large` size.
- `am_sinkhorn` uses square positive inputs at `128x128`, `512x512`, and
  `1024x1024` with a fixed 25-iteration loop so the resident iterative path is
  represented without dominating total runtime.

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

Cold-path numbers include wrap/materialization cost by constructing fresh
`adgeMatrix`/`adgCMatrix` inputs inside the timed closure. Warm dense rows reuse
resident dense inputs; warm sparse product rows use the resident sparse product
path and are recorded as `resident` variants. Sparse iterative rows
(`block_lanczos`, `svd_factor_subspace`) use `warm` to mean the sparse lhs is
pre-bound before the timed loop so the compiled product-plan path can reuse the
resident operand across repeated products inside the algorithm.

### 3.5 Interpreting Speedup

`speedup_vs_cpu` is the ratio of CPU median time to this backend's median time.
Values < 1.0 mean the backend is *slower* than CPU (common at small sizes due to
PCIe/Metal overhead). This is expected and not a bug — the routing thresholds in
`planning_docs/backend-benchmarks.md` exist precisely to avoid GPU dispatch below
the crossover point.

---

### 3.6 CPU comparison with Matrix

The comparison uses preconstructed operands. Plain `Matrix()` and
`sparseMatrix()` re-exports still run Matrix's own code. The amatrix
measurements use general double objects that have already been wrapped.
The separate setup benchmark below includes construction.

On an Apple M3 Max with R 4.5.1, Matrix 1.7-3 and Apple Accelerate, the
ordinary wrapped S4 methods had lower median times in all 28 original
cases (14 operations at 32 × 32 and 512 × 512). Extending the comparison
to sizes 1, 2, 4, 8 and 16 exposed a small fixed cost for dense row sums
and column means. A single `with_amatrix(wrap = TRUE)` block around the
calculation avoids repeated S4 lookup in those operations.

| Paired comparison | Cases faster than Matrix | Median speedup | Smallest speedup | Rounds faster |
|---|---:|---:|---:|---:|
| S4, strict, original sizes | 28/28 | 1.59× | 1.042× | 1,566/1,680 |
| S4, strict, all sizes | 89/98 | 1.41× | 0.946× | 5,259/5,880 |
| Scoped, strict, all sizes | 98/98 | 2.38× | 1.037× | 5,819/5,880 |
| Scoped, automatic, all sizes | 98/98 | 2.03× | 1.008× | 5,786/5,880 |

Dense S4 row sums and column means at sizes 1 through 8 took an extra
0.04–0.08 µs per call on the separate time medians. Column means at
size 16 tied on the paired ratio. At sizes 1 through 16 the scoped
methods won 4,200/4,200 strict rounds and 4,197/4,200 automatic rounds.
The 512 × 512 dense product was close in all modes. It won 34, 35 and
31 of 60 rounds for S4, scoped strict and scoped automatic respectively.
These results can change with system load. Automatic mode permits
float32, with MLX available on this machine. The planner can leave work
on the CPU. The separate routing measurements below check which devices ran.

[Paired results](benchmarks/matrix-core-20261228.csv) combine six fresh
processes per mode at `68e54de`. Each ran
ten rounds per case, alternating call order. Each round used the median
of 500 iterations for sizes through 32 or 40 iterations at size 512.
The first dispatch and correctness check are outside the timer. Inputs
use seed 42, general dense storage even at size 1, and compressed sparse
storage at 1% density for the original sizes or 1/n for the added sizes.
The script compares values and attributes after conversion to ordinary
matrices with tolerances of 1e-10 in strict mode and 1e-4 in automatic mode.
Case speedup is the median of paired Matrix/amatrix time ratios. Reported
times and R allocation counts are separate medians. Device allocations
are outside R's allocation counter.

Install the package and `bench`, set `R_LIBS` to the library under test,
and run each command in a fresh process. On Apple Silicon use a top-level
`Rscript -e` entry for MLX workers.

```sh
export AMATRIX_BENCH_ROUNDS=10
Rscript --vanilla tools/benchmark-matrix-core.R --paired --tiny
Rscript --vanilla tools/benchmark-matrix-core.R --paired --tiny --scoped
Rscript --vanilla -e 'source("tools/benchmark-matrix-core.R")' --paired --tiny --scoped --auto
Rscript --vanilla tools/benchmark-matrix-setup.R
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

The [original, unpaired comparison](benchmarks/matrix-legacy-20261228.csv)
used `Rscript tools/benchmark-matrix-core.R` without flags, three fresh
processes per revision and 250 or 40 iterations per size. At `e1acc16`
the median across cases was 7.66× faster than amatrix at `eb6c612` and
1.71× faster than Matrix. Compare revisions on the same machine since
BLAS and memory bandwidth affect the largest products.

| 512 × 512 operation | amatrix eb6c612 (µs) | amatrix e1acc16 (µs) | Matrix (µs) |
|---|---:|---:|---:|
| Dense product | 670 | 615 | 658 |
| Dense crossprod | 652 | 474 | 626 |
| Dense by sparse | 1,501 | 438 | 1,581 |
| Sparse by dense | 655 | 445 | 656 |
| Sparse product | 145 | 46 | 116 |
| Sparse crossprod | 244 | 57 | 163 |
| Sparse scaling | 42 | 3.9 | 16 |

The setup test includes entering and leaving the scope. Across seven
rounds of 700 iterations, an empty wrapped block fell from 38.6 µs to
5.9 µs after the scope changes. A complete block that builds a 4 × 4
matrix and calls `colMeans()` went from 84.8 µs to 52.0 µs. Matrix took
77.6 µs in the latter run. Keep loops inside one block to share that cost.

### 3.7 Automatic GPU routing and host reads

[Routing results](benchmarks/matrix-routing-20261228.csv) use
`amatrix_use_gpu()` once, host inputs and ordinary product syntax.
The timer includes the final host read. A cold product releases its
inputs before each run. Reuse retains them, a chain computes two
products, and a Gram product computes `crossprod(x)`. Each result is
released after timing. The recorded device is the one holding the result.
No measured operation fell back. Maximum relative Frobenius error against
Matrix was 1.41e-6 or less across the two read modes.

| Output via `as.matrix()` on both sides | Cases faster | Median speedup | Individual wins |
|---|---:|---:|---:|
| CPU | 33/33 | 1.18× | 1,906/1,995 |
| MLX dense | 37/37 | 1.98× | 956/999 |
| Metal sparse by dense | 8/8 | 9.77× | 213/216 |
| All devices | 78/78 | 1.66× | 3,075/3,210 |

With raw numeric slots, amatrix won 66/78 cases, including all 45 GPU
cases. This path checks for deferred data and forces a download when
needed. The 12 slower cases used CPU products, including three at size
32 and several narrow products. The smallest speedup was 0.871×.
Matrix can leave one triangle of a self-product implicit. Prefer
`as.matrix()` when the caller needs all entries of a result.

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

[Sinkhorn results](benchmarks/sinkhorn-20261228.csv) compare the previous
and revised amatrix kernels. Each input is a square matrix of exponentiated
standard normals, seed 9827 + n. Each call runs 25 iterations at zero
tolerance, returns diagnostics, reads the full host matrix and releases
the result. Medians include garbage collection. At size 2048 the CPU
time fell from 1,587 to 229 ms, MLX from 111 to 35 ms and OpenCL from
150 to 40 ms. The benchmark explicitly selected each backend. Automatic
routing was checked separately at sizes 128, 512 and 1024.

The separate `tools/benchmark-regression.R` run on December 28 selected
CPU, MLX and Metal. Of 432 backend and workload combinations, 288 ran
successfully (144 CPU, 88 MLX, 56 Metal) and 144 were unsupported.
There were no CPU fallbacks. Of the completed cases, 258 matched a row
in the local `tools/baseline.csv`. The largest time ratio was 1.067,
below the 1.20 regression threshold. The other 30 had no baseline.
That threshold measures changes in amatrix over time. The comparisons
with Matrix above use a speedup threshold of 1.0.

### 3.8 Compatibility checks

The [December 28 compatibility run](https://github.com/bbuchsbaum/amatrix/actions/runs/52391693536)
at `5ce06c6` passed 63 [version and platform combinations](benchmarks/matrix-hosted-20261228.csv). Each Matrix
version in the table ran on Ubuntu, macOS and Windows. The final column
identifies the Matrix version loaded from R's bundled library after
installing amatrix with the selected version.

| R | Selected Matrix | Workflows per attachment order | Matrix functions and classes | Bundled Matrix |
|---|---|---:|---:|---|
| 4.3.3 | 1.5-0, 1.5-1 | 58 | 256 | 1.6-5 |
| 4.3.3 | 1.5-3 | 61 | 260 | 1.6-5 |
| 4.3.3 | 1.5-4, 1.5-4.1 | 61 | 281 | 1.6-5 |
| 4.3.3 | 1.6-0 | 64 | 292 | 1.6-5 |
| 4.3.3 | 1.6-1 | 64 | 304 | 1.6-5 |
| 4.3.2 | 1.6-1.1 | 64 | 304 | 1.6-1.1 |
| 4.3.3 | 1.6-2 through 1.6-5 | 66 | 310 | 1.6-5 |
| 4.5.1 | 1.7-0 | 66 | 310 | 1.7-3 |
| 4.4.3 | 1.7-1, 1.7-2 | 66 | 310 | 1.7-2 |
| 4.5.1 | 1.7-3 through 1.7-7 | 66 | 310 | 1.7-3 |
| 4.6.2 | 1.7-8 | 66 | 310 | 1.7-6 |

The [workflow](../.github/workflows/matrix-compatibility.yaml) normally
checks ten releases on all three systems. Select `all_releases` for a
manual run, or include `[matrix-all]` in the head commit of a push that
changes one of the workflow's monitored paths. The `current` entry uses
the Matrix version available from CRAN at run time. The optional
`timings` input or `[matrix-bench]` push marker adds the strict S4 and
scoped comparisons on release R, with six rounds per case. Each system
saves the raw paired measurements and summaries for 30 days. Incorrect
or incomplete measurements fail the check. Shared runner timings are
advisory.

[Local macOS checks](benchmarks/matrix-compatibility-20261228.csv) tested
all 144 build/runtime pairs among the 12 releases from 1.5-0 through
1.6-5 with x86_64 R 4.3.2. The arm64 R 4.5.1 run checked all 100 pairs
among 1.6-5 and the nine 1.7 releases. These 22 installations covered
21 distinct releases and 42,240 wrapped vector products. The hosted
jobs exercise Matrix compatibility on CPU. GPU timings apply to the
local Mac.

Run `Rscript --vanilla tools/check-matrix-compatibility.R` after installation.
It checks fresh sessions with each attachment order, exact classes for
unwrapped results, exported functions, S4 metadata, and a package that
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
`Matrix::` calls retain Matrix dispatch. Wrapped subclasses can have
different exact classes and storage from structured Matrix results.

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
