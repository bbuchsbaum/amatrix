# Changelog

## amatrix (development version)

- On a Mac whose R uses its default reference BLAS, large dense products
  now call Apple’s Accelerate. They were about 10 times slower than in
  CRAN’s Matrix 1.7-8 for R 4.5, which calls Accelerate itself. The GPU
  planner takes the faster CPU into account. Calibrations saved earlier
  on these Macs are ignored. `options(amatrix.host_blas = "reference")`
  turns this off.
- The articles were checked against the code and corrected. The GPU
  article now compares the three ways to send work to a GPU: a
  [`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md)
  block, a matrix wrapped with `mode = "fast"`, and the session default.
  The performance article has current timings.
- [`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md)
  is faster with MLX. On an M3 Max, 10 singular vectors of an 8192 by
  4096 matrix took about a third of the CPU’s time. Another call with
  the same wrapped matrix is faster still, because the matrix stays on
  the GPU. Small problems now stay on the CPU. The option
  `amatrix.mlx.rsvd_min_work` sets the limit. The option
  `amatrix.mlx.rsvd.engine` is gone. Its `"native"` setting returned
  inaccurate vectors.
- [`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md)
  and
  [`am_svd_factor()`](https://bbuchsbaum.github.io/amatrix/reference/am_svd_factor.md)
  now run on the CPU in a strict block and for a matrix with
  `policy = "cpu"`. They could run on the GPU in single precision, and a
  strict block could return a factor saved by an earlier GPU call.
  [`amatrix_trace()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md)
  now records randomized SVDs.
- [`am_block_lanczos()`](https://bbuchsbaum.github.io/amatrix/reference/am_block_lanczos.md),
  [`am_block_svd()`](https://bbuchsbaum.github.io/amatrix/reference/am_block_lanczos.md),
  [`am_irlba()`](https://bbuchsbaum.github.io/amatrix/reference/am_irlba.md),
  [`am_irlba_native()`](https://bbuchsbaum.github.io/amatrix/reference/am_irlba_native.md)
  and
  [`am_sinkhorn()`](https://bbuchsbaum.github.io/amatrix/reference/am_sinkhorn.md)
  no longer use single precision unless it is allowed. Their `mode`
  argument used to be `"fast"`, so a plain matrix could run on a GPU
  even in a strict block. The new default, `NULL`, follows the block or
  the session. Set `mode = "fast"` to get the earlier speed. Strict
  blocks and matrices with `policy = "cpu"` now always keep these
  functions on the CPU.
- [`amatrix_calibrate()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_calibrate.md)
  no longer turns the GPU off for products that it speeds up. It timed
  an older, slower GPU path and stopped at small sizes. It now times the
  operators that you call, tests products up to 4096 by 2048, and skips
  calls that fail. The built-in size rules still apply to anything it
  didn’t measure. Calibrations saved earlier are ignored.
- [`amatrix_explain()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_explain.md)
  no longer suggests calibrating, and says which rule kept an operation
  on the CPU.
- [`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md)
  with `k = 1` always returns `u` and `v` as matrices, and it checks
  `n_oversamples` and `n_iter`.

## amatrix 0.2.0

- New article,
  [`vignette("matrix-code")`](https://bbuchsbaum.github.io/amatrix/articles/matrix-code.md),
  on speeding up code that already uses the Matrix package.
- The core refuses a GPU backend package that doesn’t match it and uses
  the CPU instead. Mismatched versions could previously return wrong
  values without an error. Reinstall the backends together with the
  core.
- [`amatrix_gpu_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)
  reports a backend that was built without its GPU library, and prints
  the command that replaces it.
- [`norm()`](https://rdrr.io/r/base/norm.html) of a plain numeric vector
  no longer overflows or underflows for very large or small values.
- A session keeps its direct GPU paths when the environment variable
  that records the device check is cleared after the first check.

## amatrix 0.1.0

Initial public release.

### Core architecture

- S4 classes `adgeMatrix` (dense) and `adgCMatrix` (sparse) extend the
  Matrix package with backend-dispatch slots for transparent GPU
  acceleration.
- Five backend targets: CPU (default), MLX (Apple Silicon), OpenCL
  (CLBlast), Metal (Apple sparse), and ArrayFire (portable GPU).
- Three precision modes: `"strict"` (float64 CPU), `"exact"` (float64
  CPU-pinned), and `"fast"` (float32-permitted GPU).
- Automatic dispatch planning with calibration thresholds, resident
  memory management, and predictable CPU fallback.

### Dense linear algebra

- `am_matmul`, `crossprod`, `tcrossprod`, `covariance`, `am_dist_matrix`
  — backend-dispatched with GPU-resident fast paths.
- `am_chol_factor`, `am_lu_factor`, `am_svd_factor` — factorization
  caching with solve, project, and reconstruct methods.
- `am_eigh`, `am_svd`, `rsvd`, `am_block_lanczos` — eigendecomposition
  and randomized/iterative spectral methods.
- `am_sinkhorn` — doubly-stochastic scaling with GPU-resident key-chain
  loop.
- `am_ewise`, `am_sweep`, `am_segment_sum`, `am_segment_mean` —
  element-wise and reduction operations.
- `am_woodbury_solve`, `am_woodbury_logdet` — Woodbury matrix identity
  solvers.

### Statistical models

- `am_many_lm` — fit multiple linear models via GPU-accelerated QR with
  coefficient caching.
- `am_lm_fit`, `am_array_lm`, `am_wls_fit` — single and weighted least
  squares.
- `am_ridge_path`, `am_ridge_fit` — ridge regression over lambda grids.
- `am_lm_loo_cv` — leave-one-out cross-validation via QR downdate.
- `am_pca_coef` — PCA coefficient extraction from cached SVD factors.

### Sparse operations

- `adgCMatrix` with backend-dispatched SpMV and SpMM via OpenCL, Metal,
  and MLX resident paths.
- `am_block_lanczos` and `am_svd_factor` subspace iteration on sparse
  inputs.

### Backend packages (separate installation)

- `amatrix.mlx` — Apple MLX backend via mlx-c; full dense + sparse
  support.
- `amatrix.opencl` — OpenCL + CLBlast backend; dense BLAS,
  factorizations, and sparse products.
- `amatrix.metal` — Apple Metal backend; sparse-first with MPSGraph
  kernels.
- `amatrix.arrayfire` — ArrayFire backend; portable GPU with safety
  gates for Apple Silicon.

### Benchmark harness

- `tools/benchmark-regression.R` — canonical regression harness with
  per-backend worker isolation, direct-file and source-entry parity, and
  automatic baseline comparison.

### Observability and honest defaults

- [`amatrix_backend_health_probe()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_health_probe.md)
  — run a canary op against a backend and record its health (`healthy` /
  `unhealthy:<reason>`). Every backend is probed on first use;
  subsequent routing decisions respect the probe.
- [`amatrix_backend_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_backend_status.md)
  now reports per-backend `health` and `health_reason` columns alongside
  capabilities, features, and precision modes.
- [`amatrix_fallback_log()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_fallback_log.md)
  and
  [`amatrix_fallback_log_reset()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_fallback_log_reset.md)
  — structured log of every dispatch fall-through from a backend to CPU.
  A non-empty log after a clean conformance run is a stop-ship
  condition.
- [`amatrix_benchmark_report()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_benchmark_report.md)
  — reads `tools/baseline.csv` and the cached calibration, returning
  cold-vs-warm timings, warm/cold ratios, calibrated thresholds, and
  `gpu_wins` flags per (op × backend).
- Calibration cache is tagged with a `sys_hash` over OS, machine,
  platform, and R version. Stale caches from a different machine are
  rejected automatically instead of producing wrong routing.
- Auto-fallback with telemetry: every backend error in
  `amatrix_dispatch_op` is re-signaled as a calling-style condition (so
  `withCallingHandlers` can observe the original error class) AND emits
  an `amatrix_fallback` condition with structured metadata, before
  routing to CPU.
- `mode = "balanced"` is now deprecated. It was never fully implemented
  (routed to CPU under the hood) and now maps to `"exact"` with a
  one-time-per-session deprecation warning. Use `"exact"` or `"fast"`.

### Pre-release review fixes

- Drop-in semantics: `x[i]` / `x[i] <- v` index elements as in base R;
  `log(x, base)` honours `base`;
  [`norm()`](https://rdrr.io/r/base/norm.html) matches
  [`base::norm()`](https://rdrr.io/r/base/norm.html) for every type and
  no longer alters [`norm()`](https://rdrr.io/r/base/norm.html) for
  plain matrices; [`t()`](https://rdrr.io/r/base/t.html) views support
  the usual matrix operations; results keep their amatrix class across
  sub-assignment, products with vectors and plain matrices, and
  [`kronecker()`](https://rdrr.io/r/base/kronecker.html).
- Identity-keyed caches can no longer return a factor of different data
  (after `-x`, [`round()`](https://rdrr.io/r/base/Round.html),
  [`signif()`](https://rdrr.io/r/base/Round.html),
  [`zapsmall()`](https://bbuchsbaum.github.io/amatrix/reference/matrix-exports.md),
  or re-used weights), and cache entries are released when their source
  matrix is collected.
- Loading the package, probing a backend and `am_trace_estim(seed = )`
  no longer touch the user’s random-number stream.
- [`am_block_lanczos()`](https://bbuchsbaum.github.io/amatrix/reference/am_block_lanczos.md)
  /
  [`am_block_svd()`](https://bbuchsbaum.github.io/amatrix/reference/am_block_lanczos.md)
  check residuals against a new `tol` argument, extend the iteration
  automatically and warn (`amatrix_not_converged`) when the tolerance is
  not met.
- [`am_lm_fit()`](https://bbuchsbaum.github.io/amatrix/reference/am_lm_fit.md)
  /
  [`am_wls_fit()`](https://bbuchsbaum.github.io/amatrix/reference/am_wls_fit.md)
  raise `amatrix_rank_deficient` for a singular design and warn
  (`amatrix_ill_conditioned`) when the normal equations are unreliable;
  [`am_lm_loo_cv()`](https://bbuchsbaum.github.io/amatrix/reference/am_lm_loo_cv.md)
  uses the exact leverage identity;
  [`am_lu_factor()`](https://bbuchsbaum.github.io/amatrix/reference/am_lu_factor.md)
  stores a real LU factorization.
- [`amatrix_calibrate()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_calibrate.md)
  writes to the user cache directory only with `persist = TRUE`.
- `am_dist_matrix(method = "cosine")` returns the cosine distance
  (`1 - similarity`); the similarity is
  `am_kernel_matrix(kernel = "cosine")`.
- [`sweep()`](https://rdrr.io/r/base/sweep.html) now dispatches on
  amatrix objects (it is exported as a standard generic with
  [`base::sweep`](https://rdrr.io/r/base/sweep.html) as default);
  [`am_sweep()`](https://bbuchsbaum.github.io/amatrix/reference/am_sweep.md)
  defaults to `FUN = "-"` like base;
  [`am_rowscale()`](https://bbuchsbaum.github.io/amatrix/reference/am_rowscale.md),
  [`am_colscale()`](https://bbuchsbaum.github.io/amatrix/reference/am_rowscale.md)
  and multiplicative sweeps keep sparse input sparse.
  [`mean()`](https://rdrr.io/r/base/mean.html),
  [`which()`](https://rdrr.io/r/base/which.html) and
  [`isSymmetric()`](https://rdrr.io/r/base/isSymmetric.html) work with
  only amatrix attached. `dim(x) <- value` returns a valid, freshly
  identified object.
- Much lower per-operation overhead and fewer data copies on the CPU
  path.
- Accelerator path: with `options(amatrix.defer_host = TRUE)` a
  successful dense product, cross-product or element-wise result was
  mistaken for a failure, which then marked the backend unhealthy and
  silently moved all work to the CPU; device-resident chains now work.
  When uncalibrated, small matrices and memory-bound operations on host
  data stay on the CPU instead of paying for a device round trip. The
  planner no longer resolves the calibration cache path on every
  operation.
- For package authors: a new article,
  [`vignette("package-authors")`](https://bbuchsbaum.github.io/amatrix/articles/package-authors.md);
  a testing kit
  ([`amatrix_test_backend()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_test_backend.md),
  [`amatrix_with_test_backend()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_with_test_backend.md),
  [`amatrix_skip_if_no_accelerator()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_skip_if_no_accelerator.md),
  [`amatrix_has_accelerator()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_has_accelerator.md));
  and `mode = "float32"` as an explicit spelling of `mode = "fast"`.
- Naming: the exported API uses two prefixes. `amatrix_*` covers
  session, backend and diagnostic functions; `am_*` covers everything
  that computes
  ([`am_matmul()`](https://bbuchsbaum.github.io/amatrix/reference/am_matmul.md),
  [`am_chol_factor()`](https://bbuchsbaum.github.io/amatrix/reference/am_chol_factor.md),
  [`am_svd_factor()`](https://bbuchsbaum.github.io/amatrix/reference/am_svd_factor.md),
  [`am_many_lm()`](https://bbuchsbaum.github.io/amatrix/reference/am_many_lm.md),
  [`am_lm_fit()`](https://bbuchsbaum.github.io/amatrix/reference/am_lm_fit.md),
  [`am_rsvd()`](https://bbuchsbaum.github.io/amatrix/reference/am_rsvd.md),
  [`am_irlba()`](https://bbuchsbaum.github.io/amatrix/reference/am_irlba.md),
  [`am_trace()`](https://bbuchsbaum.github.io/amatrix/reference/am_trace.md),
  [`am_sqrtm()`](https://bbuchsbaum.github.io/amatrix/reference/am_matfun.md),
  …). Class constructors and coercions
  ([`adgeMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/adgeMatrix.md),
  [`adgCMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/adgCMatrix.md),
  [`as_adgeMatrix()`](https://bbuchsbaum.github.io/amatrix/reference/as_adgeMatrix.md),
  [`kron_matrix()`](https://bbuchsbaum.github.io/amatrix/reference/kron_matrix.md),
  [`resident_handle()`](https://bbuchsbaum.github.io/amatrix/reference/resident_handle.md))
  and
  [`with_amatrix()`](https://bbuchsbaum.github.io/amatrix/reference/with_amatrix.md)
  keep their names. Attaching the package masks nothing from base R, the
  recommended packages, or packages such as ‘irlba’, ‘rsvd’ and ‘rlang’;
  `svd`, `norm`, `sweep`, `mean`, `which` and `isSymmetric` are exported
  only as standard generics whose default is the base function.

### Error handling and diagnostics

- GPU activation preserves session precision by default. Use
  `amatrix_use_gpu(precision = "fast")` to opt into float32. An
  explicitly strict block uses double copies of the fast inputs it
  names.
- [`amatrix_trace()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_trace.md)
  reports completed operations and failed device attempts, with the
  reason for a planned CPU step where it is known. `policy = "gpu"`
  prefers an eligible GPU. A `"gpu-required"` block requires confirmed
  GPU work and allows planned CPU steps. It applies the check even when
  [`return()`](https://rdrr.io/r/base/function.html) or
  [`break`](https://rdrr.io/r/base/Control.html) leaves the block early,
  and its error lists what ran.
- [`am_pairwise_sqdist_argmin()`](https://bbuchsbaum.github.io/amatrix/reference/am_pairwise_sqdist_argmin.md)
  returned labels one too high when it ran on a GPU. It now returns the
  same 1-based labels as the CPU version.
- [`am_kernel_matrix()`](https://bbuchsbaum.github.io/amatrix/reference/am_kernel_matrix.md)
  and
  [`am_dist_matrix()`](https://bbuchsbaum.github.io/amatrix/reference/am_dist_matrix.md)
  now use the GPU for a plain matrix under `policy = "gpu"` with fast
  precision, as they already did under `"auto"`. They used to stay on
  the CPU, so these results are now float32.
- [`amatrix_use_gpu()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_use_gpu.md)
  no longer accepts ArrayFire’s CPU runtime as a GPU. It used to report
  “GPU enabled” and switch the session to float32; it now leaves the
  session defaults alone, and
  [`amatrix_gpu_status()`](https://bbuchsbaum.github.io/amatrix/reference/amatrix_gpu_status.md)
  gives the reason.
- User-facing errors in wrapper functions now emit classed conditions
  (`amatrix_bad_arg`, `amatrix_bad_backend`, `amatrix_backend_exists`,
  `amatrix_subspace_error`) with `call = NULL` so messages don’t leak
  internal call stacks. `tryCatch(..., amatrix_bad_arg = ...)` and
  `expect_error(class = "amatrix_bad_arg")` both work.

### Quality machinery

- `planning_docs/quality-tracking.md` is the authoritative quality doc.
  It carries the coverage matrix (every exported op × four test types +
  benchmark row + per-backend tier), the stop-ship rules, and the honest
  backend tier assessment.
- `tools/audit-dispatch.R` — static AST-based audit that enumerates
  every required dispatch signature for `%*%` / `crossprod` /
  `tcrossprod` on mixed plain/amatrix pairs and fails the PR gate if any
  is missing.
- Residency tripwire (`options(amatrix.residency.tripwire = TRUE)` or
  `AMATRIX_RESIDENCY_TRIPWIRE=1`) increments a counter on every real
  GPU-to-host copy; the conformance suite asserts zero trips after a
  clean run.
- Three-lane CI: PR gate (`.github/workflows/R-CMD-check.yaml` +
  fast-gates job), nightly stress (`nightly-stress.yaml`), release gate
  (`release-gate.yaml` with required reviewers environment).
