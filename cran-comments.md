# cran-comments.md

This is the first submission of amatrix to CRAN.

## Test environments

All runs date from 2026-12-31.

* macOS 27.2 (arm64), R 4.5.1, `R CMD check --as-cran` (local)
* GitHub Actions, `R CMD check`:
  * macOS 26.7 (arm64), R 4.6.2
  * Windows Server 2022, R 4.6.2
  * Ubuntu 26.04, R 4.6.2 and R-devel (r91200)
* R-hub containers, R-devel: clang-ASAN/UBSAN, gcc-ASAN/UBSAN, valgrind, rchk
  and Intel MKL
* Compatibility workflows on Linux, macOS and Windows with R 4.3.2 to 4.6.2 and
  Matrix 1.5-0 to the current release

## R CMD check results

GitHub Actions and R-hub: 0 errors, 0 warnings, 0 notes. The sanitizers,
valgrind and rchk report no problems in the package.

Local `--as-cran`: 0 errors, 1 warning, 2 notes. Only the first note concerns
the package.

* NOTE, CRAN incoming feasibility:

  ```
  New submission

  Suggests or Enhances not in mainstream repositories:
    amatrix.mlx, amatrix.arrayfire, amatrix.opencl, amatrix.metal
  Availability using Additional_repositories specification:
    amatrix.mlx         yes   https://bbuchsbaum.r-universe.dev
    amatrix.arrayfire   yes   https://bbuchsbaum.r-universe.dev
    amatrix.opencl      yes   https://bbuchsbaum.r-universe.dev
    amatrix.metal       yes   https://bbuchsbaum.r-universe.dev
  ```

  These four packages add optional GPU support. They are separate because each
  has its own system requirements. amatrix uses them only when they are
  installed, and checks that their version matches. Without them it runs on the
  CPU, and the tests that need a GPU are skipped. The GitHub Actions and R-hub
  checks above ran without any of them.

* WARNING, installation: the local compiler does not know a warning option
  named in R's own header `R_ext/Boolean.h` (`-Wfixed-enum-extension`).

* NOTE, HTML manual: the local copy of HTML Tidy is too old for the check.

## Valgrind

With a multi-threaded OpenBLAS, the tests can stall under valgrind, because
OpenBLAS threads spin while they wait and valgrind runs one thread at a time.
We ran it with `OPENBLAS_NUM_THREADS=1`.

## Reverse dependencies

None: this is a new package.
