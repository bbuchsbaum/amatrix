#!/bin/bash
# TEMP diagnosis, never merge.
R CMD INSTALL . > /tmp/inst.log 2>&1 || { cat /tmp/inst.log; exit 1; }
one() {
  echo "::group::$1"; cat /tmp/pre.R - > /tmp/$1.R
  s=$(date +%s); timeout -s ABRT -k 20 180 R -d "valgrind --num-callers=40" --vanilla -f /tmp/$1.R > /tmp/$1.out 2>&1; rc=$?
  echo "PIECE $1 exit $rc after $(( $(date +%s) - s )) s"; grep -E '^AT' /tmp/$1.out; grep -A30 'Process terminating' /tmp/$1.out; echo "::endgroup::"
}
cat > /tmp/pre.R <<'R'
suppressMessages({library(testthat); library(amatrix)}); set.seed(279L); options(amatrix.cache_lu = FALSE)
at <- function(...) cat("AT", format(Sys.time(), "%H:%M:%S"), ..., "\n")
R
export OPENBLAS_NUM_THREADS=1
one one_thread <<'R' &
for (n in c(1L, 2L, 5L, 17L, 97L, 257L)) { h <- matrix(rnorm(n * n), n) + diag(2 * n, n); a <- adgeMatrix(h, mode = "exact"); v <- rnorm(n); rhs <- matrix(rnorm(n * 7L), n)
at(n, "base vec"); x <- base::solve(h, v); at(n, "vec"); x <- solve(a, v); at(n, "base inv"); x <- base::solve(h); at(n, "inv"); x <- solve(a); at(n, "mat"); x <- solve(a, rhs); at(n, "wrapped"); x <- solve(a, adgeMatrix(rhs, mode = "exact")) }
at("done")
R
unset OPENBLAS_NUM_THREADS
one threads <<'R' &
for (n in c(1L, 2L, 5L, 17L, 97L, 257L)) { h <- matrix(rnorm(n * n), n) + diag(2 * n, n); a <- adgeMatrix(h, mode = "exact"); v <- rnorm(n); rhs <- matrix(rnorm(n * 7L), n)
at(n, "base vec"); x <- base::solve(h, v); at(n, "vec"); x <- solve(a, v); at(n, "base inv"); x <- base::solve(h); at(n, "inv"); x <- solve(a); at(n, "mat"); x <- solve(a, rhs); at(n, "wrapped"); x <- solve(a, adgeMatrix(rhs, mode = "exact")) }
at("done")
R
wait
