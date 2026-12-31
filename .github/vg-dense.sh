#!/bin/bash
# TEMP diagnosis, never merge.
R CMD INSTALL . > /tmp/inst.log 2>&1 || { cat /tmp/inst.log; exit 1; }
one() {
  echo "::group::$1"; cat /tmp/pre.R - > /tmp/$1.R
  s=$(date +%s); timeout -s ABRT -k 20 180 R -d "valgrind --num-callers=40" --vanilla -f /tmp/$1.R > /tmp/$1.out 2>&1; rc=$?
  echo "PIECE $1 exit $rc after $(( $(date +%s) - s )) s"; grep -v '^> *$' /tmp/$1.out | tail -70; echo "::endgroup::"
}
cat > /tmp/pre.R <<'R'
suppressMessages({library(testthat); library(amatrix)}); set.seed(279L); options(amatrix.cache_lu = FALSE)
at <- function(...) cat("AT", format(Sys.time(), "%H:%M:%S"), ..., "\n")
R
one lu <<'R' &
m <- matrix(c(2, 5, 1, 7, 1, 0, 1, 3, 4), 3L); options(amatrix.cache_lu = TRUE); a <- adgeMatrix(m, mode = "exact"); v <- c(3, -1, 8)
at("gc"); amatrix_gc(); at("serialize"); b <- serialize(a, NULL); at("vec"); solve(a, v); at("base"); solve(m, v); at("inv"); solve(a); at("mat"); solve(a, matrix(1:6, 3L)); at("alias"); a@x[1] <- 17; solve(a, v); at("gc"); amatrix_gc(); at("done")
R
one sizes <<'R' &
for (n in c(1L, 2L, 5L, 17L, 97L, 257L)) { h <- matrix(rnorm(n * n), n) + diag(2 * n, n); a <- adgeMatrix(h, mode = "exact"); v <- rnorm(n); rhs <- matrix(rnorm(n * 7L), n)
at(n, "base vec"); x <- base::solve(h, v); at(n, "vec"); x <- solve(a, v); at(n, "base inv"); x <- base::solve(h); at(n, "inv"); x <- solve(a); at(n, "mat"); x <- solve(a, rhs); at(n, "wrapped"); x <- solve(a, adgeMatrix(rhs, mode = "exact")) }
at("done")
R
one singular <<'R' &
at("base singular"); try(base::solve(matrix(1, 2L, 2L), c(1, 2))); at("singular"); try(solve(adgeMatrix(matrix(1, 2L, 2L), mode = "exact"), c(1, 2))); at("done")
R
one small <<'R' &
s <- diag(c(1e-20, 1)); at("base inv"); try(base::solve(s)); at("base tol 0"); base::solve(s, c(1, 2), tol = 0); a <- adgeMatrix(s, mode = "exact"); at("inv"); try(solve(a)); at("tol 0"); solve(a, c(1, 2), tol = 0); at("shapes"); try(solve(a, 1)); try(solve(adgeMatrix(matrix(1:6, 2L), mode = "exact"))); at("done")
R
wait
