#define USE_FC_LEN_T
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>
#include <string.h>

/* Read four adjacent columns together and write contiguous runs of four
 * doubles. Keep only eight output columns active to limit cache conflicts
 * when the leading dimension is a power of two. */
static void mirror_upper(double *out, R_xlen_t n) {
  for (R_xlen_t base = 0; base < n; base += 8) {
    R_xlen_t end = base + 8 < n ? base + 8 : n;
    for (R_xlen_t j = base; j < end; ++j)
      for (R_xlen_t i = base; i < j; ++i)
        out[j + i * n] = out[i + j * n];
    R_xlen_t j = end;
    for (; j + 3 < n; j += 4) {
      const double *a = out + base + j * n, *b = a + n, *c = b + n, *d = c + n;
      for (R_xlen_t i = 0; i < 8; ++i) {
        double *t = out + (base + i) * n + j;
        t[0] = a[i]; t[1] = b[i]; t[2] = c[i]; t[3] = d[i];
      }
    }
    for (; j < n; ++j)
      for (R_xlen_t i = base; i < end; ++i)
        out[j + i * n] = out[i + j * n];
  }
}

/* The general result needs both triangles. Compute one and mirror it in
 * place, avoiding a second n-by-n allocation to expand a symmetric Matrix. */
SEXP am_dense_gram(SEXP data, SEXP dim, SEXP transpose) {
  if (TYPEOF(data) != REALSXP || TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2 ||
      TYPEOF(transpose) != LGLSXP || XLENGTH(transpose) != 1 ||
      LOGICAL(transpose)[0] == NA_LOGICAL)
    error("invalid dense Gram arguments");

  const int rows = INTEGER(dim)[0], cols = INTEGER(dim)[1];
  const int trans = LOGICAL(transpose)[0];
  const int n = trans ? rows : cols, k = trans ? cols : rows;
  if (rows < 0 || cols < 0 || (double) rows * cols != XLENGTH(data) ||
      (double) n * n > R_XLEN_T_MAX)
    error("invalid dense Gram dimensions");

  const R_xlen_t len = (R_xlen_t) n * n;
  SEXP result = PROTECT(allocVector(REALSXP, len));
  double *out = REAL(result);
  if (n && k) {
    const double one = 1.0, zero = 0.0;
    F77_CALL(dsyrk)("U", trans ? "N" : "T", &n, &k, &one, REAL(data),
                    &rows, &zero, out, &n FCONE FCONE);
    mirror_upper(out, n);
  } else if (len) {
    memset(out, 0, (size_t) len * sizeof(double));
  }
  UNPROTECT(1);
  return result;
}
