#define USE_FC_LEN_T
#include <R.h>
#include <Rinternals.h>
#include <R_ext/BLAS.h>
#include <string.h>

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
    /* Tile the transpose so writes stay local even for wide results. */
    for (R_xlen_t base = 0; base < n; base += 32) {
      const R_xlen_t end = base + 32 < n ? base + 32 : n;
      for (R_xlen_t j = base; j < n; ++j)
        for (R_xlen_t i = base; i < end && i < j; ++i)
          out[j + i * n] = out[i + j * n];
    }
  } else if (len) {
    memset(out, 0, (size_t) len * sizeof(double));
  }
  UNPROTECT(1);
  return result;
}
