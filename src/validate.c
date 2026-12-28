#include <R.h>
#include <Rinternals.h>
#include <math.h>

/* Check a real payload without allocating a logical vector as large as the
 * input. Never request a writable pointer from a shared matrix or a lazy
 * device result. Read pointerless ALTREP vectors in bounded regions. */
SEXP am_all_finite(SEXP x) {
    if (TYPEOF(x) != REALSXP) Rf_error("expected a double vector");
    const R_xlen_t n = XLENGTH(x);
    const double *data = DATAPTR_OR_NULL(x);
    double region[1024];
    for (R_xlen_t pos = 0; pos < n; ) {
        const double *p;
        R_xlen_t len = n - pos;
        if (data) {
            if (len > 1048576) len = 1048576;
            p = data + pos;
        } else {
            if (len > 1024) len = 1024;
            R_xlen_t count = REAL_GET_REGION(x, pos, len, region);
            if (count <= 0 || count > len) Rf_error("incomplete numeric region");
            len = count;
            p = region;
        }
        int finite = 1;
        for (R_xlen_t i = 0; i < len; ++i) finite &= isfinite(p[i]) != 0;
        if (!finite) return Rf_ScalarLogical(FALSE);
        pos += len;
        if (pos < n && (data || pos % 1048576 == 0)) R_CheckUserInterrupt();
    }
    return Rf_ScalarLogical(TRUE);
}
