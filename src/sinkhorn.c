#include <R.h>
#include <Rinternals.h>
#include <R_ext/Utils.h>
#include <float.h>
#include <math.h>

static int order_of(SEXP x)
{
    SEXP dim = Rf_getAttrib(x, R_DimSymbol);
    if (TYPEOF(x) != REALSXP || TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2)
        Rf_error("expected a double matrix");
    int n = INTEGER(dim)[0];
    if (n < 0 || n != INTEGER(dim)[1] || XLENGTH(x) != (R_xlen_t)n * n)
        Rf_error("sinkhorn() currently requires a square matrix");
    return n;
}

/* Check support and accumulate the first row divisors in one read. Preserve
 * R's extended-precision accumulation on platforms that provide it. */
SEXP am_sinkhorn_validate(SEXP x)
{
    int n = order_of(x);
    const double *src = (const double *)DATAPTR_RO(x);
    /* R_alloc aligns to 8 bytes only, and long double can need 16. */
    long double *rows = R_allocLD(n);
    for (int i = 0; i < n; ++i) rows[i] = 0;
    double smallest = DBL_MAX, largest = 0;
    int zero_col = 0;
    for (int j = 0; j < n; ++j, src += n) {
        if (!(j % 1024)) R_CheckUserInterrupt();
        double high = 0, low = DBL_MAX;
        for (int i = 0; i < n; ++i) {
            double v = src[i];
            if (!R_FINITE(v)) Rf_error("A must contain only finite non-missing values");
            if (v < 0) Rf_error("A must be elementwise non-negative");
            rows[i] += v;
            if (v > high) high = v;
            if (v > 0 && v < low) low = v;
        }
        if (high == 0) zero_col = 1;
        if (largest < high) largest = high;
        if (smallest > low) smallest = low;
    }
    SEXP result = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP scale = PROTECT(Rf_allocVector(REALSXP, n));
    for (int i = 0; i < n; ++i) {
        if (zero_col || rows[i] == 0)
            Rf_error("A must have strictly positive row sums and column sums");
        REAL(scale)[i] = rows[i] > DBL_MAX ? R_PosInf : (double)rows[i];
    }
    /* A fast device can flush subnormals. Do not lose positive support
     * during upload or overflow a row reduction in single precision. */
    int float_ok = n && largest < FLT_MAX / (double)n &&
                   smallest >= FLT_MIN && smallest / largest >= FLT_MIN * (double)n;
    SET_VECTOR_ELT(result, 0, scale);
    SET_VECTOR_ELT(result, 1, Rf_ScalarLogical(float_ok));
    UNPROTECT(2);
    return result;
}

/* One private output. Its just-normalized columns supply the row sums for
 * the next sweep without transposing or reading a second full matrix. */
SEXP am_sinkhorn_host(SEXP x, SEXP initial, SEXP limit, SEXP tolerance,
                      SEXP interval, SEXP floor_r)
{
    int n = order_of(x), max_iter = Rf_asInteger(limit), check = Rf_asInteger(interval);
    double tol = Rf_asReal(tolerance), eps = Rf_asReal(floor_r);
    if (TYPEOF(initial) != REALSXP || XLENGTH(initial) != n ||
        max_iter < 1 || check < 1 || !R_FINITE(tol) || tol < 0 ||
        !R_FINITE(eps) || eps <= 0)
        Rf_error("invalid Sinkhorn controls or initial scales");

    SEXP result = PROTECT(Rf_allocVector(VECSXP, 4));
    /* Hand the flat output directly to the Matrix x slot. */
    SEXP work = PROTECT(Rf_allocVector(REALSXP, XLENGTH(x)));
    double *dst = REAL(work);
    const double *src = (const double *)DATAPTR_RO(x);
    double *scale = (double *)R_alloc(n, sizeof(double));
    long double *rows = R_allocLD(n);
    int overflow = 0;
    for (int i = 0; i < n; ++i) {
        scale[i] = REAL(initial)[i];
        if (!R_FINITE(scale[i])) overflow = 1;
    }
    if (overflow) {
        /* Only an initial row can exceed DBL_MAX. Its true sum already
         * exceeds any legal floor, so pre-scale that row before dividing. */
        for (int i = 0; i < n; ++i) {
            int large = !R_FINITE(scale[i]);
            long double total = 0;
            for (int j = 0; j < n; ++j) {
                R_xlen_t k = i + (R_xlen_t)j * n;
                dst[k] = large ? src[k] * (0.5 / n) : src[k];
                total += dst[k];
            }
            if (large) scale[i] = (double)total;
        }
        src = dst;
    }
    int iter = 0;
    double row_error = 0, col_error = 0;
    while (n && iter < max_iter) {
        R_CheckUserInterrupt();
        ++iter;
        int inspect = iter == max_iter || (tol > 0 && iter % check == 0);
        for (int i = 0; i < n; ++i) {
            if (iter > 1) scale[i] = (double)rows[i];
            if (scale[i] < eps && !(iter == 1 && overflow && !R_FINITE(REAL(initial)[i])))
                scale[i] = eps;
            rows[i] = 0;
        }
        col_error = 0;
        for (int j = 0; j < n; ++j) {
            R_xlen_t offset = (R_xlen_t)j * n;
            double *col = dst + offset;
            long double sum = 0;
            for (int i = 0; i < n; ++i) {
                col[i] = src[offset + i] / scale[i];
                sum += col[i];
            }
            double denom = (double)sum > eps ? (double)sum : eps;
            long double after = 0;
            for (int i = 0; i < n; ++i) {
                double v = col[i] / denom;
                col[i] = v;
                rows[i] += v;
                if (inspect) after += v;
            }
            if (inspect) col_error = fmax(col_error, fabs((double)after - 1));
        }
        src = dst;
        if (inspect) {
            row_error = 0;
            for (int i = 0; i < n; ++i)
                row_error = fmax(row_error, fabs((double)rows[i] - 1));
            if (row_error < tol && col_error < tol) break;
        }
    }
    SET_VECTOR_ELT(result, 0, work);
    SET_VECTOR_ELT(result, 1, Rf_ScalarInteger(iter));
    SET_VECTOR_ELT(result, 2, Rf_ScalarReal(row_error));
    SET_VECTOR_ELT(result, 3, Rf_ScalarReal(col_error));
    UNPROTECT(2);
    return result;
}
