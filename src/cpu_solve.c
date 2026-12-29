#define USE_FC_LEN_T
#include "cpu_fast.h"
#include <R_ext/Lapack.h>
#include <float.h>
#include <limits.h>
#include <string.h>

/* Keep at most one system: two 2048-square double arrays and 2048 pivots.
 * Never trust an object ID, slot identity, or a hash to imply that mutable
 * coefficients have not changed. The private snapshot also avoids retaining
 * an ALTREP input's owner or serializing a cache in a user object. */
enum { SNAPSHOT, LU, PIVOTS, FIELDS };

static int same_system(SEXP cache, const double *a, int n) {
    if (TYPEOF(cache) != VECSXP || XLENGTH(cache) != FIELDS) return 0;
    SEXP snapshot = VECTOR_ELT(cache, SNAPSHOT), lu = VECTOR_ELT(cache, LU);
    SEXP piv = VECTOR_ELT(cache, PIVOTS);
    if (TYPEOF(piv) != INTSXP || XLENGTH(piv) != n ||
        TYPEOF(snapshot) != REALSXP || XLENGTH(snapshot) != (R_xlen_t)n * n ||
        TYPEOF(lu) != REALSXP || XLENGTH(lu) != XLENGTH(snapshot)) return 0;
    const int *ipiv = INTEGER_RO(piv);
    for (int i = 0; i < n; ++i)
        if (ipiv[i] < i + 1 || ipiv[i] > n) return 0;
    return memcmp(a, REAL_RO(snapshot), (size_t)n * n * sizeof(double)) == 0;
}

/* The public method handles nondefault tolerances, special storage and
 * errors. Return NULL to let the normal R path reproduce its diagnostics. */
SEXP am_dense_lu(SEXP state, SEXP symbol, SEXP cache, SEXP a, SEXP b, int n, int p) {
    const double *src = REAL_RO(a);
    int info = 0;
    R_xlen_t count = (R_xlen_t)n * n;
    size_t bytes = (size_t)count * sizeof(double);
    SEXP lu, piv;
    if (same_system(cache, src, n)) {
        lu = PROTECT(VECTOR_ELT(cache, LU));
        piv = PROTECT(VECTOR_ELT(cache, PIVOTS));
    } else {
        double scratch;
        double anorm = F77_CALL(dlange)("1", &n, &n, src, &n, &scratch FCONE);
        if (!(anorm > 0) || !R_FINITE(anorm)) return R_NilValue;
        lu = PROTECT(Rf_allocVector(REALSXP, count));
        piv = PROTECT(Rf_allocVector(INTSXP, n));
        memcpy(REAL(lu), src, bytes);
        F77_CALL(dgetrf)(&n, &n, REAL(lu), &n, INTEGER(piv), &info);
        if (info) { UNPROTECT(2); return R_NilValue; }
        double rcond, *work = (double *)R_alloc((size_t)4 * n, sizeof(double));
        int *iwork = (int *)R_alloc(n, sizeof(int));
        F77_CALL(dgecon)("1", &n, REAL(lu), &n, &anorm, &rcond, work, iwork, &info FCONE);
        if (info || !(rcond >= DBL_EPSILON)) { UNPROTECT(2); return R_NilValue; }
        if (n <= 2048 && symbol != R_NilValue) {
            SEXP entry = PROTECT(Rf_allocVector(VECSXP, FIELDS));
            SEXP snapshot = PROTECT(Rf_allocVector(REALSXP, count));
            memcpy(REAL(snapshot), src, bytes);
            SET_VECTOR_ELT(entry, SNAPSHOT, snapshot);
            SET_VECTOR_ELT(entry, LU, lu);
            SET_VECTOR_ELT(entry, PIVOTS, piv);
            Rf_defineVar(symbol, entry, state);
            UNPROTECT(2);
        }
    }
    SEXP data = PROTECT(am_cpu_alloc(state, (R_xlen_t)n * p));
    double *out = REAL(data);
    if (b != R_NilValue) {
        memcpy(out, REAL_RO(b), (size_t)n * p * sizeof(double));
        F77_CALL(dgetrs)("N", &n, &p, REAL_RO(lu), &n, INTEGER_RO(piv), out, &n, &info FCONE);
    } else {
        memcpy(out, REAL_RO(lu), bytes);
        int lwork = -1;
        double query;
        F77_CALL(dgetri)(&n, out, &n, INTEGER(piv), &query, &lwork, &info);
        if (info || !(query >= n && query <= INT_MAX)) { UNPROTECT(3); return R_NilValue; }
        lwork = (int)query;
        double *work = (double *)R_alloc(lwork, sizeof(double));
        F77_CALL(dgetri)(&n, out, &n, INTEGER(piv), work, &lwork, &info);
    }
    UNPROTECT(3);
    return info ? R_NilValue : data;
}

/* Matrix's denseLU stores DGETRF output and one-based pivot indices.
 * Older releases have no solve(denseLU, matrix) method. Check every
 * pivot before passing an externally supplied S4 factor to LAPACK. */
SEXP am_lu_apply(SEXP lu, SEXP piv, SEXP dims, SEXP rhs) {
    SEXP shape = Rf_getAttrib(rhs, R_DimSymbol);
    if (TYPEOF(lu) != REALSXP || TYPEOF(piv) != INTSXP ||
        TYPEOF(dims) != INTSXP || XLENGTH(dims) != 2 ||
        TYPEOF(rhs) != REALSXP || TYPEOF(shape) != INTSXP || XLENGTH(shape) != 2)
        Rf_error("invalid LU factor or right-hand side");
    int n = INTEGER(dims)[0], p = INTEGER(shape)[1];
    if (n <= 0 || p < 0 || INTEGER(dims)[1] != n || INTEGER(shape)[0] != n ||
        XLENGTH(piv) != n || XLENGTH(lu) != (double)n * n || XLENGTH(rhs) != (double)n * p)
        Rf_error("invalid dimensions for LU solve");
    return am_lu_values(lu, piv, rhs, n, p, 0);
}

/* Callers validate the matrix extents. When applying a Matrix factor,
 * delegate exceptional pivots to its version-specific method. */
SEXP am_lu_values(SEXP lu, SEXP piv, SEXP rhs, int n, int p, int plain) {
    const int *ipiv = INTEGER_RO(piv);
    const double *values = REAL_RO(lu);
    for (int i = 0; i < n; ++i) {
        if (ipiv[i] <= i || ipiv[i] > n) {
            if (plain) return R_NilValue;
            Rf_error("invalid LU pivot index");
        }
        if (values[(R_xlen_t)i * n + i] == 0.0) {
            if (plain) return R_NilValue;
            Rf_error("lu_solve: matrix is exactly singular (zero pivot in U)");
        }
    }
    SEXP result = PROTECT(plain ? Rf_allocVector(REALSXP, (R_xlen_t)n * p) :
                          Rf_allocMatrix(REALSXP, n, p));
    if (p) {
        int info = 0;
        double *out = REAL(result);
        memcpy(out, REAL_RO(rhs), (size_t)n * p * sizeof(double));
        F77_CALL(dgetrs)("N", &n, &p, values, &n, ipiv, out, &n, &info FCONE);
        if (info) Rf_error("DGETRS failed with code %d", info);
    }
    UNPROTECT(1);
    return result;
}
