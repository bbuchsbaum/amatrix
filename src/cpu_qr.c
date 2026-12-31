#include "cpu_fast.h"
#include <R_ext/Applic.h>
#include <limits.h>
#include <math.h>
#include <string.h>

/* Match the operation numbers in R/qr.R. Only apply these reflectors
 * to a full-column-rank real LINPACK factor, never to a LAPACK one. */
enum { GET_R, GET_Q, QY, QTY, COEF, FITTED, RESIDUAL, SOLVE };

static int finite_copy(double *dst, const double *src, R_xlen_t n) {
    int ok = 1;
    for (R_xlen_t i = 0; i < n; ++i) {
        ok &= !!isfinite(src[i]);
        dst[i] = src[i];
    }
    return ok;
}

static int valid_names(SEXP dn, int m, int n) {
    if (dn == R_NilValue) return 1;
    if (TYPEOF(dn) != VECSXP || XLENGTH(dn) != 2 || Rf_isObject(dn)) return 0;
    for (int j = 0; j < 2; ++j) {
        SEXP v = VECTOR_ELT(dn, j);
        if (v != R_NilValue && (TYPEOF(v) != STRSXP || XLENGTH(v) != (j ? n : m) ||
            Rf_isObject(v) || Rf_getAttrib(v, R_NamesSymbol) != R_NilValue)) return 0;
    }
    return 1;
}

static SEXP labels(SEXP dn, int j) {
    return dn == R_NilValue ? R_NilValue : VECTOR_ELT(dn, j);
}

/* Same routine and tolerance as base::qr.default, with the factor
 * written directly into its final matrix. Options, wide or
 * empty inputs and nonfinite entries stay with base. */
static SEXP factor_values(SEXP x, SEXP dim, SEXP dn) {
    if (TYPEOF(x) != REALSXP || Rf_isObject(x) ||
        TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2) return R_NilValue;
    int m = INTEGER(dim)[0], p = INTEGER(dim)[1];
    if (p <= 0 || m < p || XLENGTH(x) > INT_MAX || XLENGTH(x) != (double)m * p ||
        !valid_names(dn, m, p))
        return R_NilValue;
    SEXP a = PROTECT(Rf_allocMatrix(REALSXP, m, p));
    if (!finite_copy(REAL(a), REAL_RO(x), XLENGTH(x))) {
        UNPROTECT(1);
        return R_NilValue;
    }
    const char *names[] = {"qr", "rank", "qraux", "pivot", ""};
    SEXP out = PROTECT(Rf_mkNamed(VECSXP, names));
    SET_VECTOR_ELT(out, 0, a);
    SET_VECTOR_ELT(out, 1, Rf_allocVector(INTSXP, 1));
    SET_VECTOR_ELT(out, 2, Rf_allocVector(REALSXP, p));
    SET_VECTOR_ELT(out, 3, Rf_allocVector(INTSXP, p));
    int *pivot = INTEGER(VECTOR_ELT(out, 3));
    for (int j = 0; j < p; ++j) pivot[j] = j + 1;
    double *work = (double *)R_alloc((size_t)2 * p, sizeof(double));
    double tol = 1e-7;
    F77_CALL(dqrdc2)(REAL(a), &m, &m, &p, &tol, INTEGER(VECTOR_ELT(out, 1)),
                     REAL(VECTOR_ELT(out, 2)), pivot, work);
    if (dn != R_NilValue) {
        SEXP cols = labels(dn, 1);
        if (cols != R_NilValue && INTEGER(VECTOR_ELT(out, 1))[0] < p) {
            SEXP reordered = PROTECT(Rf_shallow_duplicate(dn));
            SEXP names2 = PROTECT(Rf_allocVector(STRSXP, p));
            for (int j = 0; j < p; ++j)
                SET_STRING_ELT(names2, j, STRING_ELT(cols, pivot[j] - 1));
            SET_VECTOR_ELT(reordered, 1, names2);
            Rf_setAttrib(a, R_DimNamesSymbol, reordered);
            UNPROTECT(2);
        } else Rf_setAttrib(a, R_DimNamesSymbol, dn);
    }
    SEXP cls = PROTECT(Rf_mkString("qr"));
    Rf_setAttrib(out, R_ClassSymbol, cls);
    UNPROTECT(3);
    return out;
}

SEXP am_qr_factor(SEXP x) {
    int s4 = Rf_isS4(x);
    if (s4) {
        if (!Rf_inherits(x, "dgeMatrix")) return R_NilValue;
        SEXP cls = PROTECT(Rf_getAttrib(x, R_ClassSymbol));
        SEXP pkg = Rf_getAttrib(cls, Rf_install("package"));
        UNPROTECT(1);
        if (TYPEOF(pkg) != STRSXP || XLENGTH(pkg) != 1 ||
            strcmp(CHAR(STRING_ELT(pkg, 0)), "Matrix")) return R_NilValue;
    }
    SEXP dim = PROTECT(Rf_getAttrib(x, s4 ? Rf_install("Dim") : R_DimSymbol));
    SEXP dn = PROTECT(Rf_getAttrib(x, s4 ? Rf_install("Dimnames") : R_DimNamesSymbol));
    SEXP data = PROTECT(s4 ? Rf_getAttrib(x, Rf_install("x")) : x), ans = R_NilValue;
    if (!s4) {
        ans = factor_values(data, dim, dn);
    } else if (TYPEOF(dn) == VECSXP && XLENGTH(dn) == 2) {
        int named = VECTOR_ELT(dn, 0) != R_NilValue || VECTOR_ELT(dn, 1) != R_NilValue ||
                    Rf_getAttrib(dn, R_NamesSymbol) != R_NilValue;
        ans = factor_values(data, dim, named ? dn : R_NilValue);
    }
    UNPROTECT(3);
    return ans;
}

/* The caller has validated the factor, the shapes and both sets of labels. */
static SEXP apply_factor(SEXP state, SEXP qr, SEXP y, int what, int full, int m, int p,
                         int cols, int vector, SEXP dn, SEXP ydnames) {
    int plain = state == R_NilValue, coefficients = what == COEF || what == SOLVE;
    int rows = coefficients || (what == GET_R && !full) ? p : m;
    SEXP x = VECTOR_ELT(qr, 0), aux = VECTOR_ELT(qr, 2);
    const double *a = REAL_RO(x);
    SEXP data = PROTECT(vector && !coefficients ? Rf_duplicate(y) :
                        plain && !vector ? Rf_allocMatrix(REALSXP, rows, cols) :
                        Rf_allocVector(REALSXP, (R_xlen_t)rows * cols));
    double *out = REAL(data);
    if (what == GET_R) {
        /* Extract directly into the result without row/column masks. */
        for (int j = 0; j < p; ++j) {
            double *col = out + (R_xlen_t)j * rows;
            memcpy(col, a + (R_xlen_t)j * m, (size_t)(j + 1) * sizeof(double));
            memset(col + j + 1, 0, (size_t)(rows - j - 1) * sizeof(double));
        }
    } else {
        /* R's dqrsl replaces the diagonal temporarily. Some of its
         * wrappers also use y for scratch. Never lend either R argument
         * to those routines. R_alloc storage dies at the end of .Call. */
        R_xlen_t size = (R_xlen_t)m * cols;
        double *work = (double *)R_alloc(XLENGTH(x), sizeof(double));
        double *rhs = (double *)R_alloc(size, sizeof(double));
        double *qraux = (double *)R_alloc(p, sizeof(double));
        if (!finite_copy(work, a, XLENGTH(x)) || !finite_copy(qraux, REAL_RO(aux), p))
            goto slow;
        if (what == GET_Q) {
            memset(rhs, 0, (size_t)size * sizeof(double));
            for (int j = 0; j < cols; ++j) rhs[(R_xlen_t)j * m + j] = 1;
        } else if (!finite_copy(rhs, REAL_RO(y), size)) goto slow;

        if (what == QY || what == GET_Q)
            F77_CALL(dqrqy)(work, &m, &p, qraux, rhs, &cols, out);
        else if (what == QTY)
            F77_CALL(dqrqty)(work, &m, &p, qraux, rhs, &cols, out);
        else if (what == FITTED || what == RESIDUAL) {
            /* In Q coordinates, the first p rows span the fitted space.
             * Project there or onto its complement, then transform back.
             * This keeps the LINPACK order without R's private wrappers. */
            F77_CALL(dqrqty)(work, &m, &p, qraux, rhs, &cols, out);
            for (int j = 0; j < cols; ++j) {
                R_xlen_t offset = (R_xlen_t)j * m;
                if (what == FITTED) {
                    memcpy(rhs + offset, out + offset, (size_t)p * sizeof(double));
                    memset(rhs + offset + p, 0, (size_t)(m - p) * sizeof(double));
                } else {
                    memset(rhs + offset, 0, (size_t)p * sizeof(double));
                    memcpy(rhs + offset + p, out + offset + p, (size_t)(m - p) * sizeof(double));
                }
            }
            F77_CALL(dqrqy)(work, &m, &p, qraux, rhs, &cols, out);
        } else {
            int info = 0;
            F77_CALL(dqrcf)(work, &m, &p, qraux, rhs, &cols, out, &info);
            if (info) goto slow;
            if (what == SOLVE)
                for (R_xlen_t j = 0; j < XLENGTH(data); ++j)
                    if (ISNAN(out[j])) out[j] = 0.0;
        }
    }
    if (vector) {
        if (coefficients && labels(dn, 1) != R_NilValue)
            Rf_setAttrib(data, R_NamesSymbol, labels(dn, 1));
        UNPROTECT(1);
        return data;
    }
    /* Q is unlabelled. Qy, fitted and residuals take the RHS axes.
     * R keeps factor axes, and coefficients use both column name sets. */
    SEXP axes = ydnames;
    if (what == GET_R) {
        axes = dn;
        if (rows < m && labels(dn, 0) != R_NilValue) {
            axes = PROTECT(Rf_shallow_duplicate(dn));
            SEXP first = PROTECT(Rf_allocVector(STRSXP, rows));
            SEXP source = labels(dn, 0);
            for (int j = 0; j < rows; ++j) SET_STRING_ELT(first, j, STRING_ELT(source, j));
            SET_VECTOR_ELT(axes, 0, first);
            UNPROTECT(2);
        }
    } else if (coefficients) {
        axes = PROTECT(Rf_allocVector(VECSXP, 2));
        SET_VECTOR_ELT(axes, 0, labels(dn, 1));
        SET_VECTOR_ELT(axes, 1, labels(ydnames, 1));
        UNPROTECT(1);
    }
    PROTECT(axes);
    if (plain) {
        if (axes != R_NilValue && (!coefficients || labels(axes, 0) != R_NilValue ||
                                    labels(axes, 1) != R_NilValue))
            Rf_setAttrib(data, R_DimNamesSymbol, axes);
        UNPROTECT(2);
        return data;
    }
    SEXP ans = am_qr_result(state, data, rows, cols, axes, VECTOR_ELT(qr, 5), VECTOR_ELT(qr, 6));
    UNPROTECT(1);
    UNPROTECT(1);
    return ans;
slow:
    UNPROTECT(1);
    return R_NilValue;
}

SEXP am_qr_apply(SEXP state, SEXP qr, SEXP y, SEXP op, SEXP complete) {
    int plain = state == R_NilValue;
    if (TYPEOF(qr) != VECSXP || (plain ? XLENGTH(qr) != 4 : XLENGTH(qr) < 7) ||
        !Rf_inherits(qr, "qr") ||
        Rf_getAttrib(qr, Rf_install("useLAPACK")) != R_NilValue ||
        TYPEOF(op) != INTSXP || XLENGTH(op) != 1 ||
        TYPEOF(complete) != LGLSXP || XLENGTH(complete) != 1 ||
        LOGICAL(complete)[0] == NA_LOGICAL) return R_NilValue;
    int what = INTEGER(op)[0], full = LOGICAL(complete)[0];
    if (what < GET_R || what > SOLVE) return R_NilValue;
    /* Base QR fields in their native order, followed by representation,
     * backend and precision. Fall back for earlier saved wrappers. */
    SEXP x = VECTOR_ELT(qr, 0), rank = VECTOR_ELT(qr, 1);
    SEXP aux = VECTOR_ELT(qr, 2), pivot = VECTOR_ELT(qr, 3);
    if (plain && XLENGTH(Rf_getAttrib(qr, R_ClassSymbol)) != 1) return R_NilValue;
    SEXP names = Rf_getAttrib(qr, R_NamesSymbol);
    if (TYPEOF(names) != STRSXP) return R_NilValue;
    if (plain) {
        if (XLENGTH(names) != 4 ||
            strcmp(CHAR(STRING_ELT(names, 0)), "qr") ||
            strcmp(CHAR(STRING_ELT(names, 1)), "rank") ||
            strcmp(CHAR(STRING_ELT(names, 2)), "qraux") ||
            strcmp(CHAR(STRING_ELT(names, 3)), "pivot") || Rf_isObject(x))
            return R_NilValue;
    } else if (XLENGTH(names) < 7 ||
               strcmp(CHAR(STRING_ELT(names, 5)), "backend") ||
               strcmp(CHAR(STRING_ELT(names, 6)), "precision")) return R_NilValue;
    SEXP dim = Rf_getAttrib(x, R_DimSymbol);
    if (TYPEOF(x) != REALSXP || TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2 ||
        TYPEOF(rank) != INTSXP || XLENGTH(rank) != 1 ||
        TYPEOF(aux) != REALSXP || TYPEOF(pivot) != INTSXP) return R_NilValue;
    int m = INTEGER(dim)[0], p = INTEGER(dim)[1];
    if (p <= 0 || m < p || INTEGER(rank)[0] != p || XLENGTH(x) > INT_MAX ||
        XLENGTH(x) != (double)m * p || XLENGTH(aux) != p || XLENGTH(pivot) != p)
        return R_NilValue;

    /* The ordinary path can receive externally constructed QR objects.
     * Delegate nontrivial pivoting to the original methods. */
    if (plain) {
        const int *order = INTEGER_RO(pivot);
        for (int j = 0; j < p; ++j)
            if (order[j] != j + 1) return R_NilValue;
    }
    int vector = 0, cols = p, uses_rhs = what != GET_R && what != GET_Q;
    if (uses_rhs) {
        if (TYPEOF(y) != REALSXP || Rf_isObject(y)) return R_NilValue;
        SEXP yd = Rf_getAttrib(y, R_DimSymbol);
        vector = yd == R_NilValue;
        if (!vector && (TYPEOF(yd) != INTSXP || XLENGTH(yd) != 2 ||
                        INTEGER(yd)[0] != m)) return R_NilValue;
        cols = vector ? 1 : INTEGER(yd)[1];
        if (cols <= 0 || (double)m * cols != XLENGTH(y)) return R_NilValue;
    } else if (what == GET_Q && full) cols = m;
    if ((double)m * cols > INT_MAX) return R_NilValue;
    SEXP dn = PROTECT(Rf_getAttrib(x, R_DimNamesSymbol));
    SEXP ydnames = PROTECT(uses_rhs ? Rf_getAttrib(y, R_DimNamesSymbol) : R_NilValue);
    SEXP ans = valid_names(dn, m, p) && valid_names(ydnames, m, cols) ?
        apply_factor(state, qr, y, what, full, m, p, cols, vector, dn, ydnames) : R_NilValue;
    UNPROTECT(2);
    return ans;
}
