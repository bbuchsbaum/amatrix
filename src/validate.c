#include <R.h>
#include <Rinternals.h>
#include <Rversion.h>
#include <math.h>
#include <string.h>

#if R_VERSION < R_Version(4, 5, 0)
# define R_ParentEnv(x) ENCLOS(x)
#endif

/* A mode="function" lookup can force promises and run active bindings.
 * Identify local names first, without reading anything. Package functions
 * are resolved afresh by the ordinary lookup, including after attach(). */
SEXP am_scope_locals(SEXP env, SEXP symbols) {
    if (TYPEOF(env) != ENVSXP || TYPEOF(symbols) != VECSXP)
        Rf_error("invalid scope lookup");
    R_xlen_t n = XLENGTH(symbols);
    SEXP out = R_NilValue;
    for (; env != R_EmptyEnv && env != R_BaseEnv &&
           !R_IsPackageEnv(env) && !R_IsNamespaceEnv(env); env = R_ParentEnv(env)) {
        for (R_xlen_t i = 0; i < n; ++i) {
            if (out != R_NilValue && INTEGER(out)[i]) continue;
            SEXP key = VECTOR_ELT(symbols, i);
            if (TYPEOF(key) != SYMSXP) Rf_error("invalid scope name");
            if (!R_existsVarInFrame(env, key)) continue;
            if (out == R_NilValue) {
                out = PROTECT(Rf_allocVector(INTSXP, n));
                memset(INTEGER(out), 0, n * sizeof(int));
            }
            INTEGER(out)[i] = R_BindingIsActive(key, env) ? 2 : 1;
        }
    }
    if (out != R_NilValue) UNPROTECT(1);
    return out;
}

/* Check the entire input list before forcing even one binding. Use R's
 * duplicate test for equivalent encodings. All scoped function names
 * are ASCII, so a byte comparison is sufficient for masking. */
SEXP am_scope_masked(SEXP inputs, SEXP keys) {
    if (TYPEOF(inputs) != STRSXP || TYPEOF(keys) != STRSXP ||
        !XLENGTH(inputs) || Rf_any_duplicated(inputs, FALSE))
        Rf_error("wrap needs distinct, nonempty input names");
    int masked = 0;
    for (R_xlen_t i = 0; i < XLENGTH(inputs); ++i) {
        SEXP name = STRING_ELT(inputs, i);
        if (name == NA_STRING || !CHAR(name)[0])
            Rf_error("wrap needs distinct, nonempty input names");
        for (R_xlen_t j = 0; !masked && j < XLENGTH(keys); ++j) {
            SEXP key = STRING_ELT(keys, j);
            masked = name == key || !strcmp(CHAR(name), CHAR(key));
        }
    }
    return Rf_ScalarLogical(masked);
}

/* The caller has just resolved the same set of function names, in order.
 * A different pointer is only a miss: R handles equivalent functions,
 * missing constructors, base generics and local replacements as before. */
SEXP am_scope_matches(SEXP visible, SEXP original) {
    if (TYPEOF(visible) != VECSXP || TYPEOF(original) != VECSXP ||
        XLENGTH(visible) != XLENGTH(original)) return Rf_ScalarLogical(FALSE);
    for (R_xlen_t i = 0; i < XLENGTH(visible); ++i)
        if (VECTOR_ELT(visible, i) != VECTOR_ELT(original, i)) return Rf_ScalarLogical(FALSE);
    return Rf_ScalarLogical(TRUE);
}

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
