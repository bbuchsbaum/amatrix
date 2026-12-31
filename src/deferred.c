#include <R.h>
#include <Rinternals.h>
#include <R_ext/Altrep.h>
#include <R_ext/Rdynload.h>
#include <string.h>

/* Matrix requires an x slot of the correct length even while a backend
 * owns all values. Keep the existing NaN sentinel semantics, but allocate
 * no backing vector until a caller actually requests a data pointer.
 * The class has no device state and never performs a download. */
static R_altrep_class_t placeholder;

/* A backend may supply an independently owned ALTREP result. An explicit
 * host materialization or device release must finish the transfer even if
 * the caller never indexes the returned vector. Report a first read only. */
SEXP am_force_host(SEXP data) {
    if (TYPEOF(data) != REALSXP) Rf_error("invalid resident host vector");
    if (DATAPTR_OR_NULL(data) != NULL) return Rf_ScalarLogical(FALSE);
    (void) REAL(data);
    return Rf_ScalarLogical(TRUE);
}

SEXP am_deferred_placeholder(SEXP length) {
    if (TYPEOF(length) != REALSXP || XLENGTH(length) != 1)
        Rf_error("invalid deferred length");
    double n = REAL_ELT(length, 0);
    if (!R_FINITE(n) || n < 0 || n > R_XLEN_T_MAX || n != (double) (R_xlen_t) n)
        Rf_error("invalid deferred length");
    /* Keep our own immutable scalar even when deserializing external data. */
    SEXP size = PROTECT(Rf_ScalarReal(n));
    SEXP ans = R_new_altrep(placeholder, size, R_NilValue);
    UNPROTECT(1);
    return ans;
}

static R_xlen_t placeholder_length(SEXP x) {
    return (R_xlen_t) REAL_ELT(R_altrep_data1(x), 0);
}

static double placeholder_element(SEXP x, R_xlen_t i) {
    SEXP data = R_altrep_data2(x);
    return data == R_NilValue ? R_NaN : REAL_ELT(data, i);
}

static R_xlen_t placeholder_region(SEXP x, R_xlen_t i, R_xlen_t n, double *buf) {
    R_xlen_t len = placeholder_length(x);
    if (i < 0 || i >= len || n <= 0) return 0;
    if (n > len - i) n = len - i;
    SEXP data = R_altrep_data2(x);
    if (data == R_NilValue) {
        for (R_xlen_t j = 0; j < n; ++j) buf[j] = R_NaN;
    } else {
        memcpy(buf, REAL(data) + i, (size_t) n * sizeof(double));
    }
    return n;
}

static void *placeholder_pointer(SEXP x, Rboolean writable) {
    SEXP data = R_altrep_data2(x);
    if (data == R_NilValue) {
        R_xlen_t n = placeholder_length(x);
        data = PROTECT(Rf_allocVector(REALSXP, n));
        placeholder_region(x, 0, n, REAL(data));
        R_set_altrep_data2(x, data);
        UNPROTECT(1);
    }
    return REAL(data);
}

static const void *placeholder_pointer_or_null(SEXP x) {
    SEXP data = R_altrep_data2(x);
    return data == R_NilValue ? NULL : REAL(data);
}

/* After a writable pointer has escaped use ordinary serialization, since
 * the caller may have edited the sentinel like any other double vector. */
static SEXP placeholder_state(SEXP x) {
    return R_altrep_data2(x) == R_NilValue ? R_altrep_data1(x) : NULL;
}

static SEXP placeholder_restore(SEXP cls, SEXP state) {
    return am_deferred_placeholder(state);
}

void am_deferred_init(DllInfo *dll) {
    placeholder = R_make_altreal_class("deferred_placeholder", "amatrix", dll);
    R_set_altrep_Length_method(placeholder, placeholder_length);
    R_set_altreal_Elt_method(placeholder, placeholder_element);
    R_set_altreal_Get_region_method(placeholder, placeholder_region);
    R_set_altvec_Dataptr_method(placeholder, placeholder_pointer);
    R_set_altvec_Dataptr_or_null_method(placeholder, placeholder_pointer_or_null);
    R_set_altrep_Serialized_state_method(placeholder, placeholder_state);
    R_set_altrep_Unserialize_method(placeholder, placeholder_restore);
}
