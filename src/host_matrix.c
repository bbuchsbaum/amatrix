#include "cpu_fast.h"
#include <R_ext/Altrep.h>
#include <R_ext/Rdynload.h>
#include <string.h>

/* A base matrix and a Matrix @x slot have different attributes. Share only
 * the already materialized values, including the lifetime of any CPU buffer.
 * Never hand a writable pointer to the source to a base-matrix consumer. */
static R_altrep_class_t host_matrix;

static SEXP values(SEXP x) {
    SEXP copy = R_altrep_data2(x);
    return copy == R_NilValue ? R_altrep_data1(x) : copy;
}

static R_xlen_t matrix_length(SEXP x) { return XLENGTH(values(x)); }
static double matrix_element(SEXP x, R_xlen_t i) { return REAL_ELT(values(x), i); }
static const void *matrix_peek(SEXP x) { return DATAPTR_OR_NULL(values(x)); }

static R_xlen_t matrix_region(SEXP x, R_xlen_t i, R_xlen_t n, double *out) {
    R_xlen_t len = matrix_length(x);
    if (i < 0 || i >= len || n <= 0) return 0;
    return REAL_GET_REGION(values(x), i, n < len - i ? n : len - i, out);
}

static SEXP copy_values(SEXP data) {
    R_xlen_t len = XLENGTH(data);
    SEXP copy = PROTECT(Rf_allocVector(REALSXP, len));
    if (len) memcpy(REAL(copy), DATAPTR_RO(data), (size_t) len * sizeof(double));
    UNPROTECT(1);
    return copy;
}

/* The default duplication path can request a writable pointer to the
 * source just to copy it. Keep that view intact. R's DuplicateEX handles
 * attributes separately, including dimnames and user metadata. */
static SEXP matrix_duplicate(SEXP x, Rboolean deep) {
    if (!deep && R_altrep_data2(x) == R_NilValue)
        return R_new_altrep(host_matrix, R_altrep_data1(x), R_NilValue);
    return copy_values(values(x));
}

static void *matrix_pointer(SEXP x, Rboolean writable) {
    SEXP copy = R_altrep_data2(x);
    if (copy != R_NilValue) return REAL(copy);
    SEXP data = R_altrep_data1(x);
    if (!writable) return (void *) DATAPTR_RO(data);
    copy = PROTECT(copy_values(data));
    R_set_altrep_data2(x, copy);
    R_set_altrep_data1(x, R_NilValue);
    UNPROTECT(1);
    return REAL(copy);
}

/* dim == NULL strips the dimensions for a new @x slot. For foreign
 * ALTREPs the input may itself be a lazy view into mutable storage.
 * Snapshot those inputs, as as.double() did before wrapping. */
static SEXP host_view(SEXP data, SEXP dim) {
    R_xlen_t len = XLENGTH(data);
    SEXP out;
    int wrapped = ALTREP(data) && R_altrep_inherits(data, host_matrix);
    /* A previously returned writable pointer can still refer to a private
     * copy. Keep that copy private even when the caller rewraps the data. */
    if (len < 2048 || (wrapped && R_altrep_data2(data) != R_NilValue) ||
        (dim == R_NilValue && ALTREP(data) && !wrapped)) {
        out = PROTECT(dim == R_NilValue ? Rf_allocVector(REALSXP, len) :
                      Rf_allocMatrix(REALSXP, INTEGER(dim)[0], INTEGER(dim)[1]));
        if (len) memcpy(REAL(out), DATAPTR_RO(data), (size_t) len * sizeof(double));
    } else {
        /* Finish a pending download or Gram expansion during as.matrix().
         * Rewrapping a base matrix must not build a chain of proxies. */
        if (wrapped) data = R_altrep_data1(data);
        (void) DATAPTR_RO(data);
        out = PROTECT(R_new_altrep(host_matrix, data, R_NilValue));
        if (dim != R_NilValue) Rf_setAttrib(out, R_DimSymbol, dim);
    }
    UNPROTECT(1);
    return out;
}

SEXP am_host_vector(SEXP data) {
    if (TYPEOF(data) != REALSXP || !Rf_isMatrix(data) || Rf_isObject(data))
        Rf_error("expected a plain double matrix");
    return host_view(data, R_NilValue);
}

SEXP am_host_matrix(SEXP data, SEXP dim, SEXP names) {
    if (TYPEOF(data) != REALSXP || TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2 ||
        INTEGER(dim)[0] < 0 || INTEGER(dim)[1] < 0 ||
        (double) INTEGER(dim)[0] * INTEGER(dim)[1] != XLENGTH(data) ||
        TYPEOF(names) != VECSXP || XLENGTH(names) != 2)
        Rf_error("invalid dense matrix storage");
    SEXP out = PROTECT(host_view(data, dim));
    if (VECTOR_ELT(names, 0) != R_NilValue || VECTOR_ELT(names, 1) != R_NilValue ||
        Rf_getAttrib(names, R_NamesSymbol) != R_NilValue)
        Rf_setAttrib(out, R_DimNamesSymbol, names);
    UNPROTECT(1);
    return out;
}

void am_host_matrix_init(DllInfo *dll) {
    host_matrix = R_make_altreal_class("host_matrix", "amatrix", dll);
    R_set_altrep_Length_method(host_matrix, matrix_length);
    R_set_altrep_Duplicate_method(host_matrix, matrix_duplicate);
    R_set_altreal_Elt_method(host_matrix, matrix_element);
    R_set_altreal_Get_region_method(host_matrix, matrix_region);
    R_set_altvec_Dataptr_method(host_matrix, matrix_pointer);
    R_set_altvec_Dataptr_or_null_method(host_matrix, matrix_peek);
}
