#include "cpu_fast.h"
#include <R_ext/Altrep.h>
#include <R_ext/Rdynload.h>
#include <string.h>

/* Recycle R-owned storage after the last reference to a result disappears.
 * The ALTREP vector, not the matrix, owns the token: keeping just x@x alive
 * must keep its storage out of the pool. Each kernel overwrites every entry
 * before returning a vector. No operands or computed values are looked up. */
#define SLOTS 64
#define MIB 1048576
enum { COUNT, BYTES, LIMIT, REUSES, NEXT, FIELDS };
static R_altrep_class_t reusable;
static SEXP opt_capacity;

static double capacity(void) {
    SEXP value = Rf_GetOption1(opt_capacity);
    if (value == R_NilValue) {
#if (defined(__APPLE__) && defined(__aarch64__)) || \
    ((defined(__linux__) || defined(_WIN64)) && defined(__x86_64__))
        return 64 * MIB;
#else
        return 0;
#endif
    }
    if ((TYPEOF(value) != REALSXP && TYPEOF(value) != INTSXP) || XLENGTH(value) != 1)
        return 0;
    double mb = Rf_asReal(value);
    if (!R_FINITE(mb) || mb <= 0) return 0;
    return (mb < 64 ? mb : 64) * MIB;
}

/* One private store per namespace. A token retains the store until its
 * finalizer runs, even across unloading or reloading the package. */
SEXP am_buffer_pool(void) {
    SEXP counters = PROTECT(Rf_allocVector(REALSXP, FIELDS));
    memset(REAL(counters), 0, FIELDS * sizeof(double));
    REAL(counters)[LIMIT] = capacity();
    SEXP slots = PROTECT(Rf_allocVector(VECSXP, SLOTS));
    SEXP pool = R_MakeExternalPtr(NULL, counters, slots);
    UNPROTECT(2);
    return pool;
}

static int valid_pool(SEXP pool) {
    return TYPEOF(pool) == EXTPTRSXP &&
           TYPEOF(R_ExternalPtrTag(pool)) == REALSXP &&
           XLENGTH(R_ExternalPtrTag(pool)) == FIELDS &&
           TYPEOF(R_ExternalPtrProtected(pool)) == VECSXP &&
           XLENGTH(R_ExternalPtrProtected(pool)) == SLOTS;
}

static void remove_slot(SEXP slots, double *stats, int i) {
    stats[BYTES] -= (double) XLENGTH(VECTOR_ELT(slots, i)) * sizeof(double);
    int last = (int) --stats[COUNT];
    if (i != last) SET_VECTOR_ELT(slots, i, VECTOR_ELT(slots, last));
    SET_VECTOR_ELT(slots, last, R_NilValue);
}

static void recycle(SEXP token) {
    SEXP pool = R_ExternalPtrTag(token), data = R_ExternalPtrProtected(token);
    if (TYPEOF(data) != REALSXP || !valid_pool(pool)) return;
    double *stats = REAL(R_ExternalPtrTag(pool));
    double bytes = (double) XLENGTH(data) * sizeof(double);
    if (bytes <= stats[LIMIT]) {
        SEXP slots = R_ExternalPtrProtected(pool);
        /* The old workload can occupy every slot without filling the
         * byte budget. Rotate replacements so a new shape can take over.
         * Use only idle storage and allocate nothing in the finalizer. */
        while (stats[COUNT] && (stats[COUNT] >= SLOTS || stats[BYTES] + bytes > stats[LIMIT])) {
            int pos = (int) stats[NEXT];
            if (pos >= (int) stats[COUNT]) pos = 0;
            remove_slot(slots, stats, pos);
            stats[NEXT] = pos + 1;
        }
        SET_VECTOR_ELT(slots, (int) stats[COUNT], data);
        stats[COUNT]++;
        stats[BYTES] += bytes;
    }
    R_SetExternalPtrProtected(token, R_NilValue);
}

static void trim(SEXP slots, double *stats, double bytes) {
    while (stats[COUNT] && stats[BYTES] > bytes) remove_slot(slots, stats, 0);
}

SEXP am_buffer_stats(SEXP pool, SEXP clear) {
    if (!valid_pool(pool)) Rf_error("invalid amatrix buffer pool");
    double *stats = REAL(R_ExternalPtrTag(pool));
    stats[LIMIT] = capacity();
    trim(R_ExternalPtrProtected(pool), stats, Rf_asLogical(clear) == TRUE ? 0 : stats[LIMIT]);
    return Rf_duplicate(R_ExternalPtrTag(pool));
}

SEXP am_buffer_acquire(SEXP pool, R_xlen_t n, int *reused) {
    if (reused) *reused = 0;
    if (!valid_pool(pool)) return Rf_allocVector(REALSXP, n);
    SEXP slots = R_ExternalPtrProtected(pool);
    double *stats = REAL(R_ExternalPtrTag(pool));
    double bytes = (double) n * sizeof(double);
    stats[LIMIT] = capacity();
    trim(slots, stats, stats[LIMIT]);
    if (bytes > stats[LIMIT]) return Rf_allocVector(REALSXP, n);

    SEXP data = R_NilValue;
    for (int i = (int) stats[COUNT] - 1; i >= 0; --i) {
        if (XLENGTH(VECTOR_ELT(slots, i)) == n) {
            data = PROTECT(VECTOR_ELT(slots, i));
            remove_slot(slots, stats, i);
            stats[REUSES]++;
            if (reused) *reused = 1;
            break;
        }
    }
    if (data == R_NilValue) {
        trim(slots, stats, stats[LIMIT] - bytes);
        data = PROTECT(Rf_allocVector(REALSXP, n));
    }
    SEXP token = PROTECT(R_MakeExternalPtr(NULL, pool, data));
    R_RegisterCFinalizerEx(token, recycle, FALSE);
    SEXP result = R_new_altrep(reusable, token, R_NilValue);
    UNPROTECT(2);
    return result;
}

static inline SEXP storage(SEXP x) {
    return R_ExternalPtrProtected(R_altrep_data1(x));
}

static R_xlen_t buffer_length(SEXP x) { return XLENGTH(storage(x)); }
static void *buffer_pointer(SEXP x, Rboolean writable) { return REAL(storage(x)); }
static const void *buffer_peek(SEXP x) { return REAL(storage(x)); }
static double buffer_element(SEXP x, R_xlen_t i) { return REAL(storage(x))[i]; }

static R_xlen_t buffer_region(SEXP x, R_xlen_t i, R_xlen_t n, double *out) {
    R_xlen_t length = buffer_length(x);
    if (i < 0 || i >= length || n <= 0) return 0;
    if (n > length - i) n = length - i;
    memcpy(out, REAL(storage(x)) + i, (size_t) n * sizeof(double));
    return n;
}

void am_buffer_init(DllInfo *dll) {
    opt_capacity = Rf_install("amatrix.cpu_workspace_mb");
    reusable = R_make_altreal_class("cpu_buffer", "amatrix", dll);
    R_set_altrep_Length_method(reusable, buffer_length);
    R_set_altreal_Elt_method(reusable, buffer_element);
    R_set_altreal_Get_region_method(reusable, buffer_region);
    R_set_altvec_Dataptr_method(reusable, buffer_pointer);
    R_set_altvec_Dataptr_or_null_method(reusable, buffer_peek);
}
