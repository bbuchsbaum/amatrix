#include "cpu_fast.h"
#include <R_ext/Altrep.h>
#include <R_ext/Rdynload.h>
#include <string.h>
#if defined(__SSE2__)
# include <emmintrin.h>
#endif

/* An ordinary dgeMatrix stores the transpose in a numeric slot. While it
 * is unread, data1 is the source vector and data2 holds its shape and
 * the shared workspace pool. A pointer request installs an independent
 * copy and drops the original data and shape.
 * No device key or reference to the enclosing matrix is required. */
static R_altrep_class_t transpose_slot;

struct transpose_work {
    const double *in;
    double *out;
    int rows, cols, workers;
};

static void copy_columns(void *arg, size_t part) {
    const struct transpose_work *w = arg;
    R_xlen_t nr = w->rows, nc = w->cols;
    R_xlen_t first = nr * part / w->workers, last = nr * (part + 1) / w->workers;
    const double *in = w->in;
    double *restrict out = w->out;
    /* Keep a strip of input rows in cache while writing output columns. */
#if defined(__SSE2__)
    R_xlen_t width = 16;
#else
    R_xlen_t width = nr < 256 ? 128 : 32;
#endif
    for (R_xlen_t jb = 0; jb < nc; jb += width) {
        R_xlen_t end = jb + width < nc ? jb + width : nc;
        R_xlen_t i = first;
#if defined(__SSE2__)
        /* Transpose pairs of doubles in registers. Read a full cache
         * line per column before following the next column stride. */
        for (; i + 7 < last; i += 8) {
            R_xlen_t j = jb;
            for (; j + 1 < end; j += 2) {
                const double *p = in + j * nr + i;
                double *q = out + i * nc + j;
                for (int r = 0; r < 8; r += 2) {
                    __m128d a = _mm_loadu_pd(p + r);
                    __m128d b = _mm_loadu_pd(p + nr + r);
                    _mm_storeu_pd(q + r * nc, _mm_unpacklo_pd(a, b));
                    _mm_storeu_pd(q + (r + 1) * nc, _mm_unpackhi_pd(a, b));
                }
            }
            if (j < end)
                for (int r = 0; r < 8; ++r)
                    out[(i + r) * nc + j] = in[j * nr + i + r];
        }
#endif
        for (; i + 1 < last; i += 2) {
            double *a = out + i * nc, *b = a + nc;
            R_xlen_t j = jb;
            /* Each input load supplies both output rows. Four adjacent
             * writes let the compiler combine stores on either ISA. */
            for (; j + 3 < end; j += 4) {
                const double *p = in + j * nr + i;
                a[j] = p[0];            b[j] = p[1];
                a[j+1] = p[nr];         b[j+1] = p[nr+1];
                a[j+2] = p[2*nr];       b[j+2] = p[2*nr+1];
                a[j+3] = p[3*nr];       b[j+3] = p[3*nr+1];
            }
            for (; j < end; ++j) {
                a[j] = in[j * nr + i];
                b[j] = in[j * nr + i + 1];
            }
        }
        if (i < last)
            for (R_xlen_t j = jb; j < end; ++j)
                out[i * nc + j] = in[j * nr + i];
    }
}

static SEXP transpose_copy(SEXP data, SEXP dim, SEXP pool) {
    R_xlen_t n = XLENGTH(data);
    SEXP copy = PROTECT(pool == R_NilValue ? Rf_allocVector(REALSXP, n) :
                        am_buffer_acquire(pool, n, NULL));
    if (n) {
        int nr = INTEGER(dim)[0], nc = INTEGER(dim)[1];
        if (nr < 1 || nc < 1 || (double) nr * nc != n)
            Rf_error("invalid dense transpose dimensions");
        const double *src = REAL_RO(data);
        double *dst = REAL(copy);
        if (nr == 1 || nc == 1) {
            memcpy(dst, src, (size_t)n * sizeof(double));
        } else {
            int workers = n >= 262144 && nr >= 128 ? am_cpu_workers(4) : 1;
#if defined(__SSE2__)
            /* A MiB of strided loads can amortize a second worker. */
            if (n >= 131072 && n < 262144 && nr >= 128) workers = am_cpu_workers(2);
#endif
            struct transpose_work work = {src, dst, nr, nc, workers};
            if (workers > 1) am_cpu_for(workers, &work, copy_columns);
            else copy_columns(&work, 0);
        }
    }
    UNPROTECT(1);
    return copy;
}

static R_xlen_t transpose_length(SEXP x) {
    return XLENGTH(R_altrep_data1(x));
}

static double transpose_element(SEXP x, R_xlen_t i) {
    SEXP info = R_altrep_data2(x);
    if (info != R_NilValue) {
        SEXP dim = VECTOR_ELT(info, 0);
        R_xlen_t nr = INTEGER(dim)[0], nc = INTEGER(dim)[1];
        i = (i % nc) * nr + i / nc;
    }
    return REAL_ELT(R_altrep_data1(x), i);
}

static void *transpose_pointer(SEXP x, Rboolean writable) {
    SEXP info = R_altrep_data2(x);
    if (info != R_NilValue) {
        SEXP data = PROTECT(transpose_copy(R_altrep_data1(x), VECTOR_ELT(info, 0),
                                           VECTOR_ELT(info, 1)));
        R_set_altrep_data1(x, data);
        R_set_altrep_data2(x, R_NilValue);
        UNPROTECT(1);
    }
    return REAL(R_altrep_data1(x));
}

static const void *transpose_peek(SEXP x) {
    return R_altrep_data2(x) == R_NilValue ? REAL(R_altrep_data1(x)) : NULL;
}

static R_xlen_t transpose_region(SEXP x, R_xlen_t i, R_xlen_t n, double *dst) {
    R_xlen_t len = transpose_length(x);
    if (i < 0 || i >= len || n <= 0) return 0;
    if (n > len - i) n = len - i;
    if (R_altrep_data2(x) == R_NilValue || n >= len / 2) {
        const double *data = transpose_pointer(x, FALSE);
        memcpy(dst, data + i, (size_t)n * sizeof(double));
    } else {
        for (R_xlen_t k = 0; k < n; ++k) dst[k] = transpose_element(x, i + k);
    }
    return n;
}

void am_transpose_init(DllInfo *dll) {
    transpose_slot = R_make_altreal_class("dense_transpose", "amatrix", dll);
    R_set_altrep_Length_method(transpose_slot, transpose_length);
    R_set_altreal_Elt_method(transpose_slot, transpose_element);
    R_set_altreal_Get_region_method(transpose_slot, transpose_region);
    R_set_altvec_Dataptr_method(transpose_slot, transpose_pointer);
    R_set_altvec_Dataptr_or_null_method(transpose_slot, transpose_peek);
}

/* Replacing Dim without moving any data changes the interpretation of
 * the vector. Only fold a transpose if both original dimensions agree. */
int am_untranspose(am_view *v) {
    SEXP x = v->data;
    if (v->p != R_NilValue || !ALTREP(x) || !R_altrep_inherits(x, transpose_slot)) return 0;
    SEXP info = R_altrep_data2(x);
    if (info == R_NilValue) return 0;
    SEXP dim = VECTOR_ELT(info, 0);
    if (INTEGER(dim)[0] != v->nc || INTEGER(dim)[1] != v->nr) return 0;
    v->data = R_altrep_data1(x);
    v->dim = dim;
    v->nr = INTEGER(dim)[0];
    v->nc = INTEGER(dim)[1];
    return 1;
}

SEXP am_transpose_data(SEXP data, SEXP dim, SEXP pool) {
    R_xlen_t n = XLENGTH(data);
    if (n < 256) return transpose_copy(data, dim, R_NilValue);
    SEXP info = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(info, 0, Rf_duplicate(dim));
    if (n >= 8192 && n <= 1048576) SET_VECTOR_ELT(info, 1, pool);
    SEXP out = R_new_altrep(transpose_slot, data, info);
    UNPROTECT(1);
    return out;
}
