#include "cpu_fast.h"
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

/* Panel widths are compile-time constants at each call site. Keep them
 * visible to the vectorizer even when several widths share a worker. */
#if defined(__GNUC__) || defined(__clang__)
#define AM_FIXED_WIDTH static inline __attribute__((always_inline))
#else
#define AM_FIXED_WIDTH static inline
#endif

#if defined(__APPLE__) && defined(__aarch64__) && defined(__ARM_NEON)
# define AM_SCATTER_WIDTH 16
#else
# define AM_SCATTER_WIDTH 8
#endif

#if defined(__SSE2__) || AM_SCATTER_WIDTH == 16
/* Align rows of a packed panel to a cache line. The extra doubles
 * cover any starting offset in the first line of the allocation. */
static double *aligned_panel(size_t n, size_t line_bytes) {
    double *p = (double *) R_alloc(n + line_bytes / sizeof(double) - 1, sizeof(double));
    return p + (-(uintptr_t)p & (line_bytes - 1)) / sizeof(double);
}
#endif

/* A CSC slice points into borrowed R arguments or call-local R_alloc
 * workspace. Dense results are allocated once in column-major order. */
typedef struct {
    const int *p, *i;
    const double *x;
} csc;

static csc compressed(const am_view *v) {
    return (csc) {INTEGER(v->p), INTEGER(v->i), REAL_RO(v->data)};
}

/* The view has already checked both ends of the full pointer array.
 * Check the two offsets again at an internal worker boundary before
 * using them to walk the row indices. This function never calls R. */
static int valid_columns(csc a, int nr, int nc, int first, int end) {
    int lo = a.p[first], hi = a.p[end];
    if (lo < 0 || hi < lo || hi > a.p[nc]) return 0;
    int bad = 0;
    for (int j = first; j < end; ++j) bad |= a.p[j] > a.p[j+1];
    for (int j = lo; j < hi; ++j) bad |= (unsigned)a.i[j] >= (unsigned)nr;
    return !bad;
}

int am_valid_csc(const am_view *v) {
    if (v->p == R_NilValue) return 1;
    csc a = {INTEGER(v->p), INTEGER(v->i), NULL};
    return valid_columns(a, v->nr, v->nc, 0, v->nc);
}

static csc transpose(csc a, int m, int n) {
    int nnz = a.p[n];
    int *p = (int *) R_alloc((size_t) m + 1, sizeof(int));
    int *i = (int *) R_alloc(nnz, sizeof(int));
    double *x = (double *) R_alloc(nnz, sizeof(double));
    memset(p, 0, ((size_t) m + 1) * sizeof(int));
    for (int j = 0; j < nnz; ++j) ++p[a.i[j]+1];
    for (int j = 0; j < m; ++j) p[j+1] += p[j];
    for (int j = 0; j < n; ++j) {
        for (int k = a.p[j]; k < a.p[j+1]; ++k) {
            int at = p[a.i[k]]++;
            i[at] = j;
            x[at] = a.x[k];
        }
    }
    /* The insertion points now contain the ends of the columns. */
    for (int j = m; j > 0; --j) p[j] = p[j-1];
    p[0] = 0;
    return (csc) {p, i, x};
}

static int low_bit(uint64_t bits) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(bits);
#else
    int k = 0;
    while (!(bits & 1)) { bits >>= 1; ++k; }
    return k;
#endif
}

/* When the output does not fit in the fixed workspace, count its
 * structural nonzeros first. The numeric pass can then write directly
 * into the two final R vectors, without a flops-sized staging array. */
static int count_rows(csc a, csc b, int n, uint64_t *bits, int words, int upper) {
    int nnz = 0;
    for (int j = 0; j < n; ++j) {
        for (int l = b.p[j]; l < b.p[j+1]; ++l) {
            int col = b.i[l];
            for (int z = a.p[col]; z < a.p[col+1]; ++z) {
                int row = a.i[z];
                if (upper && row > j) break;
                bits[row >> 6] |= UINT64_C(1) << (row & 63);
            }
        }
        for (int w = 0; w < words; ++w) {
#if defined(__GNUC__) || defined(__clang__)
            nnz += __builtin_popcountll(bits[w]);
#else
            for (uint64_t word = bits[w]; word; word &= word - 1) ++nnz;
#endif
            bits[w] = 0;
        }
    }
    return nnz;
}

/* Accumulate one column at a time. Enumerating its occupied rows in bit
 * order emits canonical CSC directly, including explicit zero products.
 * Bound both the scratch allocation and the cost of scanning empty words.
 * Wide, very tall or high-fill cases use Matrix's general algorithm. */
static SEXP csc_product(SEXP state, SEXP x, const am_view *left, const am_view *right,
                        int kind, int self, SEXP dim, SEXP names) {
    int m = INTEGER(dim)[0], n = INTEGER(dim)[1];
    int k = kind == 1 ? left->nr : left->nc;
    if (m > 16384 || k > 1000000 || n > 1000000 ||
        XLENGTH(left->data) > 4000000 || XLENGTH(right->data) > 4000000)
        return R_NilValue;
    csc a = compressed(left), b = compressed(right);
    if (kind == 1) a = transpose(a, left->nr, left->nc);
    if (kind == 2) b = transpose(b, right->nr, right->nc);

    size_t work = 0;
    for (int l = 0; l < b.p[n]; ++l) {
        int col = b.i[l];
        work += a.p[col+1] - a.p[col];
        if (work > 4000000) return R_NilValue;
    }
    int words = (m + 63) / 64;
    if ((size_t) words * n > 4 * (work + n + 1)) return R_NilValue;

    /* For small problems the entire accumulator and output fit on stack. */
    double small_acc[256], small_x[256];
    int small_i[256];
    uint64_t bits[256] = {0};
    R_xlen_t size = (R_xlen_t)m * n;
    size_t capacity = work < (size_t)size ? work : (size_t)size;
    /* Match .amatrix_cpu_product: only binary cross-products above
     * half structural fill become dense. Count stored zeros as entries.
     * When dense, accumulate directly in the one final allocation. */
    /* An ordinary Matrix product keeps compressed storage, including
     * explicit zeros. Self-products store only the upper triangle. */
    int upper = x == R_NilValue && self;
    int can_fill = x != R_NilValue && kind && !self && 2 * capacity > (size_t)size;
    int nnz = (can_fill || capacity > 256) ? count_rows(a, b, n, bits, words, upper) : 0;
    int dense = can_fill && 2 * nnz > size;
    double *acc = m <= 256 || dense ? small_acc : (double *) R_alloc(m, sizeof(double));
    int *rows = small_i;
    double *values = small_x;
    SEXP is = R_NilValue, xs = R_NilValue;
    PROTECT_INDEX is_slot, xs_slot;
    PROTECT_WITH_INDEX(is, &is_slot);
    PROTECT_WITH_INDEX(xs, &xs_slot);
    if (dense) {
        REPROTECT(xs = am_cpu_alloc(state, size), xs_slot);
        acc = REAL(xs);
        memset(acc, 0, (size_t)size * sizeof(double));
    } else if (capacity > 256) {
        REPROTECT(is = Rf_allocVector(INTSXP, nnz), is_slot);
        REPROTECT(xs = Rf_allocVector(REALSXP, nnz), xs_slot);
        rows = INTEGER(is);
        values = REAL(xs);
    }
    SEXP ps = PROTECT(dense ? R_NilValue : Rf_allocVector(INTSXP, (R_xlen_t) n + 1));
    int *p = dense ? NULL : INTEGER(ps);
    int used = 0;
    if (p) p[0] = 0;
    for (int j = 0; j < n; ++j) {
        for (int l = b.p[j]; l < b.p[j+1]; ++l) {
            int col = b.i[l];
            double scale = b.x[l];
            for (int z = a.p[col]; z < a.p[col+1]; ++z) {
                int row = a.i[z];
                if (upper && row > j) break;
                uint64_t mask = UINT64_C(1) << (row & 63);
                uint64_t old = bits[row >> 6];
                double product = a.x[z] * scale;
                acc[row] = (old & mask) ? acc[row] + product : product;
                bits[row >> 6] = old | mask;
            }
        }
        if (dense) {
            memset(bits, 0, (size_t)words * sizeof(uint64_t));
            acc += m;
            continue;
        }
        for (int w = 0; w < words; ++w) {
            uint64_t word = bits[w];
            while (word) {
                int row = 64 * w + low_bit(word);
                rows[used] = row;
                values[used++] = acc[row];
                word &= word - 1;
            }
            bits[w] = 0;
        }
        p[j+1] = used;
    }
    if (!dense && capacity <= 256) {
        REPROTECT(is = Rf_allocVector(INTSXP, used), is_slot);
        REPROTECT(xs = Rf_allocVector(REALSXP, used), xs_slot);
        if (used) {
            memcpy(INTEGER(is), rows, (size_t) used * sizeof(int));
            memcpy(REAL(xs), values, (size_t) used * sizeof(double));
        }
    }
    SEXP ans = upper ? am_matrix_result(state, xs, dim, names, is, ps, 1, R_NilValue)
                     : am_cpu_wrap(state, x, xs, dim, names, is, ps);
    UNPROTECT(3);
    return ans;
}

enum { DOT_WORKERS = 4 };

/* A panel owns a disjoint set of result columns. For the reversed
 * cross-products, write the transposed result directly. The sparse
 * traversal and the order of each sum are independent of worker count. */
typedef struct {
    csc a;
    const double *b;
    double *out, *scratch;
    int m, k, n, kind, flip, first, count, workers, pitch;
    int invalid[DOT_WORKERS]; /* only set by packed_dots */
} product;

/* With a short dense operand, keep each output column in registers for
 * the entire sparse dot product. The caller supplies a constant height. */
AM_FIXED_WIDTH void short_dense(double *restrict out, const double *b, csc a,
                                int first, int end, int rows) {
    for (int j = first; j < end; ++j) {
        double acc[16] = {0};
        for (int z = a.p[j]; z < a.p[j+1]; ++z) {
            const double *col = b + (R_xlen_t)rows * a.i[z];
            for (int i = 0; i < rows; ++i) acc[i] += col[i] * a.x[z];
        }
        memcpy(out, acc, rows * sizeof(double));
        out += rows;
    }
}

static void dense_by_sparse(void *context, size_t part) {
    const product *p = context;
    const int m = p->m;
    const int first = p->first + part * p->count / p->workers;
    const int end = p->first + (part + 1) * p->count / p->workers;
    double *restrict out = p->out + (R_xlen_t)first * m;
#define SHORT_CASE(h) case h: short_dense(out, p->b, p->a, first, end, h); return
    switch (m) {
        SHORT_CASE(2);  SHORT_CASE(3);  SHORT_CASE(4);  SHORT_CASE(5);
        SHORT_CASE(6);  SHORT_CASE(7);  SHORT_CASE(8);  SHORT_CASE(9);
        SHORT_CASE(10); SHORT_CASE(11); SHORT_CASE(12); SHORT_CASE(13);
        SHORT_CASE(14); SHORT_CASE(15); SHORT_CASE(16);
    }
#undef SHORT_CASE
    for (int j = first; j < end; ++j) {
        memset(out, 0, (size_t)m * sizeof(double));
        for (int z = p->a.p[j]; z < p->a.p[j+1]; ++z) {
            const double *col = p->b + (R_xlen_t)m * p->a.i[z];
            double scale = p->a.x[z];
            for (int i = 0; i < m; ++i) out[i] += col[i] * scale;
        }
        out += m;
    }
}

static inline void store_panel_row(const product *p, int i, int j, int width, const double *row) {
    if (p->flip) memcpy(p->out + (R_xlen_t)i * p->n + j, row, width * sizeof(double));
    else if (width == 8)
        for (int c = 0; c < 8; ++c) p->out[(R_xlen_t)(j+c) * p->m + i] = row[c];
    else for (int c = 0; c < width; ++c) p->out[(R_xlen_t)(j+c) * p->m + i] = row[c];
}

/* Pack the dense operand of A' B once for a narrow result. Disjoint
 * ranges of columns of A can then read the same packed rows. For wider
 * results each worker packs its own panel instead. */
static inline void pack_rhs(const product *p, double *panel, int first, int width, int pitch) {
    int l = 0;
#if AM_SCATTER_WIDTH == 16
    /* Transpose adjacent rows with contiguous loads and stores. For
     * long right sides, four doubles fit 2048 rows in 64 KiB. */
    if (width == pitch && ((pitch == 8 && p->k <= 1024) ||
                          (p->n >= 128 && p->k <= 2048 && (pitch == 4 || pitch == 8)))) {
        for (; l + 1 < p->k; l += 2) {
            for (int c = 0; c < pitch; c += 2) {
                const double *a = p->b + (R_xlen_t)(first+c)*p->k + l;
                float64x2_t u = vld1q_f64(a), v = vld1q_f64(a + p->k);
                vst1q_f64(panel + pitch*l + c, vzip1q_f64(u, v));
                vst1q_f64(panel + pitch*(l+1) + c, vzip2q_f64(u, v));
            }
        }
    }
#endif
    for (; l < p->k; ++l)
        for (int c = 0; c < pitch; ++c)
            panel[pitch*l+c] = c < width ? p->b[(R_xlen_t)(first+c)*p->k+l] : 0;
}

AM_FIXED_WIDTH void accumulate_row(csc a, const double *panel, int i, int pitch, double *row) {
    for (int z = a.p[i]; z < a.p[i+1]; ++z) {
        const double *rhs = panel + pitch * a.i[z];
        const double scale = a.x[z];
        for (int c = 0; c < pitch; ++c) row[c] += scale * rhs[c];
    }
}

AM_FIXED_WIDTH void dot_panel(const product *p, const double *panel, int j, int width,
                              int pitch, int first, int end) {
    const csc a = p->a;
    int i = first;
#if AM_SCATTER_WIDTH == 16
    /* Adjacent rows give a contiguous pair of output doubles per column.
     * Interleave after the dots, preserving each row's order of additions.
     * Partial panels, reversed results and the last odd row use the tail. */
    if (p->n >= 32 && !p->flip && width == pitch) {
        for (; i+1 < end; i += 2) {
            double u[8] = {0}, v[8] = {0};
            accumulate_row(a, panel, i, pitch, u);
            accumulate_row(a, panel, i+1, pitch, v);
            for (int c = 0; c < pitch; c += 2) {
                float64x2_t x = vld1q_f64(u+c), y = vld1q_f64(v+c);
                double *out = p->out + (R_xlen_t)(j+c)*p->m + i;
                vst1q_f64(out, vzip1q_f64(x, y));
                vst1q_f64(out + p->m, vzip2q_f64(x, y));
            }
        }
    }
#endif
    for (; i < end; ++i) {
        double row[8] = {0};
        accumulate_row(a, panel, i, pitch, row);
        store_panel_row(p, i, j, width, row);
    }
}

static void packed_dots(void *context, size_t part) {
    product *p = context;
    const int first = p->first + part * p->count / p->workers;
    const int end = p->first + (part + 1) * p->count / p->workers;
    if (!valid_columns(p->a, p->k, p->m, first, end)) {
        p->invalid[part] = 1;
        return;
    }
    if (p->n == 2) dot_panel(p, p->scratch, 0, 2, 2, first, end);
    else if (p->n <= 4) dot_panel(p, p->scratch, 0, p->n, 4, first, end);
    else dot_panel(p, p->scratch, 0, p->n, 8, first, end);
}

static void sparse_dots(void *context, size_t part) {
    const product *p = context;
    int first = p->first + part * p->count / p->workers;
    int end = p->first + (part + 1) * p->count / p->workers;
    csc a = p->a;
    const int cols = p->n;
    for (int j = 0; j < cols; ++j) {
        const double *rhs = p->b + (R_xlen_t)j*p->k;
        for (int i = first; i < end; ++i) {
            double acc = 0;
            for (int z = a.p[i]; z < a.p[i+1]; ++z) acc += a.x[z] * rhs[a.i[z]];
            if (p->flip) p->out[(R_xlen_t)i * cols + j] = acc;
            else p->out[(R_xlen_t)j * p->m + i] = acc;
        }
    }
}

/* One RHS cannot amortize a separate validation pass. Check each run
 * before gathering or scattering. Unsigned subtraction rejects negative
 * indices and indices below the worker's first row in the same test. */
static inline int valid_run(const int *row, unsigned first, unsigned size) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t base = vdupq_n_u32(first);
    uint32x4_t a = vsubq_u32(vreinterpretq_u32_s32(vld1q_s32(row)), base);
    uint32x4_t b = vsubq_u32(vreinterpretq_u32_s32(vld1q_s32(row+4)), base);
    return vmaxvq_u32(vmaxq_u32(a, b)) < size;
#elif defined(__SSE2__)
    const __m128i base = _mm_set1_epi32((int)first);
    const __m128i limit = _mm_set1_epi32((int)size - 1);
    __m128i a = _mm_sub_epi32(_mm_loadu_si128((const __m128i *)row), base);
    __m128i b = _mm_sub_epi32(_mm_loadu_si128((const __m128i *)(row+4)), base);
    __m128i bad = _mm_or_si128(_mm_cmpgt_epi32(a, limit), _mm_cmpgt_epi32(b, limit));
    return !_mm_movemask_ps(_mm_castsi128_ps(_mm_or_si128(bad, _mm_or_si128(a,b))));
#else
    int bad = 0;
    for (int i = 0; i < 8; ++i) bad |= (unsigned)row[i] - first >= size;
    return !bad;
#endif
}

static inline int scatter_run(double *restrict out, csc a, double scale, int k, int end,
                              unsigned first, unsigned size) {
    for (; k <= end - 8; k += 8) {
        if (!valid_run(a.i+k, first, size)) return 0;
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 8
#endif
        for (int h = 0; h < 8; ++h) out[a.i[k+h]] += scale * a.x[k+h];
    }
    for (; k < end; ++k) {
        if ((unsigned)a.i[k] - first >= size) return 0;
        out[a.i[k]] += scale * a.x[k];
    }
    return 1;
}

typedef struct {
    csc a;
    const double *b;
    double *out;
    int m, n, workers, dot;
    int ok[4];
} vector_product;

static inline int lower_row(const int *row, int lo, int hi, int target) {
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (row[mid] < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/* Each dot product belongs to one worker. For A b, partition the
 * sorted rows of each CSC column instead. Every worker visits columns
 * in order and validates its own range before writing to it. */
static void vector_slice(void *context, size_t part) {
    vector_product *v = context;
    const csc a = v->a;
    const int length = v->dot ? v->n : v->m;
    const int first = part * length / v->workers, end = (part+1) * length / v->workers;
    const int nnz = a.p[v->n];
    double *restrict out = v->out;
    if (v->dot) {
        for (int j = first; j < end; ++j) {
            int z = a.p[j], last = a.p[j+1];
            if ((unsigned)z > (unsigned)last || (unsigned)last > (unsigned)nnz) return;
            double acc = 0;
            for (; z <= last - 8; z += 8) {
                if (!valid_run(a.i+z, 0, v->m)) return;
#if defined(__SSE2__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 8
#pragma GCC unroll 8
#endif
                for (int h = 0; h < 8; ++h) acc += a.x[z+h] * v->b[a.i[z+h]];
            }
            for (; z < last; ++z) {
                if ((unsigned)a.i[z] >= (unsigned)v->m) return;
                acc += a.x[z] * v->b[a.i[z]];
            }
            out[j] = acc;
        }
    } else {
        memset(out + first, 0, (size_t)(end-first) * sizeof(double));
        for (int j = 0; j < v->n; ++j) {
            int lo = a.p[j], hi = a.p[j+1];
            if ((unsigned)lo > (unsigned)hi || (unsigned)hi > (unsigned)nnz) return;
            if (first) lo = lower_row(a.i, lo, hi, first);
            if (end < v->m) hi = lower_row(a.i, a.p[j], hi, end);
            if (!scatter_run(out, a, v->b[j], lo, hi, first, end-first)) return;
        }
    }
    v->ok[part] = 1;
}

static int sparse_vector(double *out, const am_view *s, const am_view *d, int dot) {
    vector_product v = {compressed(s), REAL_RO(d->data), out, s->nr, s->nc, 1, dot, {0}};
    int nnz = v.a.p[v.n];
    if (dot && nnz >= 131072 && v.n >= 32) v.workers = am_cpu_workers(4);
    if (!dot && nnz >= 524288 && nnz / v.n >= 768)
        v.workers = am_cpu_workers(2);
    if (v.workers == 1) vector_slice(&v, 0);
    else am_cpu_for(v.workers, &v, vector_slice);
    for (int i = 0; i < v.workers; ++i) if (!v.ok[i]) return 0;
    return 1;
}

/* Scatter each sparse value to a contiguous row of the working panel.
 * Use narrow panels so several workers can each keep a small panel
 * hot. Wider products can amortize traversal over a full cache line. */
AM_FIXED_WIDTH void scatter_panel(const product *p, double *restrict panel,
                                  int j, int width, int pitch) {
    const csc a = p->a;
    const int m = p->m, n = p->n, k = p->k;
    memset(panel, 0, (size_t)m * pitch * sizeof(double));
    for (int l = 0; l < k; ++l) {
        if (a.p[l] == a.p[l+1]) continue;
        double rhs[AM_SCATTER_WIDTH] = {0};
        if (p->kind == 2) memcpy(rhs, p->b + (R_xlen_t)l*n+j, width * sizeof(double));
        else if (width == pitch)
            for (int c = 0; c < pitch; ++c) rhs[c] = p->b[(R_xlen_t)(j+c)*k+l];
        else for (int c = 0; c < width; ++c) rhs[c] = p->b[(R_xlen_t)(j+c)*k+l];
        for (int z = a.p[l]; z < a.p[l+1]; ++z) {
            double *row = panel + pitch * a.i[z];
            const double scale = a.x[z];
            for (int c = 0; c < pitch; ++c) row[c] += scale * rhs[c];
        }
    }
    for (int i = 0; i < m; ++i) store_panel_row(p, i, j, width, panel + pitch*i);
}

static void sparse_panels(void *context, size_t part) {
    const product *p = context;
    const int m = p->m, k = p->k, n = p->n;
    const int first = p->first + part * p->count / p->workers;
    const int end = p->first + (part + 1) * p->count / p->workers;
    const int pitch = p->pitch;
    double *panel = p->scratch + part * pitch * (p->kind == 1 ? k : m);
    for (int block = first; block < end; ++block) {
        const int j = pitch * block;
        const int width = n - j < pitch ? n - j : pitch;
        if (p->kind == 1) {
            pack_rhs(p, panel, j, width, pitch);
#if AM_SCATTER_WIDTH == 16
            if (pitch == 4) dot_panel(p, panel, j, width, 4, 0, m);
            else
#endif
                dot_panel(p, panel, j, width, 8, 0, m);
        } else if (pitch == 2) scatter_panel(p, panel, j, width, 2);
        else if (pitch == 4) scatter_panel(p, panel, j, width, 4);
#if AM_SCATTER_WIDTH == 16
        else if (pitch == 16) scatter_panel(p, panel, j, width, 16);
#endif
        else scatter_panel(p, panel, j, width, 8);
    }
}

static void run_blocks(product *p, int count, int batch, void (*work)(void *, size_t)) {
    for (int i = 0; i < count; ) {
        if (i) R_CheckUserInterrupt();
        p->first = i;
        p->count = count - i < batch ? count - i : batch;
        if (p->count < p->workers) p->workers = p->count;
        if (p->workers == 1) work(p, 0);
        else am_cpu_for(p->workers, p, work);
        i += p->count;
    }
}

#if AM_SCATTER_WIDTH == 16
/* When most rows or columns are empty, filling and reading a full panel
 * costs more than traversing the entries. Expand just the column indices
 * once (at most 4096 ints). Two output columns share each index lookup.
 * Visit stored zeros too, and keep the CSC order even on the odd tail. */
typedef struct {
    const product *p;
    const int *cols;
    int nnz;
} column_pairs;

static void sparse_pairs(void *context, size_t part) {
    const column_pairs *pairs = context;
    const product *p = pairs->p;
    const int *cols = pairs->cols;
    const int nnz = pairs->nnz;
    const int m = p->m, k = p->k, n = p->n;
    const csc a = p->a;
    const int count = (n + 1) / 2;
    const int first = 2 * (count * part / p->workers);
    const int end = 2 * (count * (part + 1) / p->workers);
    double *restrict out = p->out + (size_t)m * first;
    const double *b = p->b + (size_t)k * first;
    for (int j = first; j < end; j += 2) {
        if (j + 1 == n) {
            memset(out, 0, (size_t)m * sizeof(double));
            for (int z = 0; z < nnz; ++z) out[a.i[z]] += a.x[z] * b[cols[z]];
            break;
        }
        memset(out, 0, 2 * (size_t)m * sizeof(double));
        for (int z = 0; z < nnz; ++z) {
            const int row = a.i[z], col = cols[z];
            out[row]     += a.x[z] * b[col];
            out[row + m] += a.x[z] * b[col + k];
        }
        out += 2*m;
        b += 2*k;
    }
}

/* A bounded transpose pays off for a wide right side with a few
 * nonzeros per row. Return the packed width, or zero to scatter.
 * Check the dimension limits before scaling any of the counts. */
static int row_dot_width(int m, int k, int n, int nnz, double work) {
    if (m < 64 || m > 4096 || k < 64 || k > 2048 || n < 32 ||
        nnz < k || work < 32768) return 0;
    /* A tall left operand may still have several entries per column.
     * The packed right side fits in 64 KiB. Amortize the longer row
     * index over more columns when some result rows will be empty. */
    if (nnz <= m) return k <= 1024 && 2*k <= m && n >= 128 &&
                          3*nnz >= 2*m && work >= 65536 ? 8 : 0;
    if (m > 2048) return 0;
    if (k <= 1024) return nnz <= 24*m && nnz <= 32*k ? 8 : 0;
    if (n < 128 || work < 262144) return 0;
    /* Short outputs benefit from longer dots. With two large operands,
     * halve the width to keep each right-hand panel within 64 KiB. */
    if (m <= 512 && nnz <= 4*k && nnz <= 96*m) return 8;
    if (m > 1024 && nnz >= 4*k && nnz <= 16*k && nnz <= 24*m) return 4;
    return 0;
}
#endif

static void mixed_product(product *p, int dense_left) {
    const int m = p->m, n = p->n, k = p->k;
    const csc a = p->a;
    const int nnz = a.p[p->kind == 1 ? m : dense_left ? n : k];
    const double work = (double)nnz * (dense_left ? m : n);
    if (p->kind == 1 && n <= 7) {
        if (nnz >= 131072 && m >= 32) p->workers = am_cpu_workers(4);
        run_blocks(p, m, 65536, sparse_dots);
        return;
    }
    if (dense_left) {
        if (work >= 262144 && n >= 4) p->workers = am_cpu_workers(4);
        run_blocks(p, n, m <= 8 ? 32768 : 1024, dense_by_sparse);
        return;
    }
    int j = 0, batch = 32, pitch = 8;
#if AM_SCATTER_WIDTH == 16
    int width = p->kind == 0 ? row_dot_width(m, k, n, nnz, work) : 0;
    /* A single worker can share indices through the full bounded range.
     * At a million products or more, use the wider parallel panels. */
    if (!width && p->kind == 0 && n >= 16 && n <= 1024 && m >= 64 && m <= 4096 &&
        k >= 64 && k <= 4096 && (nnz <= m || nnz < k) &&
        nnz <= 4*m && nnz <= 8*k) {
        if (!nnz) {
            memset(p->out, 0, (size_t)m * n * sizeof(double));
            return;
        }
        int workers = work < 262144 ? 1 : am_cpu_workers(4);
        if (work < 1048576 || (workers == 1 && nnz <= m)) {
            int *cols = (int *)R_alloc(nnz, sizeof(int));
            for (int l = 0; l < k; ++l)
                for (int z = a.p[l]; z < a.p[l+1]; ++z) cols[z] = l;
            column_pairs pairs = {p, cols, nnz};
            p->workers = workers;
            if (workers == 1) sparse_pairs(&pairs, 0);
            else am_cpu_for(workers, &pairs, sparse_pairs);
            return;
        }
    }
    /* The transpose visits columns in order, preserving the original
     * sequence of additions in every row. */
    if (width) {
        p->a = transpose(a, m, k);
        p->kind = 1;
        pitch = width;
        /* Independent packed columns can share the transpose even when
         * there is too little work to amortize parallel scatter. */
        if (work >= 131072 && work < 1048576) p->workers = am_cpu_workers(4);
        /* At most 32768 entries x 1024 columns between interrupt checks. */
        batch = 128;
    }
#endif
    const int rows = p->kind == 1 ? k : m;
    if ((n >= 4 || (p->kind != 1 && n >= 2 && nnz >= 65536)) && rows <= 32768) {
        if (p->kind != 1 && nnz >= 65536)
            pitch = n == 2 ? 2 : n <= 24 ? 4 : 8;
#if AM_SCATTER_WIDTH == 16
        /* tcrossprod already stores the dense lanes contiguously.
         * Use a full line when at least eight panels fit across the
         * result and each worker needs at most 64 KiB of scratch. */
        if (p->kind == 2 && n >= 128 && m <= 512 && work >= 131072)
            pitch = 16;
#endif
        p->pitch = pitch;
        const int blocks = n / pitch + (n % pitch != 0);
        if ((work >= 1048576 || (pitch < 8 && p->kind != 1)) && blocks > 1)
            p->workers = am_cpu_workers(blocks < 6 ? blocks : 6);
        double small[8 * 128];
        size_t need = (size_t)rows * pitch * p->workers;
#if AM_SCATTER_WIDTH == 16
        if (pitch == 16) p->scratch = aligned_panel(need, 128);
        else
#endif
            p->scratch = need <= 8 * 128 ? small : (double *)R_alloc(need, sizeof(double));
        run_blocks(p, blocks, batch, sparse_panels);
        return;
    }
    const R_xlen_t stride = p->flip ? n : 1;
    for (; j < n; ++j) {
        if (j && !(j % 256)) R_CheckUserInterrupt();
        double *restrict out = p->out + (p->flip ? j : (R_xlen_t)j*m);
        if (p->kind == 1) {
            const double *b = p->b + (R_xlen_t)j*k;
            for (int i = 0; i < m; ++i) {
                double sum = 0;
                for (int z = a.p[i]; z < a.p[i+1]; ++z) sum += a.x[z] * b[a.i[z]];
                out[i*stride] = sum;
            }
        } else {
            if (!p->flip) memset(out, 0, (size_t)m * sizeof(double));
            else for (int i = 0; i < m; ++i) out[i*stride] = 0;
            for (int l = 0; l < k; ++l) {
                const double scale = p->kind == 2 ? p->b[(R_xlen_t)l*n+j] : p->b[(R_xlen_t)j*k+l];
                for (int z = a.p[l]; z < a.p[l+1]; ++z) out[a.i[z]*stride] += a.x[z] * scale;
            }
        }
    }
}

SEXP am_sparse_product(SEXP state, SEXP x, const am_view *a, const am_view *b,
                       int kind, int self, SEXP dim, SEXP names) {
    int m = INTEGER(dim)[0], n = INTEGER(dim)[1];
    const int rhs = a->p == R_NilValue;
    const int vector = rhs ? m == 1 : b->p == R_NilValue && n == 1;
    if (a->p != R_NilValue && b->p != R_NilValue) {
        if (!am_valid_csc(a) || ((a->p != b->p || a->i != b->i || a->nr != b->nr) &&
                                 !am_valid_csc(b))) return R_NilValue;
        return csc_product(state, x, a, b, kind, self, dim, names);
    }
    const am_view *sparse = rhs ? b : a;
    int width = rhs ? m : n;
    int packed = kind == 1 && width >= 2 && width <= 8 &&
                 a->nr > 0 && a->nr <= 32768 &&
                 XLENGTH(sparse->i) >= 65536;
    if (!vector && !packed && !am_valid_csc(sparse)) return R_NilValue;
    SEXP data = PROTECT(am_cpu_alloc(state, (R_xlen_t) m * n));
    if (vector) {
        const int dot = kind == 1 || (rhs && !kind);
        if (!sparse_vector(REAL(data), rhs ? b : a, rhs ? a : b, dot)) {
            UNPROTECT(1);
            return R_NilValue;
        }
    } else if (m && n) {
        int flip = rhs && kind;
        int k = kind == 1 ? a->nr : a->nc;
        product p = {compressed(rhs ? b : a), REAL_RO(rhs ? a->data : b->data),
                     REAL(data), NULL, flip ? n : m, k, flip ? m : n,
                     kind, flip, 0, 0, 1, 0, {0}};
        if (!k) memset(p.out, 0, (size_t)m * n * sizeof(double));
        else if (packed) {
            int pitch = width == 2 ? 2 : width <= 4 ? 4 : 8;
#if defined(__SSE2__)
            p.scratch = aligned_panel((size_t)k * pitch, 64);
#else
            p.scratch = (double *)R_alloc((size_t)k * pitch, sizeof(double));
#endif
            pack_rhs(&p, p.scratch, 0, width, pitch);
            p.workers = am_cpu_workers(DOT_WORKERS);
            run_blocks(&p, p.m, 65536, packed_dots);
            for (int t = 0; t < DOT_WORKERS; ++t) {
                if (p.invalid[t]) {
                    UNPROTECT(1);
                    return R_NilValue;
                }
            }
        } else mixed_product(&p, rhs && !kind);
    }
    SEXP ans = am_cpu_wrap(state, x, data, dim, names, R_NilValue, R_NilValue);
    UNPROTECT(1);
    return ans;
}
