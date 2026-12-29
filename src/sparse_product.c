#include "cpu_fast.h"
#include <stdint.h>
#include <string.h>

/* A CSC slice points into borrowed R arguments or call-local R_alloc
 * workspace. Dense results are allocated once in column-major order. */
typedef struct {
    const int *p, *i;
    const double *x;
} csc;

static csc compressed(const am_view *v) {
    return (csc) {INTEGER(v->p), INTEGER(v->i), REAL_RO(v->data)};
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
static int count_rows(csc a, csc b, int n, uint64_t *bits, int words) {
    int nnz = 0;
    for (int j = 0; j < n; ++j) {
        for (int l = b.p[j]; l < b.p[j+1]; ++l) {
            int col = b.i[l];
            for (int z = a.p[col]; z < a.p[col+1]; ++z) {
                int row = a.i[z];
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
                        int kind, SEXP dim, SEXP names) {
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
    double *acc = m <= 256 ? small_acc : (double *) R_alloc(m, sizeof(double));
    size_t capacity = work < (size_t) m * n ? work : (size_t) m * n;
    int *rows = small_i;
    double *values = small_x;
    SEXP is, xs;
    if (capacity > 256) {
        int nnz = count_rows(a, b, n, bits, words);
        is = PROTECT(Rf_allocVector(INTSXP, nnz));
        xs = PROTECT(Rf_allocVector(REALSXP, nnz));
        rows = INTEGER(is);
        values = REAL(xs);
    }
    SEXP ps = PROTECT(Rf_allocVector(INTSXP, (R_xlen_t) n + 1));
    int *p = INTEGER(ps);
    int used = 0;
    p[0] = 0;
    for (int j = 0; j < n; ++j) {
        for (int l = b.p[j]; l < b.p[j+1]; ++l) {
            int col = b.i[l];
            double scale = b.x[l];
            for (int z = a.p[col]; z < a.p[col+1]; ++z) {
                int row = a.i[z];
                uint64_t mask = UINT64_C(1) << (row & 63);
                uint64_t old = bits[row >> 6];
                double product = a.x[z] * scale;
                acc[row] = (old & mask) ? acc[row] + product : product;
                bits[row >> 6] = old | mask;
            }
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
    if (capacity <= 256) {
        is = PROTECT(Rf_allocVector(INTSXP, used));
        xs = PROTECT(Rf_allocVector(REALSXP, used));
        if (used) {
            memcpy(INTEGER(is), rows, (size_t) used * sizeof(int));
            memcpy(REAL(xs), values, (size_t) used * sizeof(double));
        }
    }
    SEXP ans = am_cpu_wrap(state, x, xs, dim, names, is, ps);
    UNPROTECT(3);
    return ans;
}

/* A panel owns a disjoint set of result columns. For the reversed
 * cross-products, write the transposed result directly. The sparse
 * traversal and the order of each sum are independent of worker count. */
typedef struct {
    csc a;
    const double *b;
    double *out, *scratch;
    int m, k, n, kind, flip, first, count, workers;
} product;

/* With a short dense operand, keep each output column in registers for
 * the entire sparse dot product. The caller supplies a constant height. */
static inline void short_dense(double *restrict out, const double *b, csc a,
                               int first, int end, int rows) {
    for (int j = first; j < end; ++j) {
        double acc[4] = {0};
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
    if (m == 2) { short_dense(out, p->b, p->a, first, end, 2); return; }
    if (m == 3) { short_dense(out, p->b, p->a, first, end, 3); return; }
    if (m == 4) { short_dense(out, p->b, p->a, first, end, 4); return; }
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

static inline void store8(const product *p, int i, int j, int width, const double *row) {
    if (p->flip) memcpy(p->out + (R_xlen_t)i * p->n + j, row, width * sizeof(double));
    else if (width == 8)
        for (int c = 0; c < 8; ++c) p->out[(R_xlen_t)(j+c) * p->m + i] = row[c];
    else for (int c = 0; c < width; ++c) p->out[(R_xlen_t)(j+c) * p->m + i] = row[c];
}

static void sparse_dots(void *context, size_t part) {
    const product *p = context;
    int first = p->first + part * p->count / p->workers;
    int end = p->first + (part + 1) * p->count / p->workers;
    csc a = p->a;
    const int cols = p->kind ? p->n : 1;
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

/* A single RHS cannot amortize a separate pass over the indices. Check
 * offsets before each column and indices before each scatter, retaining
 * the original order of additions to rows shared by different columns. */
static inline int sparse_vector(double *restrict out, csc a, const double *b,
                                unsigned m, int n, R_xlen_t stride, int check) {
    memset(out, 0, (size_t) m * sizeof(double));
    int k = 0, nnz = a.p[n];
    for (int j = 0; j < n; ++j) {
        int end = a.p[j+1];
        if (check && (end < k || end > nnz)) return 0;
        double scale = b[j*stride];
        for (; k <= end - 8; k += 8) {
            /* Validate and scale a contiguous run before touching out.
             * Keep scatter updates in order, including on repeated rows. */
            int bad = 0;
            double values[8];
            for (int h = 0; h < 8; ++h) {
                if (check) bad |= (unsigned) a.i[k+h] >= m;
                values[h] = scale * a.x[k+h];
            }
            if (bad) return 0;
            for (int h = 0; h < 8; ++h) out[a.i[k+h]] += values[h];
        }
        for (; k < end; ++k) {
            if (check && (unsigned) a.i[k] >= m) return 0;
            out[a.i[k]] += scale * a.x[k];
        }
    }
    return 1;
}

/* With few dense columns, distribute independent columns before packing
 * panels pays off. Transposed results use private scratch while scattering
 * to prevent adjacent output columns from sharing cache lines. */
static void narrow_columns(void *context, size_t part) {
    const product *p = context;
    csc a = p->a;
    const int m = p->m, n = p->n, k = p->k;
    const int first = part * n / p->workers;
    const int end = (part + 1) * n / p->workers;
    for (int j = first; j < end; ++j) {
        double *restrict out = p->flip ? p->scratch + part*m : p->out + (R_xlen_t)j*m;
        const double *b = p->b + (p->kind == 2 ? j : (R_xlen_t)j*k);
        sparse_vector(out, a, b, m, k, p->kind == 2 ? n : 1, 0);
        if (p->flip) for (int i = 0; i < m; ++i) p->out[(R_xlen_t)i*n+j] = out[i];
    }
}

/* For A' B pack eight columns of B, then gather each sparse column into
 * eight accumulators. For A B and A B' scatter into a panel of the result.
 * Each sparse value and index serves all eight right hand sides. */
static void sparse_panels(void *context, size_t part) {
    const product *p = context;
    const int m = p->m, k = p->k, n = p->n;
    const int first = p->first + part * p->count / p->workers;
    const int end = p->first + (part + 1) * p->count / p->workers;
    csc a = p->a;
    double *restrict panel = p->scratch + part * 8 * (p->kind == 1 ? k : m);
    for (int block = first; block < end; ++block) {
        const int j = 8 * block;
        const int width = n - j < 8 ? n - j : 8;
        if (p->kind == 1) {
            for (int l = 0; l < k; ++l)
                for (int c = 0; c < 8; ++c)
                    panel[8*l+c] = c < width ? p->b[(R_xlen_t)(j+c)*k+l] : 0;
            for (int i = 0; i < m; ++i) {
                double row[8] = {0};
                for (int z = a.p[i]; z < a.p[i+1]; ++z) {
                    const double *rhs = panel + 8 * a.i[z];
                    const double scale = a.x[z];
                    for (int c = 0; c < 8; ++c) row[c] += scale * rhs[c];
                }
                store8(p, i, j, width, row);
            }
        } else {
            memset(panel, 0, (size_t)m * 8 * sizeof(double));
            for (int l = 0; l < k; ++l) {
                if (a.p[l] == a.p[l+1]) continue;
                double rhs[8] = {0};
                if (p->kind == 2) memcpy(rhs, p->b + (R_xlen_t)l*n+j, width * sizeof(double));
                else if (width == 8) for (int c = 0; c < 8; ++c) rhs[c] = p->b[(R_xlen_t)(j+c)*k+l];
                else for (int c = 0; c < width; ++c) rhs[c] = p->b[(R_xlen_t)(j+c)*k+l];
                for (int z = a.p[l]; z < a.p[l+1]; ++z) {
                    double *row = panel + 8 * a.i[z];
                    const double scale = a.x[z];
                    for (int c = 0; c < 8; ++c) row[c] += scale * rhs[c];
                }
            }
            for (int i = 0; i < m; ++i) store8(p, i, j, width, panel + 8*i);
        }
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

static void mixed_product(product *p, int dense_left) {
    const int m = p->m, n = p->n, k = p->k;
    const csc a = p->a;
    const int nnz = a.p[p->kind == 1 ? m : dense_left ? n : k];
    const double work = (double)nnz * (dense_left ? m : n);
    if ((p->kind == 1 && n <= 7) || (dense_left && m == 1)) {
        const int dots = dense_left ? n : m;
        if (nnz >= 131072 && dots >= 32) p->workers = am_cpu_workers(4);
        run_blocks(p, dots, 65536, sparse_dots);
        return;
    }
    if (dense_left) {
        if (work >= 262144 && n >= 4) p->workers = am_cpu_workers(4);
        run_blocks(p, n, m <= 8 ? 32768 : 1024, dense_by_sparse);
        return;
    }
    if (p->kind != 1 && n >= 2 && n < 12 && m <= 32768 && nnz >= 65536) {
        p->workers = am_cpu_workers(n < 6 ? n : 6);
        if (p->flip) p->scratch = (double *)R_alloc((size_t)m * p->workers, sizeof(double));
        if (p->workers == 1) narrow_columns(p, 0);
        else am_cpu_for(p->workers, p, narrow_columns);
        return;
    }

    int j = 0;
    const int rows = p->kind == 1 ? k : m;
    if (n >= 4 && rows <= 32768) {
        const int blocks = n / 8 + (n % 8 != 0);
        if (work >= 1048576 && blocks > 1)
            p->workers = am_cpu_workers(blocks < 6 ? blocks : 6);
        double small[8 * 128];
        size_t need = (size_t)rows * 8 * p->workers;
        p->scratch = need <= 8 * 128 ? small : (double *)R_alloc(need, sizeof(double));
        run_blocks(p, blocks, 32, sparse_panels);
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
                       int kind, SEXP dim, SEXP names) {
    int m = INTEGER(dim)[0], n = INTEGER(dim)[1];
    int vector = (!kind || kind == 2) && b->p == R_NilValue && n == 1;
    int reversed = kind == 2 && a->p == R_NilValue && m == 1;
    if (!vector && !am_valid_csc(a)) return R_NilValue;
    if (!reversed && (a->p != b->p || a->i != b->i || a->nr != b->nr) &&
        !am_valid_csc(b)) return R_NilValue;
    if (a->p != R_NilValue && b->p != R_NilValue)
        return csc_product(state, x, a, b, kind, dim, names);
    SEXP data = PROTECT(am_cpu_alloc(state, (R_xlen_t) m * n));
    if (vector || reversed) {
        const am_view *s = reversed ? b : a;
        if (!sparse_vector(REAL(data), compressed(s), REAL_RO(reversed ? a->data : b->data),
                           s->nr, s->nc, 1, 1)) {
            UNPROTECT(1);
            return R_NilValue;
        }
    } else if (m && n) {
        int rhs = a->p == R_NilValue;
        int flip = rhs && kind;
        int k = kind == 1 ? a->nr : a->nc;
        product p = {compressed(rhs ? b : a), REAL_RO(rhs ? a->data : b->data),
                     REAL(data), NULL, flip ? n : m, k, flip ? m : n,
                     kind, flip, 0, 0, 1};
        if (!k) memset(p.out, 0, (size_t)m * n * sizeof(double));
        else mixed_product(&p, rhs && !kind);
    }
    SEXP ans = am_cpu_wrap(state, x, data, dim, names, R_NilValue, R_NilValue);
    UNPROTECT(1);
    return ans;
}
