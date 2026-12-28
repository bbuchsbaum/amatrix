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

static void dense_sparse(double *restrict out, const double *a, csc b, int m, int n) {
    for (int j = 0; j < n; ++j) {
        if (j && !(j % 256)) R_CheckUserInterrupt();
        memset(out, 0, (size_t) m * sizeof(double));
        for (int z = b.p[j]; z < b.p[j+1]; ++z) {
            const double *col = a + (R_xlen_t) m * b.i[z];
            double scale = b.x[z];
            for (int i = 0; i < m; ++i) out[i] += col[i] * scale;
        }
        out += m;
    }
}

/* For multiple dense columns, accumulate adjacent RHS values together
 * so each sparse index is read once per panel, not once per column. */
static void sparse_dense(double *restrict out, csc a, const double *b, int m, int k, int n) {
    int j = 0;
    if (n >= 8 && m <= 32768) {
        double small[8 * 128];
        double *panel = m <= 128 ? small : (double *) R_alloc((size_t) m * 8, sizeof(double));
        for (; j <= n - 8; j += 8) {
            if (j && !(j % 256)) R_CheckUserInterrupt();
            memset(panel, 0, (size_t) m * 8 * sizeof(double));
            for (int l = 0; l < k; ++l) {
                if (a.p[l] == a.p[l+1]) continue;
                double rhs[8];
                for (int c = 0; c < 8; ++c) rhs[c] = b[(R_xlen_t) c * k + l];
                for (int z = a.p[l]; z < a.p[l+1]; ++z) {
                    double *row = panel + 8 * a.i[z];
                    double scale = a.x[z];
                    for (int c = 0; c < 8; ++c) row[c] += scale * rhs[c];
                }
            }
            for (int i = 0; i < m; ++i)
                for (int c = 0; c < 8; ++c) out[(R_xlen_t) c * m + i] = panel[8 * i + c];
            b += (R_xlen_t) 8 * k;
            out += (R_xlen_t) 8 * m;
        }
    }
    for (; j < n; ++j) {
        if (j && !(j % 256)) R_CheckUserInterrupt();
        memset(out, 0, (size_t) m * sizeof(double));
        for (int l = 0; l < k; ++l)
            for (int z = a.p[l]; z < a.p[l+1]; ++z)
                out[a.i[z]] += a.x[z] * b[l];
        b += k;
        out += m;
    }
}

/* A single RHS cannot amortize a separate pass over the indices. Check
 * offsets before each column and indices before each scatter, retaining
 * the original order of additions to rows shared by different columns. */
static int sparse_vector(double *restrict out, csc a, const double *b, unsigned m, int n) {
    memset(out, 0, (size_t) m * sizeof(double));
    int k = 0, nnz = a.p[n];
    for (int j = 0; j < n; ++j) {
        int end = a.p[j+1];
        if (end < k || end > nnz) return 0;
        double scale = b[j];
        for (; k <= end - 8; k += 8) {
            /* Validate and scale a contiguous run before touching out.
             * Keep scatter updates in order, including on repeated rows. */
            int bad = 0;
            double values[8];
            for (int h = 0; h < 8; ++h) {
                bad |= (unsigned) a.i[k+h] >= m;
                values[h] = scale * a.x[k+h];
            }
            if (bad) return 0;
            for (int h = 0; h < 8; ++h) out[a.i[k+h]] += values[h];
        }
        for (; k < end; ++k) {
            if ((unsigned) a.i[k] >= m) return 0;
            out[a.i[k]] += scale * a.x[k];
        }
    }
    return 1;
}

SEXP am_sparse_product(SEXP state, SEXP x, const am_view *a, const am_view *b,
                       int kind, SEXP dim, SEXP names) {
    int vector = b->p == R_NilValue && b->nc == 1;
    if (!vector && !am_valid_csc(a)) return R_NilValue;
    if ((a->p != b->p || a->i != b->i || a->nr != b->nr) && !am_valid_csc(b))
        return R_NilValue;
    if (a->p != R_NilValue && b->p != R_NilValue)
        return csc_product(state, x, a, b, kind, dim, names);
    int m = a->nr, n = b->nc;
    SEXP data = PROTECT(am_cpu_alloc(state, (R_xlen_t) m * n));
    if (vector) {
        if (!sparse_vector(REAL(data), compressed(a), REAL_RO(b->data), m, a->nc)) {
            UNPROTECT(1);
            return R_NilValue;
        }
    } else if (m && n) {
        if (a->p == R_NilValue)
            dense_sparse(REAL(data), REAL_RO(a->data), compressed(b), m, n);
        else
            sparse_dense(REAL(data), compressed(a), REAL_RO(b->data), m, a->nc, n);
    }
    SEXP ans = am_cpu_wrap(state, x, data, dim, names, R_NilValue, R_NilValue);
    UNPROTECT(1);
    return ans;
}
