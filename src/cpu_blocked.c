#include "cpu_fast.h"
#include <string.h>

/* Portable double-precision fallback for R's reference BLAS. Keep a
 * rectangular tile in registers while traversing two small packed panels.
 * MC and NC must be multiples of MR and NR respectively. */
#define MR 8
#define NR 4
#define MC 128
#define NC 128
#define KC 128

/* Pack strips of adjacent rows of A and columns of B in matching order
 * along the inner dimension. The last, possibly short strip has zero padding. */
static void pack(double *restrict dst, const double *src, size_t inc, size_t ld,
                 int rows, int depth, int width) {
    for (int i = 0; i < rows; i += width) {
        int count = rows - i < width ? rows - i : width;
        if (inc == 1 && count == width) {
            for (int p = 0; p < depth; ++p) {
                memcpy(dst, src + i + p * ld, width * sizeof(double));
                dst += width;
            }
            continue;
        }
        for (int p = 0; p < depth; ++p) {
            const double *x = src + i * inc + p * ld;
            for (int t = 0; t < count; ++t) dst[t] = x[t * inc];
            for (int t = count; t < width; ++t) dst[t] = 0;
            dst += width;
        }
    }
}

/* Carry partial sums into the next panel. Every element accumulates in
 * the original inner-dimension order, even across a panel boundary. */
static void tile(double *restrict dst, size_t ld, const double *a, const double *b,
                 int nr, int nc, int k, int update) {
    double c[NR][MR] = { { 0 } };
    if (update)
        for (int j = 0; j < nc; ++j)
            for (int i = 0; i < nr; ++i) c[j][i] = dst[i + j * ld];
    for (int p = 0; p < k; ++p) {
        for (int j = 0; j < NR; ++j)
            for (int i = 0; i < MR; ++i)
                c[j][i] += a[i] * b[j];
        a += MR;
        b += NR;
    }
    for (int j = 0; j < nc; ++j)
        for (int i = 0; i < nr; ++i) dst[i + j * ld] = c[j][i];
}

static int span(size_t n, int block) { return n < (size_t) block ? (int) n : block; }

/* For a Gram matrix visit only tiles intersecting the upper triangle.
 * The existing Gram representation supplies the symmetric lower half. */
static void product(const double *a, const double *b, double *out,
                    size_t m, size_t n, size_t k, int ta, int tb, int gram) {
    size_t ai = ta ? k : 1, ap = ta ? 1 : m;
    size_t bj = tb ? 1 : k, bp = tb ? n : 1;
    int left = ((span(m, MC) + MR - 1) / MR) * MR;
    int right = ((span(n, NC) + NR - 1) / NR) * NR;
    int depth_limit = span(k, KC);
    /* One transient allocation, at most 256 KiB independent of the input. */
    double *pa = (double *) R_alloc((left + right) * depth_limit, sizeof(double));
    double *pb = pa + left * depth_limit;
    for (size_t col = 0; col < n; col += NC) {
        int cols = span(n - col, NC);
        size_t end = gram ? col + cols : m;
        for (size_t p = 0; p < k; p += KC) {
            int depth = span(k - p, KC);
            pack(pb, b + col * bj + p * bp, bj, bp, cols, depth, NR);
            for (size_t row = 0; row < end; row += MC) {
                int rows = span(end - row, MC);
                pack(pa, a + row * ai + p * ap, ai, ap, rows, depth, MR);
                for (int j = 0; j < cols; j += NR) {
                    int nc = span(cols - j, NR);
                    for (int i = 0; i < rows; i += MR) {
                        if (gram && row + i >= col + j + nc) break;
                        tile(out + row + i + (col + j) * m, m, pa + i * depth, pb + j * depth,
                             span(rows - i, MR), nc, depth, p != 0);
                    }
                }
                R_CheckUserInterrupt();
            }
        }
    }
}

int am_blocked_product(SEXP state, SEXP x, SEXP y, double *out,
                       int m, int n, int k, int ta, int tb, int gram) {
    /* At small sizes packing dominates. Defer special-value propagation
     * (including zero times a missing value) to the linked BLAS. */
    if (m < 32 || n < 32 || k < 32 || !am_reference_blas(state) ||
        !Rf_asLogical(am_all_finite(x)) ||
        (x != y && !Rf_asLogical(am_all_finite(y)))) return 0;
    product(REAL_RO(x), REAL_RO(y), out, m, n, k, ta, tb, gram);
    return 1;
}
