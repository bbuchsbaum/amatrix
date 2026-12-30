#define USE_FC_LEN_T
#include "cpu_fast.h"
#include <math.h>
#include <string.h>

/* R's reference GEMV has a serial dependency on every addition in a
 * transposed dot product. Interleave independent outputs instead of
 * reassociating partial sums. For a row vector on the left use the same
 * kernel on the other operand with the opposite transpose flag. */
int am_reference_gemv(SEXP matrix, SEXP vector, double *out, int m, int k, int transpose) {
    const double *a = REAL_RO(matrix), *x = REAL_RO(vector);
    if (transpose) {
        int j = 0;
        for (; j <= m - 8; j += 8) {
            const double *p = a + (size_t) j * k, *q = p + k, *r = q + k, *s = r + k;
            const double *t = s + k, *u = t + k, *v = u + k, *w = v + k;
            double y0 = 0, y1 = 0, y2 = 0, y3 = 0, y4 = 0, y5 = 0, y6 = 0, y7 = 0;
            for (int h = 0; h < k; ++h) {
                double b = x[h];
                y0 += p[h]*b; y1 += q[h]*b; y2 += r[h]*b; y3 += s[h]*b;
                y4 += t[h]*b; y5 += u[h]*b; y6 += v[h]*b; y7 += w[h]*b;
            }
            out[j] = y0; out[j+1] = y1; out[j+2] = y2; out[j+3] = y3;
            out[j+4] = y4; out[j+5] = y5; out[j+6] = y6; out[j+7] = y7;
        }
        for (; j < m; ++j) {
            const double *p = a + (size_t) j * k;
            double sum = 0;
            for (int h = 0; h < k; ++h) sum += p[h]*x[h];
            out[j] = sum;
        }
    } else {
        memset(out, 0, (size_t) m * sizeof(double));
        int h = 0;
        for (; h <= k - 4; h += 4) {
            const double *p = a + (size_t) h * m, *q = p + m, *r = q + m, *s = r + m;
            double b0 = x[h], b1 = x[h+1], b2 = x[h+2], b3 = x[h+3];
            for (int j = 0; j < m; ++j)
                out[j] = out[j] + p[j]*b0 + q[j]*b1 + r[j]*b2 + s[j]*b3;
        }
        for (; h < k; ++h) {
            const double *p = a + (size_t) h * m;
            for (int j = 0; j < m; ++j) out[j] += p[j]*x[h];
        }
    }
    /* All terms participate, so a non-finite input always makes at least
     * one output non-finite. Let the installed BLAS resolve these cases,
     * including whether a zero multiplier skips an NA. */
    for (int j = 0; j < m; ++j) {
        if (!isfinite(out[j])) {
            memset(out, 0, (size_t) m * sizeof(double));
            return 0;
        }
    }
    return 1;
}

#if defined(__APPLE__) && defined(__aarch64__)
#include <R_ext/BLAS.h>
#include <arm_neon.h>
#include <time.h>

/* Split by row so each dot product stays on one worker. */
struct stripes {
    const double *a, *x;
    double *y;
    size_t rows, cols, parts;
};

static void multiply_rows(void *arg, size_t part) {
    const struct stripes *s = arg;
    const size_t ld = s->rows;
    const size_t rows = ld - ld % 64;
    const size_t first = (rows * part / s->parts) & ~(size_t)31;
    const size_t end = (rows * (part + 1) / s->parts) & ~(size_t)31;
    const double *restrict a = s->a, *restrict x = s->x;
    double *restrict y = s->y;
    memset(y + first, 0, (end - first) * sizeof(double));
    /* Keep 32 independent outputs in registers. A 32-column panel
     * bounds the stride through the input without changing dot order. */
    for (size_t j = 0; j < s->cols; j += 32) {
        const size_t stop = j + 32 < s->cols ? j + 32 : s->cols;
        for (size_t i = first; i < end; i += 32) {
            float64x2_t sums[16];
            for (int l = 0; l < 16; ++l) sums[l] = vld1q_f64(y + i + 2*l);
            for (size_t k = j; k < stop; ++k) {
                const double *block = a + k * ld + i;
                for (int l = 0; l < 16; ++l)
                    sums[l] = vfmaq_n_f64(sums[l], vld1q_f64(block + 2*l), x[k]);
            }
            for (int l = 0; l < 16; ++l) vst1q_f64(y + i + 2*l, sums[l]);
        }
    }
}

static int run_stripes(const double *a, const double *b, double *out, size_t m, size_t k,
                       int parts) {
    /* Workers never enter R or BLAS. dispatch_apply_f joins them all. */
    struct stripes work = {a, b, out, m, k, (size_t)parts};
    am_cpu_for(parts, &work, multiply_rows);
    /* Accelerate accumulates the final, incomplete block differently.
     * Let it compute those rows directly with the original column stride. */
    if (m % 64) {
        const int tail = (int)(m % 64), ld = (int)m, cols = (int)k, inc = 1;
        const double one = 1.0, zero = 0.0;
        size_t start = m - tail;
        F77_CALL(dgemv)("N", &tail, &cols, &one, work.a + start, &ld,
                        work.x, &inc, &zero, out + start, &inc FCONE);
    }
    for (size_t i = 0; i < m; ++i)
        if (!isfinite(out[i])) return 0; /* preserve the BLAS special-value path */
    return 1;
}

/* Around the crossover, scheduling can cost more than the multiplication.
 * Compare three pairs of real requests of the same shape on the R thread.
 * Keep no operands, repeat no computations and forget stale measurements. */
static double monotonic_seconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) return 0;
    return (double)now.tv_sec + 1e-9 * now.tv_nsec;
}

int am_parallel_gemv(SEXP data, SEXP rhs, double *out, size_t m, size_t k) {
    int parts = am_cpu_workers(6);
    if (parts < 3 || (parts == 3 && m * k < 2048 * 2048)) return 0;
    /* Resolve both inputs on the R thread before timing or dispatch. */
    const double *a = REAL_RO(data), *b = REAL_RO(rhs);
    if (m >= 2048 && k >= 2048 && m * k >= 6 * 1024 * 1024)
        return run_stripes(a, b, out, m, k, parts);

    static struct {
        size_t rows, cols;
        int workers, calls, wins;
        double blas;
    } recent;
    if (recent.rows != m || recent.cols != k || recent.workers != parts || recent.calls >= 64) {
        recent.rows = m;
        recent.cols = k;
        recent.workers = parts;
        recent.calls = recent.wins = 0;
    }
    int call = recent.calls++;
    if (call >= 6) return recent.wins >= 2 && run_stripes(a, b, out, m, k, parts);

    double start = monotonic_seconds();
    if (!(call & 1)) {
        const int rows = (int)m, cols = (int)k, inc = 1;
        const double one = 1.0, zero = 0.0;
        F77_CALL(dgemv)("N", &rows, &cols, &one, a, &rows, b, &inc, &zero, out, &inc FCONE);
        recent.blas = monotonic_seconds() - start;
    } else {
        if (!run_stripes(a, b, out, m, k, parts)) return 0;
        double elapsed = monotonic_seconds() - start;
        /* Require headroom before preferring extra workers to Accelerate. */
        if (elapsed > 0 && elapsed < 0.92 * recent.blas) ++recent.wins;
    }
    return 1;
}
#endif
