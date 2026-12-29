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
    const size_t first = (rows * part / s->parts) & ~(size_t)15;
    const size_t end = (rows * (part + 1) / s->parts) & ~(size_t)15;
    size_t m = end - first, k = 0;
    const double *restrict a = s->a + first, *restrict x = s->x;
    double *restrict y = s->y + first;
    memset(y, 0, m * sizeof(double));
    for (; k + 8 <= s->cols; k += 8) {
        const double *t = a + k * ld;
        double x0 = x[k], x1 = x[k+1], x2 = x[k+2], x3 = x[k+3];
        double x4 = x[k+4], x5 = x[k+5], x6 = x[k+6], x7 = x[k+7];
        for (size_t i = 0; i < m; ++i)
            y[i] = y[i] + x0*t[i] + x1*t[i+ld] + x2*t[i+2*ld] + x3*t[i+3*ld]
                        + x4*t[i+4*ld] + x5*t[i+5*ld] + x6*t[i+6*ld] + x7*t[i+7*ld];
    }
    for (; k < s->cols; ++k)
        for (size_t i = 0; i < m; ++i) y[i] += x[k] * a[i+k*ld];
}

int am_parallel_gemv(SEXP data, SEXP rhs, double *out, size_t m, size_t k) {
    int parts = am_cpu_workers(5);
    /* Three stripes pay for dispatch only on the larger products. */
    if (parts < 3 || (parts == 3 && m * k < 2048 * 2048)) return 0;
    /* Resolve ALTREP inputs on the R thread. Workers never enter R or
     * BLAS, and dispatch_apply_f joins all of them before returning. */
    struct stripes work = {REAL_RO(data), REAL_RO(rhs), out, m, k, (size_t)parts};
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
#endif
