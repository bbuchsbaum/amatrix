#define USE_FC_LEN_T
#include "cpu_fast.h"

#if defined(__APPLE__) && defined(__aarch64__)
#include <R_ext/BLAS.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Split by row so each dot product stays on one worker. The product
 * dispatcher skips short, uneven stripes where the tail dominates. */
#define PARTS 3
static pid_t owner;

void am_gemv_init(void) {
    owner = getpid();
}

struct stripes {
    const double *a, *x;
    double *y;
    size_t rows, cols;
};

static void multiply_rows(void *arg, size_t part) {
    const struct stripes *s = arg;
    const size_t ld = s->rows;
    const size_t rows = ld - ld % 64;
    const size_t first = (rows * part / PARTS) & ~(size_t)15;
    const size_t end = (rows * (part + 1) / PARTS) & ~(size_t)15;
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
    if (owner != getpid() || getenv("_R_CHECK_LIMIT_CORES_") ||
        getenv("VECLIB_MAXIMUM_THREADS") || getenv("OMP_NUM_THREADS")) return 0;
    /* Resolve ALTREP inputs on the R thread. Workers never enter R or
     * BLAS, and dispatch_apply_f joins all of them before returning. */
    struct stripes work = {REAL_RO(data), REAL_RO(rhs), out, m, k};
    dispatch_apply_f(PARTS, DISPATCH_APPLY_AUTO, &work, multiply_rows);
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
