#include "cpu_fast.h"
#include <math.h>
#include <string.h>

/* Column-major traversal keeps row updates contiguous. Independent column
 * accumulators hide the latency of addition without reassociating a sum. */
static void column_sums(double *restrict out, const double *x, int m, int n) {
    int j = 0;
    /* Reading two successive rows together allows the compiler to pair
     * neighboring loads and vectorize across independent columns. The
     * order of additions within each column stays unchanged. */
    for (; j <= n - 16; j += 16) {
        const double *p = x + (R_xlen_t) j * m;
        double sums[16] = {0};
        int i = 0;
        for (; i <= m - 2; i += 2) {
            for (int h = 0; h < 16; ++h) sums[h] += p[(R_xlen_t) h * m + i];
            for (int h = 0; h < 16; ++h) sums[h] += p[(R_xlen_t) h * m + i + 1];
        }
        if (i < m)
            for (int h = 0; h < 16; ++h) sums[h] += p[(R_xlen_t) h * m + i];
        for (int h = 0; h < 16; ++h) out[j + h] = sums[h];
    }
    for (; j <= n - 8; j += 8) {
        const double *a = x + (R_xlen_t) j * m, *b = a + m, *c = b + m, *d = c + m;
        const double *e = d + m, *f = e + m, *g = f + m, *h = g + m;
        double p = 0, q = 0, r = 0, s = 0, t = 0, u = 0, v = 0, w = 0;
        for (int i = 0; i < m; ++i) {
            p += a[i]; q += b[i]; r += c[i]; s += d[i];
            t += e[i]; u += f[i]; v += g[i]; w += h[i];
        }
        out[j] = p; out[j+1] = q; out[j+2] = r; out[j+3] = s;
        out[j+4] = t; out[j+5] = u; out[j+6] = v; out[j+7] = w;
    }
    for (; j <= n - 4; j += 4) {
        const double *a = x + (R_xlen_t) j * m, *b = a + m, *c = b + m, *d = c + m;
        double w = 0, r = 0, s = 0, t = 0;
        for (int i = 0; i < m; ++i) {
            w += a[i]; r += b[i]; s += c[i]; t += d[i];
        }
        out[j] = w; out[j+1] = r; out[j+2] = s; out[j+3] = t;
    }
    for (; j < n; ++j) {
        double sum = 0;
        for (int i = 0; i < m; ++i) sum += x[(R_xlen_t) j * m + i];
        out[j] = sum;
    }
}

/* Keep each sum in its original order. Independent outputs occupy
 * separate lanes, so the same kernel works for cancellation, signed
 * zeros and infinities. Count valid entries only when taking means. */
static inline void omit_columns(double *restrict out, const double *x, int nr, int nc,
                                int mean, double empty) {
    int j = 0;
    for (; j <= nc - 8; j += 8) {
        double sums[8] = {0};
        int valid[8] = {0};
        const double *p = x + (R_xlen_t)j * nr;
        for (int i = 0; i < nr; ++i) {
            for (int h = 0; h < 8; ++h) {
                double v = p[(R_xlen_t)h * nr + i];
                int ok = !isnan(v);
                sums[h] += ok ? v : 0;
                if (mean) valid[h] += ok;
            }
        }
        for (int h = 0; h < 8; ++h)
            out[j + h] = !mean ? sums[h] : valid[h] ? sums[h] / valid[h] : empty;
    }
    for (; j < nc; ++j) {
        double sum = 0;
        int n = 0;
        for (int i = 0; i < nr; ++i) {
            double v = x[(R_xlen_t)j * nr + i];
            int ok = !isnan(v);
            sum += ok ? v : 0;
            if (mean) n += ok;
        }
        out[j] = !mean ? sum : n ? sum / n : empty;
    }
}

static inline void omit_rows(double *restrict out, const double *x, int nr,
                             int nc, int n, int mean, double empty) {
    /* Limit the count buffer independently of the input dimensions. */
    int count[1024];
    for (int r = 0; r < n; ) {
        int block = n - r < 1024 ? n - r : 1024;
        memset(out + r, 0, (size_t)block * sizeof(double));
        if (mean) memset(count, 0, (size_t)block * sizeof(int));
        for (int j = 0; j < nc; ++j) {
            const double *p = x + (R_xlen_t)j * nr + r;
            for (int i = 0; i < block; ++i) {
                int ok = !isnan(p[i]);
                out[r + i] += ok ? p[i] : 0;
                if (mean) count[i] += ok;
            }
        }
        if (mean) for (int i = 0; i < block; ++i)
            out[r + i] = count[i] ? out[r + i] / count[i] : empty;
        r += block;
    }
}

struct margin_work {
    double *out;
    const double *data;
    int nr, nc, cols, remove, mean, workers;
    double empty;
};

static void margin_range(void *context, size_t index) {
    struct margin_work *work = context;
    int nr = work->nr, nc = work->nc;
    size_t n = work->cols ? nc : nr;
    int lo = (int)(index * n / work->workers);
    int len = (int)((index + 1) * n / work->workers) - lo;
    double *restrict out = work->out + lo;
    const double *x = work->data + (work->cols ? (R_xlen_t)lo * nr : lo);
    if (work->cols) {
        if (work->remove) omit_columns(out, x, nr, len, work->mean, work->empty);
        else column_sums(out, x, nr, len);
    } else if (work->remove) {
        omit_rows(out, x, nr, nc, len, work->mean, work->empty);
    } else {
        memset(out, 0, (size_t)len * sizeof(double));
        for (int j = 0; j < nc; ++j) {
            const double *p = x + (R_xlen_t)j * nr;
            for (int i = 0; i < len; ++i) out[i] += p[i];
        }
    }
}

/* Split by output, so no worker has to combine partial sums. With no
 * per-margin counts the caller handles a common denominator. Contiguous
 * row segments must be long enough to amortize the strided column reads. */
void am_dense_sums(double *out, const double *x, int nr, int nc, int cols,
                   int remove, int mean, double empty) {
    int workers = 1;
    R_xlen_t cells = (R_xlen_t)nr * nc;
    if ((cols ? nc : nr) >= 64 && cells >= (remove ? 262144 : 524288)) {
        int limit = cells >= 1048576 ? 4 : 2;
        if (!cols && !remove && limit > nr / 1024) limit = nr / 1024;
        if (limit > 1) workers = am_cpu_workers(limit);
    }
    struct margin_work work = {out, x, nr, nc, cols, remove, mean, workers, empty};
    if (workers == 1) margin_range(&work, 0);
    else am_cpu_for(workers, &work, margin_range);
}
