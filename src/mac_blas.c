#include "cpu_fast.h"

/* R for macOS links its reference BLAS by default, while some CRAN builds of
 * Matrix call Apple's Accelerate themselves. Use Accelerate for the larger
 * finite products then, whichever Matrix is installed. Look it up at run time:
 * linking the framework could also rebind the BLAS calls meant for R's own. */
#ifdef __APPLE__
#include <dlfcn.h>
#include <math.h>
#include <string.h>

typedef void (*gemm_fn)(const char *, const char *, const int *, const int *, const int *,
                        const double *, const double *, const int *, const double *, const int *,
                        const double *, double *, const int *);
typedef void (*syrk_fn)(const char *, const char *, const int *, const int *, const double *,
                        const double *, const int *, const double *, double *, const int *);
typedef void (*gemv_fn)(const char *, const int *, const int *, const double *, const double *,
                        const int *, const double *, const int *, const double *, double *,
                        const int *);

static gemm_fn gemm;
static syrk_fn syrk;
static gemv_fn gemv;

static int load(void) {
    static int known = -1;
    if (known >= 0) return known;
    known = 0;
    void *lib = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate",
                       RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return 0;
    void *p = dlsym(lib, "dgemm_"), *q = dlsym(lib, "dsyrk_"), *r = dlsym(lib, "dgemv_");
    if (!p || !q || !r) return 0;
    /* ISO C has no cast from an object pointer to a function pointer. */
    memcpy(&gemm, &p, sizeof p);
    memcpy(&syrk, &q, sizeof q);
    memcpy(&gemv, &r, sizeof r);
    return known = 1;
}

/* A forked child must not reuse the parent's Accelerate threads. */
static int usable(SEXP state) { return am_direct_blas(state) && !am_cpu_forked() && load(); }

int am_direct_product(SEXP state, SEXP x, SEXP y, double *out,
                      int m, int n, int k, int ta, int tb, int gram) {
    if (m < 2 || n < 2 || k < 2 || (double) m * n * k < 4096 || !usable(state)) return 0;
    /* Leave non-finite values, and with them the choice between NA and NaN,
     * to the BLAS that R links. Each input value is a factor in some output,
     * so a finite result rules them out too. Check the smaller side. */
    const int inputs = !gram && (double) m * n > ((double) m + (x == y ? 0 : n)) * k;
    if (inputs && (!Rf_asLogical(am_all_finite(x)) ||
                   (x != y && !Rf_asLogical(am_all_finite(y))))) return 0;
    const double one = 1, zero = 0;
    const int lda = ta ? k : m, ldb = tb ? n : k;
    if (gram)
        syrk("U", ta ? "T" : "N", &n, &k, &one, REAL_RO(x), &lda, &zero, out, &n);
    else
        gemm(ta ? "T" : "N", tb ? "T" : "N", &m, &n, &k, &one, REAL_RO(x), &lda,
             REAL_RO(y), &ldb, &zero, out, &m);
    if (gram) {
        /* Every input value is squared into one diagonal element. */
        for (int i = 0; i < n; ++i)
            if (!isfinite(out[(size_t) i * n + i])) return 0;
        return 1;
    }
    return inputs || am_finite_region(out, (R_xlen_t) m * n);
}

int am_direct_gemv(SEXP state, SEXP matrix, SEXP vector, double *out, int m, int k, int ta) {
    if (m < 2 || k < 2 || (double) m * k < 8192 || !usable(state)) return 0;
    const double one = 1, zero = 0;
    const int inc = 1;
    gemv(ta ? "T" : "N", ta ? &k : &m, ta ? &m : &k, &one, REAL_RO(matrix), ta ? &k : &m,
         REAL_RO(vector), &inc, &zero, out, &inc);
    return am_finite_region(out, m);
}

/* The planner asks whether this Mac has Accelerate. Its answer must not
 * change in a forked child, which inherits the parent's cached rules. */
SEXP am_has_accelerate(void) { return Rf_ScalarLogical(load()); }
SEXP am_uses_accelerate(SEXP state) { return Rf_ScalarLogical(usable(state)); }
#else
int am_direct_product(SEXP state, SEXP x, SEXP y, double *out,
                      int m, int n, int k, int ta, int tb, int gram) { return 0; }
int am_direct_gemv(SEXP state, SEXP matrix, SEXP vector, double *out, int m, int k, int ta) { return 0; }
SEXP am_has_accelerate(void) { return Rf_ScalarLogical(0); }
SEXP am_uses_accelerate(SEXP state) { return Rf_ScalarLogical(0); }
#endif
