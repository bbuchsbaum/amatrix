/* The R headers define macros such as match, which omp.h uses as a word. */
#if defined(__APPLE__)
# include <dispatch/dispatch.h>
#elif defined(_OPENMP)
# include <omp.h>
#endif
#include "cpu_fast.h"
#include <stdlib.h>
#ifndef _WIN32
# include <unistd.h>
static pid_t owner;
#endif
static SEXP threads;

#if defined(__APPLE__) && defined(__aarch64__)
#include <time.h>

static double monotonic_seconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) return 0;
    return (double)now.tv_sec + 1e-9 * now.tv_nsec;
}

/* Near a crossover, compare three pairs of actual requests on the R
 * thread. Keep no operands and do no extra computations. Use a trial
 * only between resolving all R pointers and completing the native work. */
int am_trial_begin(am_cpu_trial *t, size_t rows, size_t cols, int workers) {
    if (t->rows != rows || t->cols != cols || t->workers != workers || t->calls >= 64)
        *t = (am_cpu_trial){.rows = rows, .cols = cols, .workers = workers};
    if (++t->calls > 6) return t->wins >= 2;
    t->start = monotonic_seconds();
    return !(t->calls & 1);
}

void am_trial_end(am_cpu_trial *t) {
    if (t->calls > 6) return;
    double elapsed = t->start > 0 ? monotonic_seconds() - t->start : 0;
    if (t->calls & 1) t->serial = elapsed;
    else if (elapsed > 0 && elapsed < 0.92 * t->serial) ++t->wins;
}
#endif

void am_workers_init(void) {
#ifndef _WIN32
    owner = getpid();
#endif
    threads = Rf_install("amatrix.cpu_threads");
}

int am_cpu_forked(void) {
#ifndef _WIN32
    return getpid() != owner;
#else
    return 0;
#endif
}

/* Called on the R thread, only for substantial independent work. A forked
 * process cannot safely reuse the parent's dispatch or OpenMP state. */
int am_cpu_workers(int requested) {
#if defined(__APPLE__) || defined(_OPENMP)
    if (am_cpu_forked()) return 1;
    if (getenv("_R_CHECK_LIMIT_CORES_")) return 1;
#if defined(__APPLE__)
    if (getenv("VECLIB_MAXIMUM_THREADS") || getenv("OMP_NUM_THREADS")) return 1;
#else
    if (omp_in_parallel()) return 1;
    int limit = omp_get_max_threads();
    if (limit < requested) requested = limit;
#endif
    SEXP setting = Rf_GetOption1(threads);
    if (setting != R_NilValue && Rf_isNumeric(setting) && XLENGTH(setting) == 1) {
        int cap = Rf_asInteger(setting);
        if (cap < requested) requested = cap;
    }
    return requested > 1 ? requested : 1;
#else
    return 1;
#endif
}

/* Buffers and scratch space are resolved by the caller. Only the calling
 * thread may use the R API, including allocation and interrupt checks.
 * Both implementations join before returning. */
void am_cpu_for(int workers, void *context, void (*run)(void *, size_t)) {
#ifdef __APPLE__
    dispatch_apply_f((size_t)workers, DISPATCH_APPLY_AUTO, context, run);
#else
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers)
#endif
    for (int i = 0; i < workers; ++i) run(context, (size_t)i);
#endif
}
