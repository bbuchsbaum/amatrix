#include "cpu_fast.h"
#include <stdlib.h>

#if defined(__APPLE__)
# include <dispatch/dispatch.h>
#elif defined(_OPENMP)
# include <omp.h>
#endif
#ifndef _WIN32
# include <unistd.h>
static pid_t owner;
#endif
static SEXP threads;

void am_workers_init(void) {
#ifndef _WIN32
    owner = getpid();
#endif
    threads = Rf_install("amatrix.cpu_threads");
}

/* Called on the R thread, only for substantial independent work. A forked
 * process cannot safely reuse the parent's dispatch or OpenMP state. */
int am_cpu_workers(int requested) {
#if defined(__APPLE__) || defined(_OPENMP)
#ifndef _WIN32
    if (getpid() != owner) return 1;
#endif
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
