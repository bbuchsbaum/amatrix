#ifndef AMATRIX_CPU_FAST_H
#define AMATRIX_CPU_FAST_H

#include <R.h>
#include <Rinternals.h>

/* Views borrow storage from protected .Call arguments. Only general
 * double matrices are eligible. No R object or data pointer is retained. */
typedef struct {
    int nr, nc;
    SEXP data, dim, names;
    SEXP i, p;  /* R_NilValue for a dense matrix */
} am_view;

void am_cpu_init(void);
void am_dense_sums(double *out, const double *x, int nr, int nc, int cols,
                   int remove, int mean, double empty);
void am_workers_init(void);
int am_cpu_workers(int requested);
void am_cpu_for(int workers, void *context, void (*run)(void *, size_t));
#if defined(__APPLE__) && defined(__aarch64__)
typedef struct {
    size_t rows, cols;
    int workers, calls, wins;
    double start, serial;
} am_cpu_trial;
int am_trial_begin(am_cpu_trial *t, size_t rows, size_t cols, int workers);
void am_trial_end(am_cpu_trial *t);
int am_parallel_gemv(SEXP data, SEXP rhs, double *out, size_t m, size_t k);
#endif
int am_valid_csc(const am_view *v);
SEXP am_cpu_wrap(SEXP state, SEXP from, SEXP data, SEXP dim, SEXP names, SEXP i, SEXP p);
SEXP am_matrix_result(SEXP state, SEXP data, SEXP dim, SEXP names, SEXP i, SEXP p,
                      int symmetric, SEXP factors);
SEXP am_matrix_product(SEXP state, SEXP x, SEXP y, SEXP op, SEXP route);
SEXP am_matrix_transpose(SEXP state, SEXP x, SEXP inverse_only);
SEXP am_transpose_view(SEXP state, SEXP x);
SEXP am_transpose_data(SEXP data, SEXP dim, SEXP pool);
int am_untranspose(am_view *v);
SEXP am_matrix_arith(SEXP state, SEXP x, SEXP y, SEXP op, SEXP route);
SEXP am_matrix_simple(SEXP state, SEXP x, SEXP y, int kind, SEXP route);
SEXP am_matrix_reduce(SEXP state, SEXP x, SEXP op, SEXP frame, SEXP route);
SEXP am_matrix_upper(SEXP state, SEXP x);
SEXP am_matrix_read(SEXP state, SEXP x);
SEXP am_matrix_diagonal(SEXP state, SEXP x, SEXP names);
SEXP am_matrix_columns(SEXP state, SEXP x, SEXP j, SEXP drop, SEXP omitted);
SEXP am_sparse_product(SEXP state, SEXP x, const am_view *a, const am_view *b,
                       int kind, int self, SEXP dim, SEXP names);
SEXP am_object_id(SEXP state);
SEXP am_scope_cpu(SEXP state, SEXP inputs);
SEXP am_scope_masked(SEXP inputs, SEXP keys);
SEXP am_scope_matrix(SEXP state, SEXP x, SEXP preferred, SEXP policy,
                     SEXP precision, SEXP min_nnz);
SEXP am_adopt_checked(SEXP state, SEXP data, SEXP dim, SEXP names, SEXP factors,
                      SEXP i, SEXP p, SEXP preferred, SEXP policy, SEXP precision, SEXP src_id);
SEXP am_default_matmul(SEXP x, SEXP y);
SEXP am_cpu_product(SEXP state, SEXP x, SEXP y, SEXP op);
SEXP am_cpu_planned_product(SEXP state, SEXP x, SEXP y, SEXP op);
SEXP am_lu_apply(SEXP lu, SEXP piv, SEXP dims, SEXP rhs);
SEXP am_lu_values(SEXP lu, SEXP piv, SEXP rhs, int n, int p, int plain);
SEXP am_sparse_qr_cache(SEXP x, SEXP result);
SEXP am_qr_apply(SEXP state, SEXP qr, SEXP y, SEXP op, SEXP complete);
SEXP am_qr_factor(SEXP x);
SEXP am_matrix_factor(SEXP state, SEXP frame, SEXP op);
SEXP am_matrix_qr(SEXP state, SEXP frame);
SEXP am_qr_result(SEXP state, SEXP data, int m, int n, SEXP names, SEXP backend, SEXP precision);
SEXP am_cpu_solve(SEXP state, SEXP x, SEXP y, SEXP planned);
SEXP am_matrix_solve(SEXP state, SEXP frame, SEXP inverse, SEXP route);
SEXP am_dense_lu(SEXP state, SEXP symbol, SEXP cache, SEXP a, SEXP b, int n, int p);
SEXP am_cpu_arith(SEXP state, SEXP x, SEXP y, SEXP op);
SEXP am_repeat_input(SEXP x);
SEXP am_dense_repeat(SEXP x, SEXP data, SEXP times);
SEXP am_dense_mean(SEXP x, SEXP data, SEXP remove);
SEXP am_summary_data(SEXP x, SEXP op);
SEXP am_dense_summary(SEXP x, SEXP op, SEXP remove);
SEXP am_cpu_reduce(SEXP state, SEXP x, SEXP op);
SEXP am_cached_margin(SEXP state, SEXP x);
SEXP am_margin_options(SEXP state, SEXP x, SEXP op, SEXP remove, SEXP dims);
SEXP am_cpu_context(SEXP state, SEXP active);
SEXP am_na_rowSums(SEXP x, SEXP flag);
SEXP am_na_colSums(SEXP x, SEXP flag);
SEXP am_na_rowMeans(SEXP x, SEXP flag);
SEXP am_na_colMeans(SEXP x, SEXP flag);
SEXP am_default_rowSums(SEXP x);
SEXP am_default_colSums(SEXP x);
SEXP am_default_rowMeans(SEXP x);
SEXP am_default_colMeans(SEXP x);
SEXP am_cpu_columns(SEXP state, SEXP x, SEXP j, SEXP drop);
SEXP am_cpu_read(SEXP state, SEXP x, SEXP diagonal);
SEXP am_cpu_materialize(SEXP state, SEXP x, SEXP checked);
SEXP am_host_matrix(SEXP data, SEXP dim, SEXP names);
SEXP am_host_vector(SEXP data);
SEXP am_buffer_pool(void);
SEXP am_buffer_stats(SEXP pool, SEXP clear);
SEXP am_buffer_acquire(SEXP pool, R_xlen_t n, int *reused);
SEXP am_cpu_alloc(SEXP state, R_xlen_t n);
SEXP am_all_finite(SEXP x);
int am_finite_region(const double *p, R_xlen_t len);
int am_reference_blas(SEXP state);
int am_direct_blas(SEXP state);
int am_cpu_forked(void);
int am_direct_product(SEXP state, SEXP x, SEXP y, double *out,
                      int m, int n, int k, int ta, int tb, int gram);
int am_direct_gemv(SEXP state, SEXP matrix, SEXP vector, double *out, int m, int k, int ta);
SEXP am_has_accelerate(void);
SEXP am_uses_accelerate(SEXP state);
int am_reference_gemv(SEXP matrix, SEXP vector, double *out, int m, int k, int transpose);
int am_blocked_product(SEXP state, SEXP x, SEXP y, double *out,
                       int m, int n, int k, int ta, int tb, int gram);
SEXP am_dense_gram(SEXP state, SEXP data, SEXP dim, SEXP transpose);
SEXP am_gram_data(SEXP state, SEXP data, SEXP dim, int trans, int triangle);
const double *am_gram_upper(SEXP x, int n);
void am_symmetric_copy(double *out, const double *src, int n, char uplo);

#endif
