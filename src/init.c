#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include "cpu_fast.h"

extern void am_deferred_init(DllInfo *dll);
extern void am_buffer_init(DllInfo *dll);
extern void am_host_matrix_init(DllInfo *dll);
extern void am_serial_init(DllInfo *dll);
extern void am_gram_init(DllInfo *dll);
extern void am_transpose_init(DllInfo *dll);
extern SEXP am_deferred_placeholder(SEXP length);
extern SEXP am_force_host(SEXP data);
extern SEXP am_literal_scope(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
extern SEXP am_short_scope(SEXP, SEXP, SEXP, SEXP, SEXP);
extern SEXP am_prepared_scope(SEXP, SEXP, SEXP, SEXP);
extern SEXP am_first_fast(SEXP);
extern void am_short_scope_init(void);
extern SEXP am_scope_lookup(SEXP env, SEXP symbols, SEXP original);
extern SEXP am_scope_matches(SEXP visible, SEXP original);
extern SEXP am_sinkhorn_validate(SEXP x);
extern SEXP am_sinkhorn_host(SEXP x, SEXP initial, SEXP limit, SEXP tolerance, SEXP interval, SEXP floor_r);
extern SEXP amatrix_block_reorth_bridge(SEXP z, SEXP basis, SEXP return_projection);
extern SEXP amatrix_block_reorth_prefix_bridge(SEXP z, SEXP basis, SEXP basis_cols, SEXP return_projection);
extern SEXP amatrix_block_thin_qr_bridge(SEXP z);
extern SEXP am_sparse_segment_sum_c(SEXP values_r, SEXP p_r, SEXP i_r, SEXP dim_r, SEXP labels_r, SEXP K_r);

static const R_CallMethodDef call_methods[] = {
  {"amatrix_block_reorth_bridge", (DL_FUNC) &amatrix_block_reorth_bridge, 3},
  {"amatrix_block_reorth_prefix_bridge", (DL_FUNC) &amatrix_block_reorth_prefix_bridge, 4},
  {"amatrix_block_thin_qr_bridge", (DL_FUNC) &amatrix_block_thin_qr_bridge, 1},
  {"am_dense_gram", (DL_FUNC) &am_dense_gram, 4},
  {"am_buffer_pool", (DL_FUNC) &am_buffer_pool, 0},
  {"am_buffer_stats", (DL_FUNC) &am_buffer_stats, 2},
  {"am_deferred_placeholder", (DL_FUNC) &am_deferred_placeholder, 1},
  {"am_sinkhorn_validate", (DL_FUNC) &am_sinkhorn_validate, 1},
  {"am_sinkhorn_host", (DL_FUNC) &am_sinkhorn_host, 6},
  {"am_has_accelerate", (DL_FUNC) &am_has_accelerate, 0},
  {"am_uses_accelerate", (DL_FUNC) &am_uses_accelerate, 1},
  {"am_all_finite", (DL_FUNC) &am_all_finite, 1},
  {"am_force_host", (DL_FUNC) &am_force_host, 1},
  {"am_sparse_segment_sum_c", (DL_FUNC) &am_sparse_segment_sum_c, 6},
  {"am_object_id", (DL_FUNC) &am_object_id, 1},
  {"am_adopt_checked", (DL_FUNC) &am_adopt_checked, 11},
  {"am_scope_cpu", (DL_FUNC) &am_scope_cpu, 2},
  {"am_scope_matrix", (DL_FUNC) &am_scope_matrix, 6},
  {"am_matrix_transpose", (DL_FUNC) &am_matrix_transpose, 3},
  {"am_transpose_view", (DL_FUNC) &am_transpose_view, 2},
  {"am_matrix_product", (DL_FUNC) &am_matrix_product, 5},
  {"am_matrix_arith", (DL_FUNC) &am_matrix_arith, 5},
  {"am_matrix_reduce", (DL_FUNC) &am_matrix_reduce, 5},
  {"am_matrix_upper", (DL_FUNC) &am_matrix_upper, 2},
  {"am_matrix_read", (DL_FUNC) &am_matrix_read, 2},
  {"am_matrix_diagonal", (DL_FUNC) &am_matrix_diagonal, 3},
  {"am_matrix_columns", (DL_FUNC) &am_matrix_columns, 5},
  {"am_default_matmul", (DL_FUNC) &am_default_matmul, 2},
  {"am_cpu_product", (DL_FUNC) &am_cpu_product, 4},
  {"am_cpu_planned_product", (DL_FUNC) &am_cpu_planned_product, 4},
  {"am_lu_apply", (DL_FUNC) &am_lu_apply, 4},
  {"am_cpu_solve", (DL_FUNC) &am_cpu_solve, 4},
  {"am_matrix_solve", (DL_FUNC) &am_matrix_solve, 4},
  {"am_cpu_arith", (DL_FUNC) &am_cpu_arith, 4},
  {"am_dense_summary", (DL_FUNC) &am_dense_summary, 3},
  {"am_repeat_input", (DL_FUNC) &am_repeat_input, 1},
  {"am_dense_repeat", (DL_FUNC) &am_dense_repeat, 3},
  {"am_dense_mean", (DL_FUNC) &am_dense_mean, 3},
  {"am_summary_data", (DL_FUNC) &am_summary_data, 2},
  {"am_cpu_reduce", (DL_FUNC) &am_cpu_reduce, 3},
  {"am_cached_margin", (DL_FUNC) &am_cached_margin, 2},
  {"am_margin_options", (DL_FUNC) &am_margin_options, 5},
  {"am_cpu_context", (DL_FUNC) &am_cpu_context, 2},
  {"am_na_rowSums", (DL_FUNC) &am_na_rowSums, 2},
  {"am_na_colSums", (DL_FUNC) &am_na_colSums, 2},
  {"am_na_rowMeans", (DL_FUNC) &am_na_rowMeans, 2},
  {"am_na_colMeans", (DL_FUNC) &am_na_colMeans, 2},
  {"am_default_rowSums", (DL_FUNC) &am_default_rowSums, 1},
  {"am_default_colSums", (DL_FUNC) &am_default_colSums, 1},
  {"am_default_rowMeans", (DL_FUNC) &am_default_rowMeans, 1},
  {"am_default_colMeans", (DL_FUNC) &am_default_colMeans, 1},
  {"am_cpu_columns", (DL_FUNC) &am_cpu_columns, 4},
  {"am_cpu_read", (DL_FUNC) &am_cpu_read, 3},
  {"am_sparse_qr_cache", (DL_FUNC) &am_sparse_qr_cache, 2},
  {"am_qr_apply", (DL_FUNC) &am_qr_apply, 5},
  {"am_qr_factor", (DL_FUNC) &am_qr_factor, 1},
  {"am_matrix_factor", (DL_FUNC) &am_matrix_factor, 3},
  {"am_matrix_qr", (DL_FUNC) &am_matrix_qr, 2},
  {"am_cpu_materialize", (DL_FUNC) &am_cpu_materialize, 3},
  {"am_host_matrix", (DL_FUNC) &am_host_matrix, 3},
  {"am_host_vector", (DL_FUNC) &am_host_vector, 1},
  {"am_literal_scope", (DL_FUNC) &am_literal_scope, 7},
  {"am_short_scope", (DL_FUNC) &am_short_scope, 5},
  {"am_prepared_scope", (DL_FUNC) &am_prepared_scope, 4},
  {"am_first_fast", (DL_FUNC) &am_first_fast, 1},
  {"am_scope_masked", (DL_FUNC) &am_scope_masked, 2},
  {"am_scope_lookup", (DL_FUNC) &am_scope_lookup, 3},
  {"am_scope_matches", (DL_FUNC) &am_scope_matches, 2},
  {NULL, NULL, 0}
};

void R_init_amatrix(DllInfo *dll) {
  am_cpu_init();
  am_short_scope_init();
  am_deferred_init(dll);
  am_serial_init(dll);
  am_gram_init(dll);
  am_transpose_init(dll);
  am_buffer_init(dll);
  am_host_matrix_init(dll);
  R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
  R_forceSymbols(dll, TRUE);
}
