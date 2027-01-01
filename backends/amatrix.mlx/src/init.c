#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

extern SEXP amatrix_mlx_matmul_bridge(SEXP x, SEXP y);
extern SEXP amatrix_mlx_crossprod_bridge(SEXP x, SEXP y);
extern SEXP amatrix_mlx_tcrossprod_bridge(SEXP x, SEXP y);
extern SEXP amatrix_mlx_solve_triangular_bridge(SEXP a, SEXP b, SEXP upper);
extern SEXP amatrix_mlx_ewise_bridge(SEXP lhs, SEXP rhs, SEXP op);
extern SEXP amatrix_mlx_sum_axis_bridge(SEXP x, SEXP axis, SEXP remove);
extern SEXP amatrix_mlx_qr_bridge(SEXP x, SEXP q_key);
extern SEXP amatrix_mlx_tsqr_build_bridge(SEXP x, SEXP block_rows, SEXP q_keys, SEXP top_q_key, SEXP top_r_key, SEXP r_stack_key);
extern SEXP amatrix_mlx_qr_qty_key_bridge(SEXP q_key, SEXP y);
extern SEXP amatrix_mlx_qr_qy_key_bridge(SEXP q_key, SEXP y);
extern SEXP amatrix_mlx_qr_coef_key_bridge(SEXP q_key, SEXP r, SEXP y);
extern SEXP amatrix_mlx_tsqr_coef_resident_bridge(SEXP q_keys, SEXP block_rows, SEXP top_q_key, SEXP top_r_key, SEXP y);
extern SEXP amatrix_mlx_tsqr_coef_key_bridge(SEXP q_keys, SEXP block_rows, SEXP top_q_key, SEXP r, SEXP y);
extern SEXP amatrix_mlx_native_available_bridge(void);
extern SEXP amatrix_mlx_configured_available_bridge(void);
extern SEXP amatrix_mlx_bridge_info_bridge(void);
extern SEXP amatrix_mlx_resident_has_bridge(SEXP key);
extern SEXP amatrix_mlx_resident_store_bridge(SEXP key, SEXP x);
extern SEXP amatrix_mlx_resident_drop_bridge(SEXP key);
extern SEXP amatrix_mlx_resident_materialize_bridge(SEXP key);
extern SEXP amatrix_mlx_resident_view_bridge(SEXP key, SEXP dim);
extern SEXP amatrix_mlx_reusable_view_bridge(SEXP data, SEXP dim);
extern void amatrix_mlx_init_views(DllInfo* dll);
extern SEXP amatrix_mlx_transpose_resident_bridge(SEXP x_key, SEXP out_key);
extern SEXP amatrix_mlx_matmul_resident_bridge(SEXP x_key, SEXP y_key, SEXP out_key, SEXP defer);
extern SEXP amatrix_mlx_matmul_resident_host_bridge(SEXP x_key, SEXP y);
extern SEXP amatrix_mlx_crossprod_resident_bridge(SEXP x_key, SEXP y_key, SEXP out_key, SEXP defer);
extern SEXP amatrix_mlx_tcrossprod_resident_bridge(SEXP x_key, SEXP y_key, SEXP out_key, SEXP defer);
extern SEXP amatrix_mlx_ewise_resident_bridge(SEXP lhs_key, SEXP rhs, SEXP op, SEXP out_key, SEXP defer);
extern SEXP amatrix_mlx_broadcast_ewise_resident_bridge(SEXP lhs_key, SEXP v, SEXP margin, SEXP op, SEXP out_key, SEXP defer);
extern SEXP amatrix_mlx_sinkhorn_steps_bridge(SEXP key, SEXP count, SEXP floor_r);
extern SEXP amatrix_mlx_last_axis_gpu_bridge(void);
extern SEXP amatrix_mlx_last_spmm_gpu_bridge(void);
extern SEXP amatrix_mlx_sum_axis_resident_bridge(SEXP x_key, SEXP axis, SEXP remove);
extern SEXP amatrix_mlx_mean_omit_resident_bridge(SEXP key, SEXP axis, SEXP empty);
extern SEXP amatrix_mlx_shared_margin_bridge(SEXP key, SEXP kind, SEXP remove, SEXP empty, SEXP matrix_na);
extern SEXP amatrix_mlx_sum_axis_resident_key_bridge(SEXP x_key, SEXP axis, SEXP out_key, SEXP remove);
extern SEXP amatrix_mlx_broadcast_ewise_resident_inplace_key_bridge(SEXP lhs_key, SEXP v_key, SEXP margin, SEXP op);
extern SEXP amatrix_mlx_argreduce_bridge(SEXP lhs_key, SEXP axis, SEXP is_max);
extern SEXP amatrix_mlx_scatter_mean_bridge(SEXP lhs_key, SEXP labels, SEXP K);
extern SEXP amatrix_mlx_segment_sum_bridge(SEXP x_key, SEXP labels, SEXP K, SEXP out_key);
extern SEXP amatrix_mlx_segment_mean_bridge(SEXP x_key, SEXP labels, SEXP K, SEXP out_key);
extern SEXP amatrix_mlx_addmm_bridge(SEXP a_key, SEXP b_r, SEXP c_r, SEXP alpha_r, SEXP beta_r, SEXP out_key);
extern SEXP amatrix_mlx_rsvd_bridge(SEXP x_r, SEXP k_r, SEXP n_oversamples_r, SEXP n_iter_r);
extern SEXP amatrix_mlx_resident_dim_bridge(SEXP key);
extern SEXP amatrix_mlx_wide_solve_bridge(SEXP a, SEXP b_key, SEXP out_key);
extern SEXP amatrix_mlx_chol_factor_bridge(SEXP X_r);
extern SEXP amatrix_mlx_eigh_bridge(SEXP A_r);
extern SEXP amatrix_mlx_covariance_bridge(SEXP x_r, SEXP center_r, SEXP denom_r);
extern SEXP amatrix_mlx_qr_Q_resident_bridge(SEXP x_key, SEXP q_out_key);
extern SEXP amatrix_mlx_svd_bridge(SEXP x_r, SEXP nu_r, SEXP nv_r);
extern SEXP amatrix_mlx_spmm_bridge(SEXP values_r, SEXP p_r, SEXP i_r, SEXP dim_r, SEXP B_r, SEXP trans_lhs_r);
extern SEXP amatrix_mlx_sparse_store_bridge(SEXP key_r, SEXP values_r, SEXP p_r, SEXP i_r, SEXP dim_r);
extern SEXP amatrix_mlx_sparse_has_bridge(SEXP key_r);
extern SEXP amatrix_mlx_sparse_drop_bridge(SEXP key_r);
extern SEXP amatrix_mlx_spmm_resident_bridge(SEXP sp_key_r, SEXP B_r, SEXP trans_lhs_r);
extern SEXP amatrix_mlx_spmm_resident_key_bridge(SEXP sp_key_r, SEXP y_key_r, SEXP out_key_r, SEXP trans_lhs_r);
extern SEXP amatrix_mlx_spmm_resident_key_opts_bridge(SEXP sp_key_r, SEXP y_key_r, SEXP out_key_r, SEXP trans_lhs_r, SEXP defer);

static const R_CallMethodDef call_methods[] = {
    {"amatrix_mlx_last_spmm_gpu_bridge", (DL_FUNC) &amatrix_mlx_last_spmm_gpu_bridge, 0},
    {"amatrix_mlx_native_available_bridge", (DL_FUNC) &amatrix_mlx_native_available_bridge, 0},
    {"amatrix_mlx_configured_available_bridge", (DL_FUNC) &amatrix_mlx_configured_available_bridge, 0},
    {"amatrix_mlx_bridge_info_bridge", (DL_FUNC) &amatrix_mlx_bridge_info_bridge, 0},
    {"amatrix_mlx_matmul_bridge", (DL_FUNC) &amatrix_mlx_matmul_bridge, 2},
    {"amatrix_mlx_crossprod_bridge", (DL_FUNC) &amatrix_mlx_crossprod_bridge, 2},
    {"amatrix_mlx_tcrossprod_bridge", (DL_FUNC) &amatrix_mlx_tcrossprod_bridge, 2},
    {"amatrix_mlx_solve_triangular_bridge", (DL_FUNC) &amatrix_mlx_solve_triangular_bridge, 3},
    {"amatrix_mlx_ewise_bridge", (DL_FUNC) &amatrix_mlx_ewise_bridge, 3},
    {"amatrix_mlx_sum_axis_bridge", (DL_FUNC) &amatrix_mlx_sum_axis_bridge, 3},
    {"amatrix_mlx_qr_bridge", (DL_FUNC) &amatrix_mlx_qr_bridge, 2},
    {"amatrix_mlx_tsqr_build_bridge", (DL_FUNC) &amatrix_mlx_tsqr_build_bridge, 6},
    {"amatrix_mlx_qr_qty_key_bridge", (DL_FUNC) &amatrix_mlx_qr_qty_key_bridge, 2},
    {"amatrix_mlx_qr_qy_key_bridge", (DL_FUNC) &amatrix_mlx_qr_qy_key_bridge, 2},
    {"amatrix_mlx_qr_coef_key_bridge", (DL_FUNC) &amatrix_mlx_qr_coef_key_bridge, 3},
    {"amatrix_mlx_tsqr_coef_resident_bridge", (DL_FUNC) &amatrix_mlx_tsqr_coef_resident_bridge, 5},
    {"amatrix_mlx_tsqr_coef_key_bridge", (DL_FUNC) &amatrix_mlx_tsqr_coef_key_bridge, 5},
    {"amatrix_mlx_resident_has_bridge", (DL_FUNC) &amatrix_mlx_resident_has_bridge, 1},
    {"amatrix_mlx_resident_store_bridge", (DL_FUNC) &amatrix_mlx_resident_store_bridge, 2},
    {"amatrix_mlx_resident_drop_bridge", (DL_FUNC) &amatrix_mlx_resident_drop_bridge, 1},
    {"amatrix_mlx_resident_materialize_bridge", (DL_FUNC) &amatrix_mlx_resident_materialize_bridge, 1},
    {"amatrix_mlx_resident_view_bridge", (DL_FUNC) &amatrix_mlx_resident_view_bridge, 2},
    {"amatrix_mlx_reusable_view_bridge", (DL_FUNC) &amatrix_mlx_reusable_view_bridge, 2},
    {"amatrix_mlx_transpose_resident_bridge", (DL_FUNC) &amatrix_mlx_transpose_resident_bridge, 2},
    {"amatrix_mlx_matmul_resident_bridge", (DL_FUNC) &amatrix_mlx_matmul_resident_bridge, 4},
    {"amatrix_mlx_matmul_resident_host_bridge", (DL_FUNC) &amatrix_mlx_matmul_resident_host_bridge, 2},
    {"amatrix_mlx_crossprod_resident_bridge", (DL_FUNC) &amatrix_mlx_crossprod_resident_bridge, 4},
    {"amatrix_mlx_tcrossprod_resident_bridge", (DL_FUNC) &amatrix_mlx_tcrossprod_resident_bridge, 4},
    {"amatrix_mlx_ewise_resident_bridge",           (DL_FUNC) &amatrix_mlx_ewise_resident_bridge,           5},
    {"amatrix_mlx_broadcast_ewise_resident_bridge", (DL_FUNC) &amatrix_mlx_broadcast_ewise_resident_bridge, 6},
    {"amatrix_mlx_sinkhorn_steps_bridge", (DL_FUNC) &amatrix_mlx_sinkhorn_steps_bridge, 3},
    {"amatrix_mlx_last_axis_gpu_bridge", (DL_FUNC) &amatrix_mlx_last_axis_gpu_bridge, 0},
    {"amatrix_mlx_sum_axis_resident_bridge", (DL_FUNC) &amatrix_mlx_sum_axis_resident_bridge, 3},
    {"amatrix_mlx_mean_omit_resident_bridge", (DL_FUNC) &amatrix_mlx_mean_omit_resident_bridge, 3},
    {"amatrix_mlx_shared_margin_bridge", (DL_FUNC) &amatrix_mlx_shared_margin_bridge, 5},
    {"amatrix_mlx_sum_axis_resident_key_bridge", (DL_FUNC) &amatrix_mlx_sum_axis_resident_key_bridge, 4},
    {"amatrix_mlx_broadcast_ewise_resident_inplace_key_bridge", (DL_FUNC) &amatrix_mlx_broadcast_ewise_resident_inplace_key_bridge, 4},
    {"amatrix_mlx_argreduce_bridge",               (DL_FUNC) &amatrix_mlx_argreduce_bridge,               3},
    {"amatrix_mlx_scatter_mean_bridge",            (DL_FUNC) &amatrix_mlx_scatter_mean_bridge,            3},
    {"amatrix_mlx_segment_sum_bridge",             (DL_FUNC) &amatrix_mlx_segment_sum_bridge,             4},
    {"amatrix_mlx_segment_mean_bridge",            (DL_FUNC) &amatrix_mlx_segment_mean_bridge,            4},
    {"amatrix_mlx_addmm_bridge",                   (DL_FUNC) &amatrix_mlx_addmm_bridge,                   6},
    {"amatrix_mlx_rsvd_bridge",           (DL_FUNC) &amatrix_mlx_rsvd_bridge,           4},
    {"amatrix_mlx_resident_dim_bridge",   (DL_FUNC) &amatrix_mlx_resident_dim_bridge,   1},
    {"amatrix_mlx_wide_solve_bridge",     (DL_FUNC) &amatrix_mlx_wide_solve_bridge,     3},
    {"amatrix_mlx_chol_factor_bridge",    (DL_FUNC) &amatrix_mlx_chol_factor_bridge,    1},
    {"amatrix_mlx_eigh_bridge",           (DL_FUNC) &amatrix_mlx_eigh_bridge,           1},
    {"amatrix_mlx_covariance_bridge",     (DL_FUNC) &amatrix_mlx_covariance_bridge,     3},
    {"amatrix_mlx_qr_Q_resident_bridge",  (DL_FUNC) &amatrix_mlx_qr_Q_resident_bridge,  2},
    {"amatrix_mlx_svd_bridge",            (DL_FUNC) &amatrix_mlx_svd_bridge,            3},
    {"amatrix_mlx_spmm_bridge",           (DL_FUNC) &amatrix_mlx_spmm_bridge,           6},
    {"amatrix_mlx_sparse_store_bridge",   (DL_FUNC) &amatrix_mlx_sparse_store_bridge,   5},
    {"amatrix_mlx_sparse_has_bridge",     (DL_FUNC) &amatrix_mlx_sparse_has_bridge,     1},
    {"amatrix_mlx_sparse_drop_bridge",    (DL_FUNC) &amatrix_mlx_sparse_drop_bridge,    1},
    {"amatrix_mlx_spmm_resident_bridge",  (DL_FUNC) &amatrix_mlx_spmm_resident_bridge,  3},
    {"amatrix_mlx_spmm_resident_key_bridge", (DL_FUNC) &amatrix_mlx_spmm_resident_key_bridge, 4},
    {"amatrix_mlx_spmm_resident_key_opts_bridge", (DL_FUNC) &amatrix_mlx_spmm_resident_key_opts_bridge, 5},
    {NULL, NULL, 0}
};

void R_init_amatrix_mlx(DllInfo *dll) {
  amatrix_mlx_init_views(dll);
  R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}
