#define USE_FC_LEN_T
#include "cpu_fast.h"
#include <R_ext/Altrep.h>
#include <R_ext/BLAS.h>
#include <R_ext/Lapack.h>
#include <Rversion.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define AM_CSC_NEON
#endif
#if defined(__x86_64__) && defined(__SSE2__)
#include <emmintrin.h>
#endif

/* Everything here is optional. NULL hands the operation back to the full
 * R planner, including any nonstandard class, policy or residency state.
 * Use installed symbols so a hot call does no symbol-table construction. */
#define AM_SYMBOLS(F) \
    F(Dim) F(Dimnames) F(x) F(p) F(i) F(preferred_backend) F(policy) F(precision) \
    F(object_id) F(finalizer_env) F(host_deferred) F(object_counter) F(session_id) \
    F(backends) F(builtin_cpu) F(cpu) F(healthy) F(mlx) F(backend_health) F(policies) F(precisions) F(auto_spmm) \
    F(residency_generation) F(host_only) F(src_id) F(cache_state) F(modified) \
    F(residency) F(registry_key) F(host_cache_valid) F(shared_margin) F(matrix_margin) \
    F(dge_prototype) F(dgc_prototype) F(factors) F(host_view) \
    F(dense_prototype) F(sparse_prototype) F(transpose_prototype) F(source) \
    F(execution) F(strict_scope) F(default_policy) F(default_precision) F(cold_limits) F(cpu_buffers) \
    F(calibration) F(calibration_absent_key) F(host_blas_class) F(accelerate_narrow) \
    F(product_labels) F(solve_cache) F(unnamed_inverse) F(solve_rhs_names) \
    F(matmul) F(crossprod) F(tcrossprod) F(ewise) F(rowSums) F(colSums) \
    F(matmul_fallback) F(margin_fallback) F(empty_mean) F(nan_as_missing) F(resident_entry) F(cold_support) F(auto) \
    F(sparse_qr) F(qr) F(Cholesky) F(A) F(solve) F(a) F(b) F(factor_methods) F(namespace) F(package) \
    F(dpo_prototype) F(dsc_prototype) F(uplo) F(perm) F(lu) F(BunchKaufman) F(modern) \
    F(chol2inv) F(diag) F(dpp_prototype) F(defaults) F(dspMatrix) F(dsyMatrix) \
    F(matrix_methods) F(resolve) F(rowMeans) F(colMeans) F(t) F(dpoMatrix) F(V) \
    F(sum) F(prod) F(min) F(max) F(range) F(nnzero) F(rep)

#define DECLARE(name) static SEXP s_##name;
AM_SYMBOLS(DECLARE)

static SEXP cls_dense, cls_sparse, cls_dge, cls_dgc, name_cpu, name_auto;
static SEXP qr_default, s3_table, s_na_rm;
/* UseMethod also dispatches a dgeMatrix on its superclasses. These are the
 * superclasses in Matrix 1.5-0 and later; test-regression-matrix-factor-methods.R
 * checks the list against the installed version. */
static const char *const qr_class_names[] = {
    "qr.dgeMatrix", "qr.unpackedMatrix", "qr.ddenseMatrix", "qr.generalMatrix",
    "qr.dMatrix", "qr.denseMatrix", "qr.compMatrix", "qr.mMatrix", "qr.Matrix"};
#define N_QR_CLASSES (sizeof(qr_class_names) / sizeof(*qr_class_names))
static SEXP qr_classes[N_QR_CLASSES];
static SEXP opt_min_elements, opt_blas, opt_cache_lu;
/* Keys of the live methods tables. Intern them once, never build a
 * signature string in a product or reduction. */
enum { ARG_DGE, ARG_DGC, ARG_LU, ARG_NUM, ARG_INT, ARG_LGL, ARG_MAT, ARG_MISSING, N_ARG_TYPES };
static SEXP arg_key[N_ARG_TYPES], pair_key[N_ARG_TYPES][N_ARG_TYPES];
static SEXP op_integer, op_logical, op_product, op_read, op_arith[4], columns_key[2];

static void init_signatures(void) {
    const char *cls[] = {"dgeMatrix", "dgCMatrix", "denseLU", "numeric", "integer",
                         "logical", "matrix", "missing"};
    for (int i = 0; i < N_ARG_TYPES; ++i) {
        arg_key[i] = Rf_install(cls[i]);
        /* Ordinary matrices or LU on the left. Only scaling also
         * accepts a scalar on the left. */
        int count = i <= ARG_LU ? N_ARG_TYPES : i <= ARG_INT ? 2 : 0;
        for (int j = 0; j < count; ++j) {
            char key[32];
            snprintf(key, sizeof(key), "%s#%s", cls[i], cls[j]);
            pair_key[i][j] = Rf_install(key);
        }
    }
    op_integer = Rf_install("as.integer");
    op_logical = Rf_install("as.logical");
    op_product = Rf_install("%*%");
    op_read = Rf_install("as.matrix");
    const char *arith[] = {"+", "-", "*", "/"};
    for (int i = 0; i < 4; ++i) op_arith[i] = Rf_install(arith[i]);
    columns_key[0] = Rf_install("dgeMatrix#missing#integer#logical");
    columns_key[1] = Rf_install("dgeMatrix#missing#integer#missing");
}

void am_cpu_init(void) {
    am_workers_init();
    init_signatures();
#define INSTALL(name) s_##name = Rf_install(#name);
    AM_SYMBOLS(INSTALL)
#undef INSTALL
    cls_dense = PRINTNAME(Rf_install("adgeMatrix"));
    cls_sparse = PRINTNAME(Rf_install("adgCMatrix"));
    cls_dge = PRINTNAME(Rf_install("dgeMatrix"));
    cls_dgc = PRINTNAME(Rf_install("dgCMatrix"));
    s_na_rm = Rf_install("na.rm");
    for (size_t j = 0; j < N_QR_CLASSES; ++j) qr_classes[j] = Rf_install(qr_class_names[j]);
    qr_default = Rf_install("qr.default");
    s3_table = Rf_install(".__S3MethodsTable__.");
    name_cpu = PRINTNAME(s_cpu);
    name_auto = PRINTNAME(s_auto);
    opt_min_elements = Rf_install("amatrix.uncalibrated_min_elements");
    opt_blas = Rf_install("amatrix.host_blas");
    opt_cache_lu = Rf_install("amatrix.cache_lu");
}

static inline SEXP binding(SEXP env, SEXP sym) {
    if (TYPEOF(env) != ENVSXP) return R_NilValue;
#if R_VERSION >= R_Version(4, 5, 0)
    return R_getVarEx(sym, env, FALSE, R_NilValue);
#else
    return R_existsVarInFrame(env, sym) ? Rf_eval(sym, env) : R_NilValue;
#endif
}

static inline int string_is(SEXP value, const char *s) {
    return TYPEOF(value) == STRSXP && XLENGTH(value) == 1 &&
        strcmp(CHAR(STRING_ELT(value, 0)), s) == 0;
}

static SEXP matrix_method(SEXP tables, SEXP fn) {
    if (TYPEOF(fn) != CLOSXP) return R_NilValue;
#if R_VERSION >= R_Version(4, 5, 0)
    SEXP env = R_ClosureEnv(fn);
#else
    SEXP env = CLOENV(fn);
#endif
    return env == binding(tables, s_namespace) ? fn : R_NilValue;
}

/* Whether a class attribute names Matrix as the defining package. */
static inline int from_matrix(SEXP cls) {
    PROTECT(cls);
    int ok = string_is(Rf_getAttrib(cls, s_package), "Matrix");
    UNPROTECT(1);
    return ok;
}

/* A value kept in the environment that belongs to a wrapper. */
static SEXP owner_value(SEXP obj, SEXP name) {
    SEXP env = PROTECT(Rf_getAttrib(obj, s_finalizer_env));
    SEXP value = binding(env, name);
    UNPROTECT(1);
    return value;
}

/* An object id can be a deferred string, so comparing two can allocate. */
static int same_slot(SEXP x, SEXP y, SEXP name) {
    SEXP a = PROTECT(Rf_getAttrib(x, name)), b = PROTECT(Rf_getAttrib(y, name));
    int same = R_compute_identical(a, b, 0);
    UNPROTECT(2);
    return same;
}

static int same_owner(SEXP env, SEXP obj) {
    SEXP a = PROTECT(binding(env, s_object_id));
    SEXP b = PROTECT(Rf_getAttrib(obj, s_object_id));
    int same = R_compute_identical(a, b, 0);
    UNPROTECT(2);
    return same;
}

/* A cleared table must be resolved again. An unknown key, a changed
 * signature or a method owned by another namespace uses normal dispatch. */
static int matrix_operator(SEXP state, SEXP op, SEXP key) {
    SEXP tables = PROTECT(binding(state, s_matrix_methods));
    SEXP table = PROTECT(binding(tables, op));
    if (!key || TYPEOF(table) != ENVSXP) {
        UNPROTECT(2);
        return 0;
    }
    SEXP method = PROTECT(binding(table, key));
    if (method == R_NilValue) {
        SEXP fn = PROTECT(binding(tables, s_resolve));
        if (TYPEOF(fn) != CLOSXP) {
            UNPROTECT(4);
            return 0;
        }
        SEXP name = PROTECT(Rf_ScalarString(PRINTNAME(op)));
        SEXP sig = PROTECT(Rf_ScalarString(PRINTNAME(key)));
        SEXP call = PROTECT(Rf_lang3(fn, name, sig));
        Rf_eval(call, R_BaseEnv);
        UNPROTECT(5);
        method = PROTECT(binding(table, key));
    }
    int known = matrix_method(tables, method) != R_NilValue;
    UNPROTECT(3);
    return known;
}

/* The caller has validated both shapes and their storage. */
static int rhs_kind(SEXP x, const am_view *v) {
    if (x == R_NilValue) return ARG_MISSING;
    if (Rf_isS4(x)) return v->p == R_NilValue ? ARG_DGE : ARG_DGC;
    if (Rf_getAttrib(x, R_DimSymbol) != R_NilValue) return ARG_MAT;
    return TYPEOF(x) == REALSXP ? ARG_NUM : TYPEOF(x) == INTSXP ? ARG_INT : ARG_LGL;
}

/* Memoize just the wrapper of an actual Matrix-cached default QR.
 * Compare the live slots, not a saved object id: a replacement can
 * share its parent's environment or drop the factors independently.
 * Old Matrix versions without a factor cache never take this path. */
static SEXP sparse_qr_cache(SEXP x, SEXP result, SEXP env, SEXP factors, SEXP cached) {
    if (TYPEOF(env) != ENVSXP || TYPEOF(factors) != VECSXP || !XLENGTH(factors))
        return R_NilValue;
    SEXP keys[] = {s_factors, s_x, s_i, s_p, s_Dim, s_Dimnames, s_preferred_backend,
                   s_precision, R_ClassSymbol};
    const int n = (int) (sizeof(keys) / sizeof(keys[0]));
    if (result == R_NilValue) {
        if (TYPEOF(cached) != VECSXP || XLENGTH(cached) != n + 1) return R_NilValue;
        for (int j = 0; j < n; ++j)
            if (VECTOR_ELT(cached, j) != Rf_getAttrib(x, keys[j])) return R_NilValue;
        result = VECTOR_ELT(cached, n);
    }
    /* Even an in-place edit to the factors list must not revive old QR. */
    if (TYPEOF(result) != VECSXP || !XLENGTH(result)) return R_NilValue;
    SEXP raw = VECTOR_ELT(result, 0);
    R_xlen_t k = 0;
    while (k < XLENGTH(factors) && VECTOR_ELT(factors, k) != raw) ++k;
    if (k == XLENGTH(factors)) return R_NilValue;
    if (cached == R_NilValue) {
        cached = PROTECT(Rf_allocVector(VECSXP, n + 1));
        for (int j = 0; j < n; ++j) SET_VECTOR_ELT(cached, j, Rf_getAttrib(x, keys[j]));
        SET_VECTOR_ELT(cached, n, result);
        Rf_defineVar(s_sparse_qr, cached, env);
        UNPROTECT(1);
    }
    return result;
}

SEXP am_sparse_qr_cache(SEXP x, SEXP result) {
    SEXP env = PROTECT(Rf_getAttrib(x, s_finalizer_env));
    SEXP factors = PROTECT(Rf_getAttrib(x, s_factors));
    SEXP cached = PROTECT(result == R_NilValue ? binding(env, s_sparse_qr) : R_NilValue);
    SEXP ans = sparse_qr_cache(x, result, env, factors, cached);
    UNPROTECT(3);
    return ans;
}

static inline SEXP string_value(SEXP x) {
    return TYPEOF(x) == STRSXP && XLENGTH(x) == 1 ? STRING_ELT(x, 0) : R_NilValue;
}

static inline int cpu_first(SEXP obj) {
    return string_value(Rf_getAttrib(obj, s_preferred_backend)) == name_cpu ||
           string_value(Rf_getAttrib(obj, s_policy)) == name_cpu;
}

/* Only the preferred accelerator and the built-in CPU can be candidates. */
static int single_preference(SEXP state, SEXP policy, SEXP preferred) {
    SEXP session = PROTECT(binding(state, s_default_policy));
    int single = (string_value(policy) == name_auto || R_compute_identical(policy, preferred, 0)) &&
                 (string_value(session) == name_auto || string_value(session) == name_cpu ||
                  R_compute_identical(session, preferred, 0));
    UNPROTECT(1);
    return single;
}

/* Replacing the backend or its supports predicate removes the shortcut.
 * Keep the registry comparison live even when the name is unchanged. */
static SEXP cold_support(SEXP state, SEXP registry, SEXP preferred, SEXP policy) {
    SEXP name = string_value(preferred);
    if (name == R_NilValue || name == NA_STRING || !CHAR(name)[0] ||
        !single_preference(state, policy, preferred)) return R_NilValue;
    SEXP key = name == PRINTNAME(s_mlx) ? s_mlx : Rf_installTrChar(name);
    SEXP table = PROTECT(binding(state, s_cold_support));
    SEXP limits = PROTECT(binding(table, key));
    if (TYPEOF(limits) != VECSXP || XLENGTH(limits) != 5) {
        limits = R_NilValue;
    } else {
        SEXP backend = binding(registry, key);
        if (backend == R_NilValue || backend != VECTOR_ELT(limits, 0)) limits = R_NilValue;
    }
    UNPROTECT(2);
    return limits;
}

/* The limits for an object's own preference and policy. */
static SEXP own_support(SEXP state, SEXP registry, SEXP obj) {
    SEXP preferred = PROTECT(Rf_getAttrib(obj, s_preferred_backend));
    SEXP policy = PROTECT(Rf_getAttrib(obj, s_policy));
    SEXP limits = cold_support(state, registry, preferred, policy);
    UNPROTECT(2);
    return limits;
}

/* Calibration cannot enable a shape that the backend rejects. Respect
 * the backend's explicit override even when the operand is tiny. */
static int dense_cpu(SEXP limits, SEXP op, const am_view *a) {
    if (limits == R_NilValue) return 0;
    SEXP floors = VECTOR_ELT(limits, 1);
    if (TYPEOF(floors) != REALSXP || XLENGTH(floors) != 8) return 0;
    /* Same order as .amatrix_index_cold_support. Missing bounds are NA. */
    int pos = op == s_matmul ? 0 : op == s_crossprod ? 1 : op == s_tcrossprod ? 2 :
              op == s_ewise ? 3 : op == s_rowSums ? 4 : op == s_colSums ? 5 : -1;
    if (pos < 0) return 0;
    double floor = REAL(floors)[pos];
    if (!(a->nr < floor && a->nc < floor)) return 0;
    SEXP flag = VECTOR_ELT(limits, 2);
    return TYPEOF(flag) == SYMSXP && Rf_GetOption1(flag) == R_NilValue;
}

/* Sparse declarations cover only binary products with minimum SpMV and
 * SpMM counts. Leave option overrides and possible GPU wins to the planner. */
static int sparse_cpu(SEXP rule, SEXP obj, SEXP op, SEXP y) {
    if (rule == R_NilValue) return 0;
    SEXP limits = VECTOR_ELT(rule, 3);
    if (TYPEOF(limits) != REALSXP || XLENGTH(limits) != 2) return 0;
    SEXP opts = PROTECT(Rf_getAttrib(limits, R_NamesSymbol));
    int cpu = TYPEOF(opts) == STRSXP && XLENGTH(opts) == 2;
    if (cpu && op != s_ewise && op != s_rowSums && op != s_colSums && y != R_NilValue) {
        SEXP data = Rf_getAttrib(obj, s_x);
        cpu = TYPEOF(data) == REALSXP;
        R_xlen_t size = cpu ? XLENGTH(data) : 0;
        for (int j = 0; cpu && j < 2; ++j) {
            SEXP key = STRING_ELT(opts, j);
            cpu = key != NA_STRING && CHAR(key)[0] && size < REAL(limits)[j] &&
                  Rf_GetOption1(Rf_installTrChar(key)) == R_NilValue;
        }
    }
    UNPROTECT(1);
    return cpu;
}

/* A cold implicit MLX preference can use a second accelerator on a
 * sufficiently wide dense block. Defer discovery, health checks and the
 * more detailed transfer estimate to the R planner. */
static int wide_sparse_product(SEXP state, SEXP sparse, SEXP dense, SEXP op, int right) {
    if ((op != s_matmul && op != s_crossprod && op != s_tcrossprod) ||
        dense == R_NilValue) return 0;
    SEXP owner = Rf_getAttrib(sparse, s_finalizer_env) == R_NilValue ? dense : sparse;
    if (owner_value(owner, s_auto_spmm) == R_NilValue) return 0;
    SEXP dim;
    if (Rf_isS4(dense)) {
        SEXP cls = string_value(Rf_getAttrib(dense, R_ClassSymbol));
        if (cls != cls_dense && cls != cls_dge) return 0;
        dim = Rf_getAttrib(dense, s_Dim);
    } else dim = Rf_getAttrib(dense, R_DimSymbol);
    if (TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2) return 0;
    int width = INTEGER(dim)[right ? (op == s_crossprod) : (op != s_tcrossprod)];
    SEXP limits = PROTECT(binding(state, s_auto_spmm));
    int wide = TYPEOF(limits) == INTSXP && XLENGTH(limits) >= 2 &&
               width >= INTEGER(limits)[right && XLENGTH(limits) >= 3 ? 2 : 1] &&
               XLENGTH(Rf_getAttrib(sparse, s_x)) >= INTEGER(limits)[0];
    UNPROTECT(1);
    return wide;
}

static int same_cold_shape(SEXP shape, SEXP x, SEXP y) {
    if (TYPEOF(shape) != INTSXP || XLENGTH(shape) != 4 || y == R_NilValue) return 0;
    SEXP lhs = Rf_getAttrib(x, s_Dim);
    const int *d = INTEGER(shape);
    if (TYPEOF(lhs) != INTSXP || XLENGTH(lhs) != 2 ||
        INTEGER(lhs)[0] != d[0] || INTEGER(lhs)[1] != d[1]) return 0;
    if (!Rf_isS4(y)) {
        return TYPEOF(y) == REALSXP && Rf_getAttrib(y, R_DimSymbol) == R_NilValue &&
               XLENGTH(y) == d[2] && d[3] == 1;
    }
    /* A single upload can make a self product profitable. */
    if (same_slot(x, y, s_object_id)) return 0;
    SEXP rhs = Rf_getAttrib(y, s_Dim);
    return TYPEOF(rhs) == INTSXP && XLENGTH(rhs) == 2 &&
           INTEGER(rhs)[0] == d[2] && INTEGER(rhs)[1] == d[3];
}

/* The threshold of a saved rule applies and its settings are unchanged. */
static int below_rule(SEXP state, SEXP obj, SEXP op, SEXP y, SEXP preferred, SEXP policy, SEXP rule) {
    if (TYPEOF(rule) != VECSXP || XLENGTH(rule) != 6) return 0;
    if (!R_compute_identical(preferred, VECTOR_ELT(rule, 0), 0) ||
        !single_preference(state, policy, preferred)) return 0;
    SEXP threshold = VECTOR_ELT(rule, 4);
    if (TYPEOF(threshold) != REALSXP || XLENGTH(threshold) != 1) return 0;
    /* Transfer-bound operations have no BLAS- or shape-dependent threshold. */
    if (op == s_rowSums || op == s_colSums || op == s_ewise) {
        if (REAL(threshold)[0] != R_PosInf) return 0;
        /* A cold decision cannot rule out reuse of a later unread MLX
         * result. The driver must confirm its own view type and shape. */
        SEXP data = PROTECT(Rf_getAttrib(obj, s_x));
        int unread = ALTREP(data) && XLENGTH(data) >= 2097152 &&
                     string_is(preferred, "mlx") && DATAPTR_OR_NULL(data) == NULL;
        UNPROTECT(1);
        if (unread) return 0;
    } else {
        SEXP data = Rf_getAttrib(obj, s_x);
        if (TYPEOF(data) != REALSXP ||
            !(XLENGTH(data) < REAL(threshold)[0] || same_cold_shape(VECTOR_ELT(rule, 5), obj, y)) ||
            !R_compute_identical(Rf_GetOption1(opt_blas), VECTOR_ELT(rule, 2), 0) ||
            binding(state, s_host_blas_class) != VECTOR_ELT(rule, 3)) return 0;
    }
    /* R's getOption() can return a duplicate even when unchanged. */
    return R_compute_identical(Rf_GetOption1(opt_min_elements), VECTOR_ELT(rule, 1), 0);
}

/* The planner found no calibration file, and would look in the same place. */
static int calibration_absent(SEXP state) {
    SEXP key = PROTECT(binding(state, s_calibration_absent_key));
    int same = TYPEOF(key) == STRSXP && XLENGTH(key) == 3;
    if (same) {
        SEXP vars = Rf_getAttrib(key, R_NamesSymbol);
        same = TYPEOF(vars) == STRSXP && XLENGTH(vars) == 3;
        for (int j = 0; same && j < 3; ++j) {
            const char *current = getenv(CHAR(STRING_ELT(vars, j)));
            same = !strcmp(current ? current : "", CHAR(STRING_ELT(key, j)));
            /* The first non-empty variable determines the directory. */
            if (current && *current) break;
        }
    }
    UNPROTECT(1);
    return same;
}

/* Reuse a threshold computed by the planner only while all of its
 * dependencies are unchanged. A possible GPU win always goes through the
 * planner, including its availability, health and precision checks. */
static int below_limit(SEXP state, SEXP obj, SEXP op, SEXP y, SEXP preferred, SEXP policy) {
    if (binding(state, s_calibration) != R_NilValue) return 0;
    SEXP rules = PROTECT(binding(state, s_cold_limits));
    SEXP rule = PROTECT(binding(rules, op));
    int below = below_rule(state, obj, op, y, preferred, policy, rule) && calibration_absent(state);
    UNPROTECT(2);
    return below;
}

/* The registry and fallback handlers take the already evaluated object. */
static SEXP call_matrix_handler(SEXP fn, SEXP x) {
    if (TYPEOF(fn) != CLOSXP) Rf_error("invalid amatrix handler");
    PROTECT(fn);
    SEXP arg = PROTECT(Rf_lang2(R_QuoteSymbol, x));
    SEXP call = PROTECT(Rf_lang2(fn, arg));
    SEXP ans = Rf_eval(call, R_BaseEnv);
    UNPROTECT(3);
    return ans;
}

/* Trust a cached registry miss only for the same id and generation. A
 * transpose may still refer to a live source, so leave it to the planner. */
static int host_only(SEXP state, SEXP x, SEXP generation) {
    SEXP env = PROTECT(Rf_getAttrib(x, s_finalizer_env));
    int miss = 0;
    if (TYPEOF(env) == ENVSXP && string_is(Rf_getAttrib(x, s_src_id), "") && same_owner(env, x)) {
        if (binding(env, s_host_only) == generation) {
            miss = 1;
        } else if (binding(env, s_cache_state) == R_NilValue &&
                   (Rf_inherits(x, "adgeMatrix") || Rf_inherits(x, "adgCMatrix"))) {
            /* An intervening upload might belong to an alias or to another
             * matrix. Reuse the registry's lookup and cache a confirmed miss
             * before a general method would materialize a compact Gram result. */
            SEXP lookup = binding(state, s_resident_entry);
            miss = TYPEOF(lookup) == CLOSXP && call_matrix_handler(lookup, x) == R_NilValue &&
                   binding(env, s_host_only) == generation &&
                   binding(state, s_residency_generation) == generation;
        }
    }
    UNPROTECT(1);
    return miss;
}

/* The two CPU references are identical pointers only until the registry is
 * changed. Even a copied list is conservatively sent to the R planner. */
static inline int original_cpu(SEXP state, SEXP registry) {
    SEXP cpu = binding(state, s_builtin_cpu);
    if (cpu == R_NilValue || cpu != binding(registry, s_cpu)) return 0;
    SEXP table = PROTECT(binding(state, s_backend_health));
    SEXP health = binding(table, s_cpu);
    UNPROTECT(1);
    if (health != R_NilValue &&
        (TYPEOF(health) != VECSXP || !XLENGTH(health) ||
         string_value(VECTOR_ELT(health, 0)) != PRINTNAME(s_healthy))) return 0;
    return 1;
}

/* The registry entry named by a device cache, or R_NilValue. */
static SEXP registry_entry(SEXP state, SEXP cache) {
    SEXP key = PROTECT(binding(cache, s_registry_key));
    SEXP registry = PROTECT(binding(state, s_residency));
    SEXP entry = TYPEOF(key) == SYMSXP ? binding(registry, key) : R_NilValue;
    UNPROTECT(2);
    return entry;
}

/* The registry entry must still own this exact cache, including after
 * release, rebind, or serialization. Never force a lazy host vector. */
static SEXP margin_entry(SEXP state, SEXP obj, const am_view *a) {
    if (a->p != R_NilValue || !a->nr || !a->nc ||
        string_value(Rf_getAttrib(obj, s_policy)) != name_auto ||
        string_value(binding(state, s_default_policy)) != name_auto) return R_NilValue;
    SEXP env = PROTECT(Rf_getAttrib(obj, s_finalizer_env));
    SEXP cache = PROTECT(binding(env, s_cache_state));
    SEXP entry = TYPEOF(cache) == ENVSXP && same_owner(env, obj) ?
                 registry_entry(state, cache) : R_NilValue;
    /* .amatrix_bind_resident stores backend, resident_key, sparse, cache_state. */
    if (TYPEOF(entry) != VECSXP || XLENGTH(entry) != 4 || VECTOR_ELT(entry, 3) != cache ||
        Rf_asLogical(VECTOR_ELT(entry, 2)) != FALSE) entry = R_NilValue;
    UNPROTECT(2);
    return entry;
}

/* Called only after view() has excluded deferred and modified data. */
static SEXP cached_margin_entry(SEXP state, SEXP registry, SEXP obj, const am_view *a) {
    if (ALTREP(a->data)) return R_NilValue;
    SEXP entry = PROTECT(margin_entry(state, obj, a)), found = R_NilValue;
    if (entry != R_NilValue &&
        Rf_asLogical(binding(VECTOR_ELT(entry, 3), s_host_cache_valid)) == TRUE &&
        owner_value(obj, s_host_view) == R_NilValue) {
        SEXP policy = PROTECT(Rf_getAttrib(obj, s_policy));
        SEXP rule = PROTECT(cold_support(state, registry, VECTOR_ELT(entry, 0), policy));
        if (rule != R_NilValue) {
            SEXP max = VECTOR_ELT(rule, 4), flag = VECTOR_ELT(rule, 2);
            if (TYPEOF(max) == REALSXP && XLENGTH(max) == 1 && XLENGTH(a->data) <= REAL(max)[0] &&
                TYPEOF(flag) == SYMSXP && Rf_GetOption1(flag) == R_NilValue) found = entry;
        }
        UNPROTECT(2);
    }
    UNPROTECT(1);
    return found;
}

/* No candidate accelerator can take this shape under the caller's
 * preference and policy, or under those of a sparse right operand. */
static int supported_cpu(SEXP state, SEXP registry, SEXP obj, SEXP op, SEXP y,
                         const am_view *a, SEXP preferred, SEXP policy) {
    SEXP rule;
    int cpu;
    if (a->p == R_NilValue && Rf_isS4(y)) {
        SEXP cls = string_value(Rf_getAttrib(y, R_ClassSymbol));
        if (cls == cls_sparse || cls == cls_dgc) {
            if (wide_sparse_product(state, y, obj, op, 1)) return 0;
            rule = PROTECT(cls == cls_dgc ? cold_support(state, registry, preferred, policy) :
                                            own_support(state, registry, y));
            cpu = sparse_cpu(rule, y, op, obj);
            UNPROTECT(1);
            return cpu;
        }
    }
    if (a->p != R_NilValue && wide_sparse_product(state, obj, y, op, 0)) return 0;
    rule = PROTECT(cold_support(state, registry, preferred, policy));
    cpu = a->p != R_NilValue ? sparse_cpu(rule, obj, op, y) :
          dense_cpu(rule, op, a) || below_limit(state, obj, op, y, preferred, policy);
    UNPROTECT(1);
    return cpu;
}

/* The caller has confirmed the built-in CPU driver with original_cpu(), and
 * protects the registry and the generation. */
static int unbound_cpu(SEXP state, SEXP registry, SEXP generation, SEXP obj, SEXP op, SEXP y,
                       const am_view *a) {
    /* Even a copy of an object can have a live binding under its id. */
    if (generation != R_NilValue) {
        if (TYPEOF(generation) != ENVSXP) return 0;
        if (!host_only(state, obj, generation))
            return a && (op == s_rowSums || op == s_colSums) &&
                   cached_margin_entry(state, registry, obj, a) != R_NilValue;
        if (obj != y && Rf_isS4(y)) {
            SEXP cls = string_value(Rf_getAttrib(y, R_ClassSymbol));
            if (cls != cls_dge && cls != cls_dgc && !host_only(state, y, generation))
                return 0;
        }
    }
    /* Host reads and column extraction have no device implementation. */
    if (a == NULL) return 1;
    SEXP preferred = Rf_getAttrib(obj, s_preferred_backend);
    if (string_value(preferred) == name_cpu) return 1;
    PROTECT(preferred);
    SEXP policy = PROTECT(Rf_getAttrib(obj, s_policy));
    int cpu = string_value(policy) == name_cpu ||
              supported_cpu(state, registry, obj, op, y, a, preferred, policy);
    UNPROTECT(2);
    return cpu;
}

static int builtin_cpu(SEXP state, SEXP obj, SEXP op, SEXP y, const am_view *a) {
    /* During diagnostics let the R dispatcher record the completed
     * operation. Planned CPU work still uses the original kernel. */
    if (a && binding(state, s_execution) != R_NilValue) return 0;
    if (a == NULL && !Rf_isS4(obj)) return 0;
    SEXP registry = PROTECT(binding(state, s_backends));
    int cpu = original_cpu(state, registry);
    if (cpu) {
        SEXP generation = PROTECT(binding(state, s_residency_generation));
        cpu = unbound_cpu(state, registry, generation, obj, op, y, a);
        UNPROTECT(1);
    }
    UNPROTECT(1);
    return cpu;
}

/* Do not trust slot lengths, even on S4 objects. All compressed indices
 * are checked before they can be used as addresses. */
static inline int matrix_slots(SEXP obj, am_view *v, int sparse) {
    v->dim = Rf_getAttrib(obj, s_Dim);
    v->names = Rf_getAttrib(obj, s_Dimnames);
    v->data = Rf_getAttrib(obj, s_x);
    if (TYPEOF(v->dim) != INTSXP || XLENGTH(v->dim) != 2 ||
        TYPEOF(v->names) != VECSXP || XLENGTH(v->names) != 2 ||
        TYPEOF(v->data) != REALSXP) return 0;
    const int *dimensions = INTEGER(v->dim);
    v->nr = dimensions[0];
    v->nc = dimensions[1];
    if (v->nr < 0 || v->nc < 0) return 0;
    v->i = v->p = R_NilValue;
    if (!sparse)
        return (double) v->nr * v->nc == XLENGTH(v->data);
    v->i = Rf_getAttrib(obj, s_i);
    v->p = Rf_getAttrib(obj, s_p);
    if (TYPEOF(v->p) != INTSXP || XLENGTH(v->p) != (R_xlen_t) v->nc + 1 ||
        TYPEOF(v->i) != INTSXP || XLENGTH(v->i) != XLENGTH(v->data) ||
        XLENGTH(v->i) > INT_MAX) return 0;
    const int *p = INTEGER(v->p);
    return p[0] == 0 && p[v->nc] == XLENGTH(v->i);
}

static int wrapped_slots(SEXP obj, am_view *v) {
    if (!Rf_isS4(obj)) return 0;
    SEXP cls = string_value(Rf_getAttrib(obj, R_ClassSymbol));
    int sparse = cls == cls_sparse;
    return (sparse || cls == cls_dense) && matrix_slots(obj, v, sparse);
}

static int current_host(SEXP obj) {
    SEXP env = PROTECT(Rf_getAttrib(obj, s_finalizer_env));
    int current = TYPEOF(env) == ENVSXP &&
        !(R_existsVarInFrame(env, s_host_deferred) && binding(env, s_host_deferred) != R_NilValue);
    /* Eviction or deserialization can leave a stale slot even when the
     * registry is empty. Only the materializer may resolve a device write. */
    if (current && R_existsVarInFrame(env, s_cache_state)) {
        SEXP cache = PROTECT(binding(env, s_cache_state));
        current = cache == R_NilValue || Rf_asLogical(binding(cache, s_modified)) != TRUE;
        UNPROTECT(1);
    }
    UNPROTECT(1);
    return current;
}

static int view(SEXP obj, am_view *v) {
    return wrapped_slots(obj, v) && current_host(obj);
}

SEXP am_cached_margin(SEXP state, SEXP x) {
    am_view a;
    SEXP registry = PROTECT(binding(state, s_backends));
    int cached = view(x, &a) && original_cpu(state, registry) &&
                 cached_margin_entry(state, registry, x, &a) != R_NilValue;
    UNPROTECT(1);
    return Rf_ScalarLogical(cached);
}

/* Only the opt-in, class-preserving scope can accelerate two unwrapped
 * operands. Never borrow a subclass, a device binding or a structure
 * whose triangular/diagonal interpretation differs from general storage. */
static int matrix_view(SEXP obj, am_view *v) {
    if (!Rf_isS4(obj)) return 0;
    SEXP cls = Rf_getAttrib(obj, R_ClassSymbol);
    int sparse = string_value(cls) == cls_dgc;
    return (sparse || string_value(cls) == cls_dge) &&
           from_matrix(cls) && matrix_slots(obj, v, sparse);
}

/* The preference and policy of the scope select the CPU. A wide sparse
 * product may select a second driver, so leave that to the planner. */
static int route_cpu(SEXP state, SEXP registry, SEXP preferred, SEXP policy,
                     SEXP x, SEXP y, SEXP op, const am_view *a) {
    if (string_value(preferred) == name_cpu) return 1;
    int right = Rf_isS4(y) && string_value(Rf_getAttrib(y, R_ClassSymbol)) == cls_dgc;
    int sparse = a->p != R_NilValue || right;
    if (sparse && string_value(policy) == name_auto && string_is(preferred, "mlx") &&
        (op == s_matmul || op == s_crossprod || op == s_tcrossprod)) {
        R_xlen_t size = XLENGTH(Rf_getAttrib(right ? y : x, s_x));
        SEXP limits = binding(state, s_auto_spmm);
        if (TYPEOF(limits) == INTSXP && XLENGTH(limits) && size >= INTEGER(limits)[0]) return 0;
    }
    SEXP rule = PROTECT(cold_support(state, registry, preferred, policy));
    int cpu = sparse ? sparse_cpu(rule, right ? y : x, op, right ? x : y) :
              dense_cpu(rule, op, a) || below_limit(state, x, op, y, preferred, policy);
    UNPROTECT(1);
    return cpu;
}

/* A scope has one preference, just like the inputs in a wrapped block.
 * Return to R for the full planner if an accelerator can participate. */
static int matrix_cpu(SEXP state, SEXP route, SEXP x, SEXP y, SEXP op, const am_view *a) {
    if (binding(state, s_execution) != R_NilValue) return 0;
    SEXP registry = PROTECT(binding(state, s_backends));
    int cpu = original_cpu(state, registry) && TYPEOF(route) == VECSXP && XLENGTH(route) == 3 &&
              route_cpu(state, registry, VECTOR_ELT(route, 0), VECTOR_ELT(route, 1), x, y, op, a);
    UNPROTECT(1);
    return cpu;
}

/* Only exact double general-storage classes may bypass coercion. Shape
 * and storage are checked as for wrappers. No pointer survives the call.
 * Ambiguous outer products and release-specific promotions stay in R. */
static int plain_operand(SEXP x, am_view *v, int row, int vector) {
    if (Rf_isS4(x)) {
        SEXP cls = string_value(Rf_getAttrib(x, R_ClassSymbol));
        if (cls != cls_dge && cls != cls_dgc) return 0;
        return matrix_slots(x, v, cls == cls_dgc);
    }
    if (Rf_isObject(x) ||
        (TYPEOF(x) != REALSXP && TYPEOF(x) != INTSXP && TYPEOF(x) != LGLSXP)) return 0;
    SEXP dim = Rf_getAttrib(x, R_DimSymbol);
    if (dim == R_NilValue) {
        if (!vector || XLENGTH(x) > INT_MAX) return 0;
        int len = (int)XLENGTH(x);
        *v = (am_view) {row ? 1 : len, row ? len : 1, x, R_NilValue, R_NilValue,
                        R_NilValue, R_NilValue};
        return 1;
    }
    if (TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2) return 0;
    int m = INTEGER(dim)[0], n = INTEGER(dim)[1];
    if (m < 0 || n < 0 || (double)m * n != XLENGTH(x)) return 0;
    PROTECT(dim);
    SEXP dn = Rf_getAttrib(x, R_DimNamesSymbol);
    UNPROTECT(1);
    if (dn != R_NilValue && (TYPEOF(dn) != VECSXP || XLENGTH(dn) != 2)) return 0;
    *v = (am_view) {m, n, x, dim, dn, R_NilValue, R_NilValue};
    return 1;
}

/* An ordinary left operand would inherit the right wrapper's policy.
 * Use the left shape for a dense kernel, or the sparse operand's own
 * support limits when the planner would transpose a dense × sparse
 * product. Large or uncertain shapes go to the ordinary planner. */
static int plain_left_cpu(SEXP state, SEXP x, SEXP y, SEXP op,
                          const am_view *a, const am_view *b) {
    if (!builtin_cpu(state, y, op, R_NilValue, NULL)) return 0;
    if (cpu_first(y)) return 1;
    if (a->p != R_NilValue ? wide_sparse_product(state, x, y, op, 0) :
        b->p != R_NilValue && wide_sparse_product(state, y, x, op, 1)) return 0;
    SEXP registry = PROTECT(binding(state, s_backends));
    SEXP rule = PROTECT(own_support(state, registry, y));
    int cpu = a->p != R_NilValue ? sparse_cpu(rule, x, op, y) :
              b->p != R_NilValue ? sparse_cpu(rule, y, op, x) : dense_cpu(rule, op, a);
    UNPROTECT(2);
    return cpu;
}

static R_altrep_class_t serial_class;

static SEXP format_id(SEXP session, double next) {
    /* Keep the same session:am:decimal format without a printf call per
     * result. The counter needs at most 16 digits. */
    char buf[160], *end = buf + sizeof(buf), *p = end;
    unsigned long long serial = (unsigned long long) next;
    do {
        *--p = (char) ('0' + serial % 10);
        serial /= 10;
    } while (serial);
    p -= 4;
    memcpy(p, ":am:", 4);
    const char *prefix = CHAR(STRING_ELT(session, 0));
    size_t n = strlen(prefix);
    if (n >= (size_t) (p - buf)) Rf_error("invalid amatrix session id");
    p -= n;
    memcpy(p, prefix, n);
    return Rf_ScalarString(Rf_mkCharLen(p, (int) (end - p)));
}

/* Many CPU results never become registry keys. Reserve the serial number
 * immediately but intern the corresponding R string only on first use. */
static SEXP serial_value(SEXP x) {
    SEXP value = R_altrep_data2(x);
    if (TYPEOF(value) != STRSXP) {
        value = PROTECT(format_id(R_altrep_data1(x), REAL(value)[0]));
        R_set_altrep_data2(x, value);
        UNPROTECT(1);
    }
    return value;
}

static R_xlen_t serial_length(SEXP x) { return 1; }

static SEXP serial_element(SEXP x, R_xlen_t i) {
    return STRING_ELT(serial_value(x), i);
}

static void serial_assign(SEXP x, R_xlen_t i, SEXP v) {
    SET_STRING_ELT(serial_value(x), i, v);
}

static void *serial_pointer(SEXP x, Rboolean write) {
    /* The value is always an ordinary string vector owned by this object,
     * so its read pointer is also its storage. R has no writable string
     * pointer in its API before 4.6. */
    return (void *) STRING_PTR_RO(serial_value(x));
}

static const void *serial_peek(SEXP x) {
    SEXP value = R_altrep_data2(x);
    return TYPEOF(value) == STRSXP ? DATAPTR_RO(value) : NULL;
}

void am_serial_init(DllInfo *dll) {
    serial_class = R_make_altstring_class("object_id", "amatrix", dll);
    R_set_altrep_Length_method(serial_class, serial_length);
    R_set_altstring_Elt_method(serial_class, serial_element);
    R_set_altstring_Set_elt_method(serial_class, serial_assign);
    R_set_altvec_Dataptr_method(serial_class, serial_pointer);
    R_set_altvec_Dataptr_or_null_method(serial_class, serial_peek);
}

/* One counter is shared by R constructors and kernel outputs. A double
 * keeps the identity unique beyond the signed 32-bit integer limit. */
SEXP am_object_id(SEXP state) {
    /* Allocate before reading the previous serial. Allocation can run R
     * finalizers that construct their own objects. */
    SEXP value = PROTECT(Rf_allocVector(REALSXP, 1));
    SEXP session = PROTECT(binding(state, s_session_id));
    SEXP count = binding(state, s_object_counter);
    if (TYPEOF(session) != STRSXP || XLENGTH(session) != 1 ||
        !(TYPEOF(count) == REALSXP || TYPEOF(count) == INTSXP) || XLENGTH(count) != 1)
        Rf_error("invalid amatrix session state");
    double next = Rf_asReal(count) + 1.0;
    if (!R_FINITE(next) || next < 1 || next >= 9007199254740992.0)
        Rf_error("amatrix identity counter exhausted");
    REAL(value)[0] = next;
    if (!ALTREP(session) && LENGTH(STRING_ELT(session, 0)) < 140) {
        Rf_defineVar(s_object_counter, value, state);
        SEXP id = R_new_altrep(serial_class, session, value);
        UNPROTECT(2);
        return id;
    }
    /* Validate unusual prefixes eagerly, before advancing the counter. */
    SEXP id = PROTECT(format_id(session, next));
    Rf_defineVar(s_object_counter, value, state);
    UNPROTECT(3);
    return id;
}

/* Start from an empty prototype so factors, external attributes, authorship
 * and deferred state never leak from the input. Caller protects all slots. */
static SEXP new_identity(SEXP state, SEXP proto) {
    if (!Rf_isS4(proto)) return R_NilValue;
    SEXP result = PROTECT(Rf_shallow_duplicate(proto));
    SEXP id = PROTECT(am_object_id(state));
    SEXP env = PROTECT(R_NewEnv(R_EmptyEnv, FALSE, 0));
    Rf_defineVar(s_object_id, id, env);
    /* As in .amatrix_make_finalizer_env, the freshly minted id cannot
     * own a pre-existing binding. An upload changes the generation. */
    SEXP generation = binding(state, s_residency_generation);
    if (TYPEOF(generation) == ENVSXP) Rf_defineVar(s_host_only, generation, env);
    Rf_setAttrib(result, s_object_id, id);
    Rf_setAttrib(result, s_finalizer_env, env);
    UNPROTECT(3);
    return result;
}

static SEXP wrap(SEXP state, SEXP data, SEXP dim, SEXP names, SEXP i, SEXP p,
                 SEXP preferred, SEXP policy, SEXP precision, SEXP src_id) {
    SEXP proto = PROTECT(binding(state, p == R_NilValue ? s_dense_prototype : s_sparse_prototype));
    SEXP result = PROTECT(new_identity(state, proto));
    if (result == R_NilValue) {
        UNPROTECT(2);
        return R_NilValue;
    }
    Rf_setAttrib(result, s_preferred_backend, preferred);
    Rf_setAttrib(result, s_policy, policy);
    Rf_setAttrib(result, s_precision, precision);
    if (src_id != R_NilValue) Rf_setAttrib(result, s_src_id, src_id);
    Rf_setAttrib(result, s_Dim, dim);
    Rf_setAttrib(result, s_Dimnames, names);
    Rf_setAttrib(result, s_x, data);
    if (p != R_NilValue) {
        Rf_setAttrib(result, s_i, i);
        Rf_setAttrib(result, s_p, p);
    }
    UNPROTECT(2);
    return result;
}

SEXP am_cpu_wrap(SEXP state, SEXP from, SEXP data, SEXP dim, SEXP names, SEXP i, SEXP p) {
    if (from == R_NilValue)
        return am_matrix_result(state, data, dim, names, i, p, 0, R_NilValue);
    SEXP preferred = PROTECT(Rf_getAttrib(from, s_preferred_backend));
    SEXP policy = PROTECT(Rf_getAttrib(from, s_policy));
    SEXP precision = PROTECT(Rf_getAttrib(from, s_precision));
    SEXP ans = PROTECT(wrap(state, data, dim, names, i, p, preferred, policy, precision, R_NilValue));
    if (ans != R_NilValue && (p != R_NilValue || string_value(preferred) != name_cpu)) {
        SEXP automatic = PROTECT(owner_value(from, s_auto_spmm));
        if (automatic != R_NilValue)
            Rf_defineVar(s_auto_spmm, automatic, Rf_getAttrib(ans, s_finalizer_env));
        UNPROTECT(1);
    }
    UNPROTECT(4);
    return ans;
}

static int scalar_string(SEXP x) {
    return TYPEOF(x) == STRSXP && XLENGTH(x) == 1 && !Rf_isObject(x) &&
           STRING_ELT(x, 0) != NA_STRING;
}

static int allowed(SEXP x, SEXP choices) {
    if (!scalar_string(x) || TYPEOF(choices) != STRSXP) return 0;
    for (R_xlen_t i = 0; i < XLENGTH(choices); ++i)
        if (STRING_ELT(x, 0) == STRING_ELT(choices, i)) return 1;
    return 0;
}

#ifdef AM_CSC_NEON
/* Compare 24 consecutive pairs using 25 rows. Reuse the previous four
 * rows and shift by one lane to get their neighbours. The last load
 * ends exactly at row 24. Keep this in the loop so several groups of
 * comparisons can overlap without a function call per 24 entries. */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline))
#endif
static inline uint32x4_t check_rows24(uint32x4_t bad, const int *p) {
    int32x4_t current = vld1q_s32(p);
    for (int k = 4; k < 24; k += 4) {
        int32x4_t next = vld1q_s32(p + k);
        bad = vorrq_u32(bad, vcgeq_s32(current, vextq_s32(current, next, 1)));
        current = next;
    }
    return vorrq_u32(bad, vcgeq_s32(current, vld1q_s32(p + 21)));
}

static inline uint32x4_t check_rows4(uint32x4_t bad, const int *p) {
    return vorrq_u32(bad, vcgeq_s32(vld1q_s32(p), vld1q_s32(p + 1)));
}
#endif

/* External inputs require stricter checks than trusted kernel outputs.
 * Accept only canonical, factor-free storage. For any unusual slots leave
 * validity and diagnostics to the installed Matrix classes in R. */
static int canonical_storage(SEXP data, SEXP dim, SEXP names, SEXP factors, SEXP i, SEXP p) {
    if (TYPEOF(data) != REALSXP || Rf_isObject(data) ||
        TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2 || Rf_isObject(dim) ||
        TYPEOF(names) != VECSXP || XLENGTH(names) != 2 || Rf_isObject(names) ||
        TYPEOF(factors) != VECSXP || XLENGTH(factors) || Rf_isObject(factors) ||
        Rf_getAttrib(factors, R_NamesSymbol) != R_NilValue) return 0;
    SEXP labels = Rf_getAttrib(names, R_NamesSymbol);
    if (labels != R_NilValue && (TYPEOF(labels) != STRSXP || XLENGTH(labels) != 2 ||
                                 Rf_isObject(labels))) return 0;
    int m = INTEGER(dim)[0], n = INTEGER(dim)[1];
    if (m < 0 || n < 0) return 0;
    for (int j = 0; j < 2; ++j) {
        SEXP dn = VECTOR_ELT(names, j);
        if (dn != R_NilValue && (TYPEOF(dn) != STRSXP || Rf_isObject(dn) ||
                                 XLENGTH(dn) != INTEGER(dim)[j])) return 0;
    }
    if (p == R_NilValue) {
        if (i != R_NilValue || XLENGTH(data) != (double) m * n) return 0;
    } else {
        if (TYPEOF(i) != INTSXP || TYPEOF(p) != INTSXP || Rf_isObject(i) || Rf_isObject(p) ||
            XLENGTH(p) != (R_xlen_t) n + 1 || XLENGTH(i) != XLENGTH(data) ||
            XLENGTH(i) > INT_MAX) return 0;
        const int *col = INTEGER(p), *row = INTEGER(i);
        int nnz = (int) XLENGTH(i);
        if (col[0] != 0 || col[n] != nnz) return 0;
#ifdef AM_CSC_NEON
        uint32x4_t unordered = vdupq_n_u32(0);
#endif
        for (int j = 0; j < n; ++j) {
            int start = col[j], end = col[j+1];
            if (end < start || end > nnz) return 0;
            if (end == start) continue;
            /* A strictly increasing column is in bounds if its two
             * endpoints are. Check adjacent pairs independently so the
             * compiler can verify several indices per instruction. */
            if (row[start] < 0 || row[end-1] >= m) return 0;
#ifdef AM_CSC_NEON
            /* Overlap the last block to cover the tail without reading
             * across a column boundary or past the end of the row slot. */
            if (end - start > 24) {
                for (int k = start; k < end - 25; k += 24)
                    unordered = check_rows24(unordered, row + k);
                unordered = check_rows24(unordered, row + (end - 25));
                continue;
            }
            if (end - start > 4) {
                for (int k = start; k < end - 5; k += 4)
                    unordered = check_rows4(unordered, row + k);
                unordered = check_rows4(unordered, row + (end - 5));
                continue;
            }
#endif
            int bad = 0;
            for (int k = start + 1; k < end; ++k) bad |= row[k] <= row[k-1];
            if (bad) return 0;
        }
#ifdef AM_CSC_NEON
        if (vmaxvq_u32(unordered)) return 0;
#endif
    }
    return 1;
}

SEXP am_adopt_checked(SEXP state, SEXP data, SEXP dim, SEXP names, SEXP factors,
                      SEXP i, SEXP p, SEXP preferred, SEXP policy, SEXP precision, SEXP src_id) {
    if (!scalar_string(preferred) || !scalar_string(src_id) ||
        !allowed(policy, binding(state, s_policies)) ||
        !allowed(precision, binding(state, s_precisions)) ||
        !canonical_storage(data, dim, names, factors, i, p)) return R_NilValue;
    return wrap(state, data, dim, names, i, p, preferred, policy, precision, src_id);
}

/* A named scope already chose its device for this group of inputs. Check
 * every slot before creating any identities, so cached factors and mixed
 * inputs can still use the individual constructors in the original order. */
static int scope_slots(SEXP x, am_view *v) {
    if (!Rf_isS4(x)) return 0;
    SEXP cls = Rf_getAttrib(x, R_ClassSymbol);
    /* The R scope also passes existing wrappers through unchanged. The
     * shallow copy already has their slots, policy and residency owner. */
    if (string_value(cls) == cls_dense || string_value(cls) == cls_sparse) {
        v->data = R_NilValue;
        return 1;
    }
    int sparse = string_value(cls) == cls_dgc;
    if ((!sparse && string_value(cls) != cls_dge) || !from_matrix(cls)) return 0;
    v->data = Rf_getAttrib(x, s_x);
#if R_VERSION >= R_Version(4, 5, 0)
    if (ANY_ATTRIB(v->data)) return 0;
#else
    if (ATTRIB(v->data) != R_NilValue) return 0;
#endif
    v->dim = Rf_getAttrib(x, s_Dim);
    v->names = Rf_getAttrib(x, s_Dimnames);
    v->i = sparse ? Rf_getAttrib(x, s_i) : R_NilValue;
    v->p = sparse ? Rf_getAttrib(x, s_p) : R_NilValue;
    if (sparse && v->p == R_NilValue) return 0;
    SEXP factors = PROTECT(Rf_getAttrib(x, s_factors));
    int ok = canonical_storage(v->data, v->dim, v->names, factors, v->i, v->p);
    UNPROTECT(1);
    return ok;
}

/* Small base matrices need fresh, attribute-free double storage. Use
 * the protected output list to own each copy while validating the rest
 * of the batch. Large and deferred inputs keep the R constructor's views. */
static int scope_base(SEXP state, SEXP x, SEXP out, int j, am_view *v) {
    if (Rf_isObject(x) || (TYPEOF(x) != REALSXP && TYPEOF(x) != INTSXP) ||
        ALTREP(x) || !Rf_isMatrix(x) || XLENGTH(x) >= 2048) return 0;
    v->dim = Rf_getAttrib(x, R_DimSymbol);
#if R_VERSION >= R_Version(4, 5, 0)
    if (ANY_ATTRIB(v->dim)) return 0;
#else
    if (ATTRIB(v->dim) != R_NilValue) return 0;
#endif
    SEXP proto = PROTECT(binding(state, s_dense_prototype));
    v->names = Rf_getAttrib(x, R_DimNamesSymbol);
    if (v->names == R_NilValue) v->names = Rf_getAttrib(proto, s_Dimnames);
    v->i = v->p = R_NilValue;
    R_xlen_t n = XLENGTH(x);
    v->data = PROTECT(Rf_allocVector(REALSXP, n));
    SET_VECTOR_ELT(out, j, v->data);
    UNPROTECT(1);
    double *data = REAL(v->data);
    if (TYPEOF(x) == REALSXP) {
        if (n) memcpy(data, REAL_RO(x), n * sizeof(double));
    } else {
        const int *src = INTEGER(x);
        for (R_xlen_t k = 0; k < n; ++k)
            data[k] = src[k] == NA_INTEGER ? NA_REAL : (double) src[k];
    }
    SEXP factors = PROTECT(Rf_getAttrib(proto, s_factors));
    int ok = canonical_storage(v->data, v->dim, v->names, factors, R_NilValue, R_NilValue);
    UNPROTECT(2);
    return ok;
}

SEXP am_scope_matrix(SEXP state, SEXP x, SEXP preferred, SEXP policy,
                     SEXP precision, SEXP min_nnz) {
    if (!scalar_string(preferred) || !allowed(policy, binding(state, s_policies)) ||
        !allowed(precision, binding(state, s_precisions))) return R_NilValue;
    int group = TYPEOF(x) == VECSXP && !Rf_isS4(x);
    R_xlen_t n = group ? XLENGTH(x) : 1;
    am_view local[8];
    if (n > INT_MAX) return R_NilValue;
    am_view *slots = n <= 8 ? local : (am_view *)R_alloc((size_t)n, sizeof(am_view));
    SEXP out = PROTECT(group ? Rf_shallow_duplicate(x) : x);
    for (R_xlen_t j = 0; j < n; ++j) {
        SEXP src = group ? VECTOR_ELT(x, j) : x;
        if (!scope_slots(src, slots + j) &&
            (!group || !scope_base(state, src, out, (int) j, slots + j))) {
            UNPROTECT(1);
            return R_NilValue;
        }
    }

    int automatic = string_is(preferred, "mlx") && string_is(policy, "auto") &&
                    string_is(precision, "fast");
    for (R_xlen_t j = 0; j < n; ++j) {
        const am_view *v = slots + j;
        if (v->data == R_NilValue) continue;
        SEXP obj = PROTECT(wrap(state, v->data, v->dim, v->names, v->i, v->p,
                                preferred, policy, precision, R_NilValue));
        if (obj == R_NilValue) {
            UNPROTECT(2);
            return R_NilValue;
        }
        if (automatic && (v->p == R_NilValue ||
                          (min_nnz != R_NilValue && XLENGTH(v->data) >= Rf_asReal(min_nnz)))) {
            SEXP enabled = PROTECT(Rf_ScalarLogical(TRUE));
            Rf_defineVar(s_auto_spmm, enabled, Rf_getAttrib(obj, s_finalizer_env));
            UNPROTECT(1);
        }
        if (!group) {
            UNPROTECT(2);
            return obj;
        }
        SET_VECTOR_ELT(out, j, obj);
        UNPROTECT(1);
    }
    UNPROTECT(1);
    return out;
}

/* A strict automatic session or a CPU pin never needs device discovery.
 * Defer attributed settings to identical() in the ordinary R planner. */
SEXP am_scope_cpu(SEXP state, SEXP inputs) {
    SEXP policy = PROTECT(binding(state, s_default_policy));
    SEXP precision = PROTECT(binding(state, s_default_precision));
    SEXP answer = R_NilValue;
    int plain = TYPEOF(inputs) == VECSXP && scalar_string(policy) && scalar_string(precision);
#if R_VERSION >= R_Version(4, 5, 0)
    plain = plain && !ANY_ATTRIB(policy) && !ANY_ATTRIB(precision);
#else
    plain = plain && ATTRIB(policy) == R_NilValue && ATTRIB(precision) == R_NilValue;
#endif
    if (plain && (string_value(policy) == name_cpu ||
                  (string_value(policy) == name_auto && string_is(precision, "strict")))) {
        SEXP preferred = PROTECT(Rf_ScalarString(name_cpu));
        answer = am_scope_matrix(state, inputs, preferred, policy, precision, R_NilValue);
        UNPROTECT(1);
    }
    UNPROTECT(2);
    return answer;
}

/* Return an exact Matrix object without a second wrapper or identity.
 * Explicit as() used to call new(), so require the same canonical storage
 * as the public constructors. Ordinary host reads preserve cached factors
 * and never need a second scan of the compressed row indices. */
SEXP am_cpu_materialize(SEXP state, SEXP x, SEXP checked) {
    am_view a;
    if (!view(x, &a)) return R_NilValue;
    if (a.p == R_NilValue) {
        SEXP env = PROTECT(Rf_getAttrib(x, s_finalizer_env));
        int viewed = R_existsVarInFrame(env, s_host_view);
        UNPROTECT(1);
        if (viewed || !builtin_cpu(state, x, R_NilValue, R_NilValue, NULL)) return R_NilValue;
    }
    SEXP factors = PROTECT(Rf_getAttrib(x, s_factors)), ans = R_NilValue;
    if (TYPEOF(factors) == VECSXP &&
        (Rf_asLogical(checked) == FALSE ||
         canonical_storage(a.data, a.dim, a.names, factors, a.i, a.p)))
        ans = am_matrix_result(state, a.data, a.dim, a.names, a.i, a.p, 0, factors);
    UNPROTECT(1);
    return ans;
}

SEXP am_matrix_result(SEXP state, SEXP data, SEXP dim, SEXP names, SEXP i, SEXP p,
                      int symmetric, SEXP factors) {
    SEXP key = p == R_NilValue ? (symmetric ? s_dpo_prototype : s_dge_prototype)
                               : (symmetric ? s_dsc_prototype : s_dgc_prototype);
    SEXP proto = binding(state, key);
    if (!Rf_isS4(proto)) return R_NilValue;
    SEXP out = PROTECT(Rf_shallow_duplicate(proto));
    Rf_setAttrib(out, s_Dim, dim);
    Rf_setAttrib(out, s_Dimnames, names);
    Rf_setAttrib(out, s_x, data);
    if (factors != R_NilValue) Rf_setAttrib(out, s_factors, factors);
    if (p != R_NilValue) {
        Rf_setAttrib(out, s_i, i);
        Rf_setAttrib(out, s_p, p);
    }
    UNPROTECT(1);
    return out;
}

/* Keep tiny results allocation-only. Large results cannot crowd out
 * frequently reused workspaces or reserve more memory than the cap. */
static SEXP alloc_output(SEXP state, R_xlen_t n, int *reused) {
    if (n < 65536 || n > 1048576) {
        if (reused) *reused = 0;
        return Rf_allocVector(REALSXP, n);
    }
    SEXP pool = PROTECT(binding(state, s_cpu_buffers));
    SEXP out = am_buffer_acquire(pool, n, reused);
    UNPROTECT(1);
    return out;
}

SEXP am_cpu_alloc(SEXP state, R_xlen_t n) {
    return alloc_output(state, n, NULL);
}

static SEXP shape(int m, int n) {
    SEXP dims = Rf_allocVector(INTSXP, 2);
    INTEGER(dims)[0] = m;
    INTEGER(dims)[1] = n;
    return dims;
}

static SEXP reversed_axes(SEXP names) {
    if (TYPEOF(names) != VECSXP || XLENGTH(names) != 2 || Rf_isObject(names))
        return R_NilValue;
    SEXP labels = PROTECT(Rf_getAttrib(names, R_NamesSymbol));
    if (labels != R_NilValue && (TYPEOF(labels) != STRSXP || XLENGTH(labels) != 2)) {
        UNPROTECT(1);
        return R_NilValue;
    }
    SEXP dn = PROTECT(Rf_allocVector(VECSXP, 2));
    SET_VECTOR_ELT(dn, 0, VECTOR_ELT(names, 1));
    SET_VECTOR_ELT(dn, 1, VECTOR_ELT(names, 0));
    if (labels != R_NilValue) {
        SEXP reversed = PROTECT(Rf_allocVector(STRSXP, 2));
        SET_STRING_ELT(reversed, 0, STRING_ELT(labels, 1));
        SET_STRING_ELT(reversed, 1, STRING_ELT(labels, 0));
        Rf_setAttrib(dn, R_NamesSymbol, reversed);
        UNPROTECT(1);
    }
    UNPROTECT(2);
    return dn;
}

/* Return the ordinary matrix underlying a pending transpose for device
 * planning. A user call to t() also accepts a regular, non-view input. */
SEXP am_matrix_transpose(SEXP state, SEXP x, SEXP inverse_only) {
    am_view a;
    if (!matrix_view(x, &a) || a.p != R_NilValue) return R_NilValue;
    if (Rf_asLogical(inverse_only) == FALSE && !matrix_operator(state, s_t, arg_key[ARG_DGE]))
        return R_NilValue;
#if R_VERSION >= R_Version(4, 5, 0)
    if (ANY_ATTRIB(a.data) || ANY_ATTRIB(a.dim)) return R_NilValue;
#else
    if (ATTRIB(a.data) != R_NilValue || ATTRIB(a.dim) != R_NilValue) return R_NilValue;
#endif
    int reversed = am_untranspose(&a);
    if (!reversed && Rf_asLogical(inverse_only) != FALSE) return R_NilValue;
    SEXP dn = PROTECT(reversed_axes(a.names));
    if (dn == R_NilValue) {
        UNPROTECT(1);
        return R_NilValue;
    }
    SEXP dim = PROTECT(reversed ? a.dim : shape(a.nc, a.nr));
    SEXP pool = PROTECT(binding(state, s_cpu_buffers));
    SEXP data = PROTECT(reversed ? a.data : am_transpose_data(a.data, a.dim, pool));
    SEXP out = am_matrix_result(state, data, dim, dn, R_NilValue, R_NilValue, 0, R_NilValue);
    UNPROTECT(4);
    return out;
}

/* The public wrapper class already has a transpose representation. It
 * keeps the source, including a resident key or an unread device view. */
SEXP am_transpose_view(SEXP state, SEXP x) {
    if (!Rf_isS4(x) || string_value(Rf_getAttrib(x, R_ClassSymbol)) != cls_dense)
        return R_NilValue;
    SEXP dim = PROTECT(Rf_getAttrib(x, s_Dim));
    int plain = TYPEOF(dim) == INTSXP && XLENGTH(dim) == 2 &&
                Rf_getAttrib(dim, R_NamesSymbol) == R_NilValue;
    int m = plain ? INTEGER(dim)[0] : 0, n = plain ? INTEGER(dim)[1] : 0;
    UNPROTECT(1);
    if (!plain) return R_NilValue;
    SEXP names = PROTECT(Rf_getAttrib(x, s_Dimnames));
    SEXP dn = PROTECT(reversed_axes(names));
    if (dn == R_NilValue) {
        UNPROTECT(2);
        return R_NilValue;
    }
    SEXP proto = PROTECT(binding(state, s_transpose_prototype));
    SEXP out = PROTECT(new_identity(state, proto));
    if (out != R_NilValue) {
        SEXP dims = PROTECT(shape(n, m));
        Rf_setAttrib(out, s_source, x);
        Rf_setAttrib(out, s_Dim, dims);
        Rf_setAttrib(out, s_Dimnames, dn);
        Rf_setAttrib(out, s_src_id, Rf_getAttrib(x, s_object_id));
        Rf_setAttrib(out, s_preferred_backend, Rf_getAttrib(x, s_preferred_backend));
        Rf_setAttrib(out, s_policy, Rf_getAttrib(x, s_policy));
        Rf_setAttrib(out, s_precision, Rf_getAttrib(x, s_precision));
        UNPROTECT(1);
    }
    UNPROTECT(4);
    return out;
}

/* Match adgeMatrix(value, preferred_backend = qr$backend,
 * precision = qr$precision) for a flat numeric result. */
SEXP am_qr_result(SEXP state, SEXP data, int m, int n, SEXP names, SEXP backend, SEXP precision) {
    SEXP policy = PROTECT(binding(state, s_default_policy));
    if (!scalar_string(backend) || !allowed(policy, binding(state, s_policies)) ||
        !allowed(precision, binding(state, s_precisions))) {
        UNPROTECT(1);
        return R_NilValue;
    }
    SEXP dim = PROTECT(shape(m, n));
    if (names == R_NilValue) names = Rf_allocVector(VECSXP, 2);
    PROTECT(names);
    SEXP ans = wrap(state, data, dim, names, R_NilValue, R_NilValue,
                    backend, policy, precision, R_NilValue);
    UNPROTECT(3);
    return ans;
}

/* Keep the axis labels as well as the names of individual rows and columns. */
static SEXP margins(SEXP state, SEXP x, int i, SEXP y, int j, int solve) {
    SEXP dn = PROTECT(Rf_allocVector(VECSXP, 2));
    if (x != R_NilValue) SET_VECTOR_ELT(dn, 0, VECTOR_ELT(x, i));
    if (y != R_NilValue) SET_VECTOR_ELT(dn, 1, VECTOR_ELT(y, j));
    SEXP a = PROTECT(Rf_getAttrib(x, R_NamesSymbol)), b = PROTECT(Rf_getAttrib(y, R_NamesSymbol));
    if ((a != R_NilValue || b != R_NilValue) &&
        (solve || Rf_asLogical(binding(state, s_product_labels)) == TRUE)) {
        SEXP labels = PROTECT(Rf_allocVector(STRSXP, 2));
        SET_STRING_ELT(labels, 0, TYPEOF(a) == STRSXP && XLENGTH(a) == 2 ? STRING_ELT(a, i) : R_BlankString);
        SET_STRING_ELT(labels, 1, TYPEOF(b) == STRSXP && XLENGTH(b) == 2 ? STRING_ELT(b, j) : R_BlankString);
        Rf_setAttrib(dn, R_NamesSymbol, labels);
        UNPROTECT(1);
    }
    UNPROTECT(3);
    return dn;
}

/* Like products, a cold solve can skip planning when no accelerator accepts
 * the shape. A live override, unknown bound or new registration goes to R. */
static int solve_on_cpu(SEXP state, SEXP x, int n, int width, SEXP route) {
    if (route == R_NilValue ? cpu_first(x) :
        string_value(VECTOR_ELT(route, 0)) == name_cpu ||
        string_value(VECTOR_ELT(route, 1)) == name_cpu) return 1;
    SEXP registry = PROTECT(binding(state, s_backends));
    SEXP limits = route == R_NilValue ? own_support(state, registry, x) :
        cold_support(state, registry, VECTOR_ELT(route, 0), VECTOR_ELT(route, 1));
    UNPROTECT(1);
    if (limits == R_NilValue) return 0;
    SEXP floors = VECTOR_ELT(limits, 1), flag = VECTOR_ELT(limits, 2);
    return TYPEOF(floors) == REALSXP && XLENGTH(floors) == 8 &&
           (n < REAL(floors)[6] || width < REAL(floors)[7]) &&
           TYPEOF(flag) == SYMSXP && Rf_GetOption1(flag) == R_NilValue;
}

/* Solve with an existing Matrix LU factor. */
static SEXP solve_factored(SEXP state, const am_view *a, SEXP data, SEXP dn, SEXP perm, int p) {
    int n = a->nr;
    if (TYPEOF(data) != REALSXP) return R_NilValue;
    SEXP result = PROTECT(am_lu_values(a->data, perm, data, n, p, 1));
    if (result == R_NilValue) { UNPROTECT(1); return R_NilValue; }
    SEXP dim = PROTECT(shape(n, p));
    SEXP names = PROTECT(margins(state, a->names, 1, dn, 1, 1));
    SEXP ans = am_matrix_result(state, result, dim, names, R_NilValue, R_NilValue, 0, R_NilValue);
    UNPROTECT(3);
    return ans;
}

/* The caller has validated both operands and protects the values and the
 * labels of the right-hand side. wrapped is y if it is a wrapper. */
static SEXP solve_dense(SEXP state, SEXP x, const am_view *a, SEXP y, SEXP wrapped,
                        SEXP data, SEXP dn, int p, int vector, int planned, SEXP route) {
    int n = a->nr, plain = route != R_NilValue;
    if (plain) {
        /* Old Matrix versions retain the RHS matrix class for vectors. */
        if (vector && Rf_asLogical(binding(state, s_solve_rhs_names)) == TRUE)
            return R_NilValue;
        SEXP registry = PROTECT(binding(state, s_backends));
        int original = original_cpu(state, registry);
        UNPROTECT(1);
        if (!original) return route;
    } else if (!builtin_cpu(state, x, R_NilValue, wrapped, NULL)) return R_NilValue;
    if (!planned && !solve_on_cpu(state, x, n, y == R_NilValue ? 0 : p, route)) return route;
    SEXP rhs = PROTECT(data == R_NilValue ? data : Rf_coerceVector(data, REALSXP));
    SEXP setting = Rf_GetOption1(opt_cache_lu);
    int use_cache = setting == R_NilValue || Rf_asLogical(setting) == TRUE;
    SEXP cache = PROTECT(binding(state, s_solve_cache));
    if (!use_cache && cache != R_NilValue) Rf_defineVar(s_solve_cache, R_NilValue, state);
    SEXP result = PROTECT(am_dense_lu(state, use_cache ? s_solve_cache : R_NilValue,
                                     use_cache ? cache : R_NilValue, a->data, rhs, n, p));
    if (result == R_NilValue) { UNPROTECT(3); return R_NilValue; }
    if (vector) {
        Rf_setAttrib(result, R_NamesSymbol, VECTOR_ELT(a->names, 1));
        UNPROTECT(3);
        return result;
    }
    SEXP dim = PROTECT(shape(n, p)), names;
    if (y == R_NilValue) {
        names = PROTECT(Rf_asLogical(binding(state, s_unnamed_inverse)) == TRUE ?
                        Rf_allocVector(VECSXP, 2) : margins(state, a->names, 1, a->names, 0, 1));
    } else if (Rf_asLogical(binding(state, s_solve_rhs_names)) == TRUE) {
        names = PROTECT(dn == R_NilValue ? Rf_allocVector(VECSXP, 2) : dn);
    } else names = PROTECT(margins(state, a->names, 1, dn, 1, 1));
    SEXP ans = am_cpu_wrap(state, plain ? R_NilValue : x, result, dim, names, R_NilValue, R_NilValue);
    UNPROTECT(5);
    return ans;
}

static SEXP cpu_solve(SEXP state, SEXP x, SEXP y, int planned, SEXP route) {
    am_view a, b;
    int plain = route != R_NilValue, factored = 0;
    if (!(plain ? matrix_view(x, &a) : view(x, &a))) {
        if (!plain || y == R_NilValue || !Rf_isS4(x)) return R_NilValue;
        SEXP cls = Rf_getAttrib(x, R_ClassSymbol);
        if (string_value(cls) != PRINTNAME(arg_key[ARG_LU]) || !from_matrix(cls) ||
            Rf_asLogical(binding(state, s_solve_rhs_names)) == TRUE ||
            !matrix_slots(x, &a, 0)) return R_NilValue;
        factored = 1;
    }
    if (a.p != R_NilValue || !a.nr || a.nr != a.nc) return R_NilValue;
    int n = a.nr, p = n, vector = 0;
    SEXP data = R_NilValue, dn = R_NilValue, wrapped = R_NilValue;
    if (y != R_NilValue) {
        if (Rf_isS4(y)) {
            if (plain) {
                if (!matrix_view(y, &b) || b.p != R_NilValue || b.nr != n || !b.nc)
                    return R_NilValue;
                p = b.nc; data = b.data; dn = b.names;
            } else if (view(y, &b)) {
                if (b.p != R_NilValue || b.nr != n || !b.nc) return R_NilValue;
                wrapped = y;
                p = b.nc; data = b.data; dn = b.names;
            } else if (Rf_inherits(y, "dgeMatrix")) {
                SEXP d = Rf_getAttrib(y, s_Dim);
                if (TYPEOF(d) != INTSXP || XLENGTH(d) != 2 || INTEGER(d)[0] != n)
                    return R_NilValue;
                p = INTEGER(d)[1];
                data = PROTECT(Rf_getAttrib(y, s_x));
                dn = Rf_getAttrib(y, s_Dimnames);
                UNPROTECT(1);
            } else return R_NilValue;
        } else {
            if (Rf_isObject(y)) return R_NilValue;
            SEXP d = Rf_getAttrib(y, R_DimSymbol);
            data = y;
            if (d == R_NilValue) {
                vector = 1;
                p = 1;
            } else {
                if (TYPEOF(d) != INTSXP || XLENGTH(d) != 2 || INTEGER(d)[0] != n)
                    return R_NilValue;
                p = INTEGER(d)[1];
                dn = Rf_getAttrib(y, R_DimNamesSymbol);
            }
        }
        if (p < 1 || (TYPEOF(data) != REALSXP && TYPEOF(data) != INTSXP && TYPEOF(data) != LGLSXP) ||
            XLENGTH(data) != (R_xlen_t)n * p ||
            (dn != R_NilValue && (TYPEOF(dn) != VECSXP || XLENGTH(dn) != 2)))
            return R_NilValue;
    }
    PROTECT(data);
    PROTECT(dn);
    SEXP perm = PROTECT(factored ? Rf_getAttrib(x, s_perm) : R_NilValue), ans = R_NilValue;
    if ((!factored || (TYPEOF(perm) == INTSXP && XLENGTH(perm) == n)) &&
        (!plain || matrix_operator(state, s_solve, pair_key[factored ? ARG_LU : ARG_DGE][rhs_kind(y, &b)]))) {
        if (!factored)
            ans = solve_dense(state, x, &a, y, wrapped, data, dn, p, vector, planned, route);
        else if (!vector)
            ans = solve_factored(state, &a, data, dn, perm, p);
    }
    UNPROTECT(3);
    return ans;
}

SEXP am_cpu_solve(SEXP state, SEXP x, SEXP y, SEXP planned) {
    return cpu_solve(state, x, y, Rf_asLogical(planned) == TRUE, R_NilValue);
}

/* Force the formal inside its own frame. If that fails, let the installed
 * S4 generic supply its usual (localized) dispatch context. Re-signal only
 * the condition: evaluating the original expression again is unsafe. */
typedef struct { SEXP state, frame, op, arg, lhs; } factor_args;

static SEXP force_factor_input(void *data) {
    factor_args *args = data;
    return Rf_eval(args->arg, args->frame);
}

static SEXP factor_input_error(SEXP condition, void *data) {
    factor_args *args = data;
    SEXP methods = PROTECT(binding(args->state, s_factor_methods));
    SEXP ns = PROTECT(binding(methods, s_namespace));
    SEXP generic = PROTECT(binding(ns, args->op));
    SEXP quoted = PROTECT(Rf_lang2(R_QuoteSymbol, condition));
    SEXP error = PROTECT(Rf_lang2(Rf_install("stop"), quoted));
    SEXP left = PROTECT(args->arg == s_b ? Rf_lang2(R_QuoteSymbol, args->lhs) : R_NilValue);
    SEXP call = PROTECT(left == R_NilValue ? Rf_lang2(generic, error) :
                                             Rf_lang3(generic, left, error));
    Rf_eval(call, R_BaseEnv);
    UNPROTECT(7);
    return R_NilValue;
}

static SEXP factor_input(SEXP state, SEXP frame, SEXP op, SEXP arg, SEXP lhs) {
    if (TYPEOF(frame) != ENVSXP || TYPEOF(op) != SYMSXP) Rf_error("invalid factor call");
    factor_args args = {state, frame, op, arg, lhs};
    return R_withCallingErrorHandler(force_factor_input, &args, factor_input_error, &args);
}

SEXP am_matrix_solve(SEXP state, SEXP frame, SEXP inverse, SEXP route) {
    if (TYPEOF(route) != VECSXP || XLENGTH(route) != 3) return R_NilValue;
    int missing = Rf_asLogical(inverse) == TRUE;
    SEXP a = PROTECT(factor_input(state, frame, s_solve, s_a, R_NilValue));
    SEXP b = PROTECT(missing ? R_NilValue : factor_input(state, frame, s_solve, s_b, a));
    /* Explicit NULL goes to Matrix, only an omitted RHS means inverse. */
    SEXP ans = missing || b != R_NilValue ? cpu_solve(state, a, b, 0, route) : R_NilValue;
    UNPROTECT(2);
    return ans;
}

/* Invert an explicit Cholesky triangle in its existing layout. Copy the
 * complete storage, including the unused triangle. Leave unit diagonals,
 * singularities and their diagnostics to the installed Matrix method. */
static SEXP invert_storage(SEXP state, SEXP proto, SEXP dim, SEXP dn, SEXP uplo, SEXP values,
                           int packed) {
    int upper = string_is(uplo, "U");
    if ((!upper && !string_is(uplo, "L")) || TYPEOF(values) != REALSXP ||
        TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2 ||
        TYPEOF(dn) != VECSXP || XLENGTH(dn) != 2 || Rf_isObject(dn)) return R_NilValue;
    int n = INTEGER_ELT(dim, 0), info;
    /* For a singleton the two storage lengths coincide. Matrix releases
     * differ in how they choose the result class in this case. */
    if (n <= 0 || n != INTEGER_ELT(dim, 1) || (packed && (n == 1 || n > 46340)))
        return R_NilValue;
    R_xlen_t len = packed ? (R_xlen_t)n * (n + 1) / 2 : (R_xlen_t)n * n;
    if (XLENGTH(values) != len || !Rf_isS4(proto)) return R_NilValue;
    SEXP data = PROTECT(Rf_allocVector(REALSXP, len));
    memcpy(REAL(data), REAL_RO(values), (size_t)len * sizeof(double));
    const char *side = upper ? "U" : "L";
    if (packed) F77_CALL(dpptri)(side, &n, REAL(data), &info FCONE);
    else F77_CALL(dpotri)(side, &n, REAL(data), &n, &info FCONE);
    if (info != 0) {
        UNPROTECT(1);
        return R_NilValue;
    }
    SEXP names = PROTECT(margins(state, dn, upper, dn, upper, 1));
    SEXP out = PROTECT(Rf_shallow_duplicate(proto));
    Rf_setAttrib(out, s_Dim, dim);
    Rf_setAttrib(out, s_Dimnames, names);
    Rf_setAttrib(out, s_x, data);
    Rf_setAttrib(out, s_uplo, uplo);
    UNPROTECT(3);
    return out;
}

static SEXP inverse_triangle(SEXP state, SEXP x, SEXP name) {
    int packed = !strcmp(CHAR(name), "dtpMatrix");
    if ((!packed && strcmp(CHAR(name), "dtrMatrix")) ||
        !string_is(Rf_getAttrib(x, s_diag), "N")) return R_NilValue;
    SEXP proto = PROTECT(binding(state, packed ? s_dpp_prototype : s_dpo_prototype));
    SEXP dim = PROTECT(Rf_getAttrib(x, s_Dim)), dn = PROTECT(Rf_getAttrib(x, s_Dimnames));
    SEXP uplo = PROTECT(Rf_getAttrib(x, s_uplo)), values = PROTECT(Rf_getAttrib(x, s_x));
    SEXP out = invert_storage(state, proto, dim, dn, uplo, values, packed);
    UNPROTECT(5);
    return out;
}

/* Read only Matrix's own, unambiguous default cache entry. In particular
 * the LU with natural column order and the unpermuted Cholesky used by
 * chol() have different keys. Never retain the input or a factor here. */
static SEXP default_factor(SEXP x, SEXP entry) {
    SEXP cache = PROTECT(Rf_getAttrib(x, s_factors)), ans = VECTOR_ELT(entry, 1);
    if (TYPEOF(cache) == VECSXP && XLENGTH(cache) == 1 &&
        string_value(Rf_getAttrib(cache, R_NamesSymbol)) == string_value(VECTOR_ELT(entry, 2))) {
        SEXP value = VECTOR_ELT(cache, 0);
        if (Rf_isS4(value) &&
            string_value(Rf_getAttrib(value, R_ClassSymbol)) == string_value(VECTOR_ELT(entry, 3)))
            ans = value;
    }
    UNPROTECT(1);
    return ans;
}

/* The cached factor or the implementation behind a method that is still
 * Matrix's default. A C NULL denotes any other method. */
static SEXP known_default(SEXP tables, SEXP x, SEXP key, SEXP method) {
    SEXP defaults = PROTECT(binding(tables, s_defaults));
    SEXP entry = PROTECT(binding(defaults, key)), ans = NULL;
    if (TYPEOF(entry) == VECSXP && XLENGTH(entry) == 4 && VECTOR_ELT(entry, 0) == method)
        ans = default_factor(x, entry);
    UNPROTECT(2);
    return ans;
}

/* The caller protects the tables and the class that owns the name. */
static SEXP installed_factor(SEXP state, SEXP tables, SEXP x, SEXP op, SEXP name) {
    SEXP key = Rf_installChar(name);
    SEXP table = PROTECT(binding(tables, op));
    SEXP method = PROTECT(binding(table, key));
    if (TYPEOF(method) != CLOSXP) {
        UNPROTECT(2);
        return R_NilValue;
    }
    if (op == s_lu || op == s_BunchKaufman || op == s_Cholesky) {
        SEXP fast = known_default(tables, x, key, method);
        if (fast) {
            UNPROTECT(1);
            if (key != s_dspMatrix || TYPEOF(fast) != CLOSXP) {
                UNPROTECT(1);
                return fast;
            }
            method = fast;
            PROTECT(method);
        }
    }
    int usable = matrix_method(tables, method) != R_NilValue;
    if (usable && op == s_BunchKaufman && key != s_dsyMatrix) {
        /* Some LAPACK builds crash in DSPTRF on a NaN pivot. Also
         * check inherited methods and explicit options in the R path. */
        SEXP data = PROTECT(key == s_dspMatrix ? Rf_getAttrib(x, s_x) : R_NilValue);
        usable = TYPEOF(data) == REALSXP && Rf_asLogical(am_all_finite(data));
        UNPROTECT(1);
    }
    SEXP ans = usable ? method : R_NilValue;
    if (usable && op == s_chol2inv && binding(tables, s_modern) != R_NilValue) {
        SEXP inverse = inverse_triangle(state, x, name);
        if (inverse != R_NilValue) ans = inverse;
    }
    UNPROTECT(2);
    return ans;
}

/* Consult the live dispatch table only for single-argument Matrix methods.
 * A flush, subclass or override goes back to full generic dispatch. */
static SEXP factor_method(SEXP state, SEXP x, SEXP op) {
    if (!Rf_isS4(x)) return R_NilValue;
    SEXP cls = PROTECT(Rf_getAttrib(x, R_ClassSymbol));
    SEXP name = string_value(cls), ans = R_NilValue;
    if (name != R_NilValue && name != NA_STRING && CHAR(name)[0] && from_matrix(cls)) {
        SEXP tables = PROTECT(binding(state, s_factor_methods));
        ans = installed_factor(state, tables, x, op, name);
        UNPROTECT(1);
    }
    UNPROTECT(1);
    return ans;
}

SEXP am_matrix_factor(SEXP state, SEXP frame, SEXP op) {
    SEXP x = PROTECT(factor_input(state, frame, op, op == s_Cholesky ? s_A : s_x, R_NilValue));
    SEXP ans = factor_method(state, x, op);
    UNPROTECT(1);
    return ans;
}

/* A derived default delegates to base's S3 generic. A caller binding or
 * registered method can override it. Do not force a promise to check. */
static int defines_dense_qr(SEXP env) {
    for (size_t j = 0; j < N_QR_CLASSES; ++j)
        if (R_existsVarInFrame(env, qr_classes[j])) return 1;
    return 0;
}

static int default_dense_qr(SEXP caller) {
    SEXP registry = PROTECT(binding(R_BaseNamespace, s3_table));
    int stock = TYPEOF(registry) == ENVSXP && !defines_dense_qr(registry) &&
                binding(registry, qr_default) == binding(R_BaseNamespace, qr_default);
    UNPROTECT(1);
    if (!stock) return 0;
    for (SEXP env = caller; env != R_BaseEnv && env != R_BaseNamespace && env != R_EmptyEnv; ) {
        if (TYPEOF(env) != ENVSXP || Rf_isObject(env) ||
            defines_dense_qr(env) || R_existsVarInFrame(env, qr_default)) return 0;
#if R_VERSION >= R_Version(4, 5, 0)
        env = R_ParentEnv(env);
#else
        env = ENCLOS(env);
#endif
    }
    return 1;
}

/* Only an unaugmented factor is silent on a repeated call. Even a cached
 * structural deficiency must run Matrix's warning code on every request. */
static SEXP sparse_qr_default(SEXP tables, SEXP method, SEXP x) {
    SEXP defaults = PROTECT(binding(tables, s_defaults));
    SEXP entry = PROTECT(binding(defaults, s_sparse_qr)), ans;
    if (TYPEOF(entry) != VECSXP || XLENGTH(entry) != 4 || VECTOR_ELT(entry, 0) != method) {
        ans = matrix_method(tables, method);
    } else {
        ans = default_factor(x, entry);
        if (TYPEOF(ans) != CLOSXP) {
            PROTECT(ans);
            SEXP dim = PROTECT(Rf_getAttrib(ans, s_Dim));
            SEXP reflectors = PROTECT(Rf_getAttrib(ans, s_V));
            SEXP rows = Rf_getAttrib(reflectors, s_Dim);
            int complete = TYPEOF(dim) == INTSXP && XLENGTH(dim) == 2 && TYPEOF(rows) == INTSXP &&
                XLENGTH(rows) == 2 && INTEGER(dim)[0] >= 0 && INTEGER(rows)[0] == INTEGER(dim)[0];
            UNPROTECT(3);
            if (!complete) ans = VECTOR_ELT(entry, 1);
        }
    }
    UNPROTECT(2);
    return ans;
}

/* Keep Matrix in charge of sparse ordering, diagnostics and caching.
 * A newly registered method or flushed table goes back to the generic. */
static SEXP matrix_qr(SEXP state, SEXP x, SEXP frame) {
    if (!Rf_isS4(x)) return R_NilValue;
    SEXP cls = Rf_getAttrib(x, R_ClassSymbol);
    SEXP name = string_value(cls);
    if ((name != cls_dge && name != cls_dgc) || !from_matrix(cls)) return R_NilValue;
    SEXP tables = PROTECT(binding(state, s_factor_methods));
    SEXP table = PROTECT(binding(tables, s_qr));
    SEXP method = PROTECT(binding(table, Rf_installChar(name)));
    SEXP ans = name == cls_dgc ? sparse_qr_default(tables, method, x) : R_NilValue;
    int derived = name == cls_dge && Rf_inherits(method, "derivedDefaultMethod");
    UNPROTECT(3);
    if (!derived) return ans;
    /* Only the dense default dispatches through S3 in the caller. */
    SEXP call = PROTECT(Rf_lang1(Rf_install("parent.frame")));
    SEXP caller = PROTECT(Rf_eval(call, frame));
    int use_default = default_dense_qr(caller);
    UNPROTECT(2);
    return use_default ? am_qr_factor(x) : R_NilValue;
}

SEXP am_matrix_qr(SEXP state, SEXP frame) {
    SEXP x = PROTECT(factor_input(state, frame, s_qr, s_x, R_NilValue));
    SEXP ans = matrix_qr(state, x, frame);
    UNPROTECT(1);
    return ans;
}

int am_reference_blas(SEXP state) {
    return string_is(binding(state, s_host_blas_class), "reference") &&
           !string_is(Rf_GetOption1(opt_blas), "optimized");
}

/* Setting the option to "reference" asks for the portable kernels. */
int am_direct_blas(SEXP state) {
    return am_reference_blas(state) && !string_is(Rf_GetOption1(opt_blas), "reference");
}

#if defined(__APPLE__) && defined(AM_CSC_NEON)
/* Both input lengths are multiples of four. Use NaN-propagating
 * max, so one failed comparison also catches NA, infinities and NaN. */
static inline double max_magnitude(const double *x, int len) {
    float64x2_t a = vdupq_n_f64(0), b = a;
    for (int i = 0; i < len; i += 4) {
        a = vmaxq_f64(a, vabsq_f64(vld1q_f64(x + i)));
        b = vmaxq_f64(b, vabsq_f64(vld1q_f64(x + i + 2)));
    }
    return vmaxvq_f64(vmaxq_f64(a, b));
}

static inline int small_range(const double *x, const double *y, int m, int n, int k) {
    /* Two orders of summation can differ by O(k * eps * sum |a*b|).
     * Bound the absolute error well below the CPU tolerance even with
     * cancellation. Leave larger products to the installed BLAS. */
    double scale = max_magnitude(x, m * k) * max_magnitude(y, n * k);
    return scale * (k * k) <= 65536.;
}

/* Short double products on Apple Silicon. Two independent sums per
 * output keep the linked Accelerate reduction order. Add an odd trailing
 * term only after combining the even and odd sums. */
static void short_product(const double *a, const double *b, double *restrict out,
                          int m, int n, int k) {
    for (int j = 0; j < n; j += 4) {
        for (int i = 0; i < m; i += 4) {
            float64x2_t even[8], odd[8];
            for (int l = 0; l < 8; ++l) even[l] = odd[l] = vdupq_n_f64(0.0);
            int h = 0;
            for (; h + 1 < k; h += 2) {
                const double *left = a + m * h + i;
                const double *right = b + k * j + h;
                for (int l = 0; l < 2; ++l) {
                    float64x2_t u = vld1q_f64(left + 2 * l);
                    float64x2_t v = vld1q_f64(left + m + 2 * l);
                    for (int c = 0; c < 4; ++c) {
                        int t = 2 * c + l;
                        even[t] = vfmaq_n_f64(even[t], u, right[c * k]);
                        odd[t] = vfmaq_n_f64(odd[t], v, right[c * k + 1]);
                    }
                }
            }
            for (int c = 0; c < 4; ++c) {
                for (int l = 0; l < 2; ++l) {
                    int t = 2 * c + l;
                    float64x2_t total = vaddq_f64(even[t], odd[t]);
                    if (h < k) total = vfmaq_n_f64(total,
                        vld1q_f64(a + m * h + i + 2 * l), b[(j + c) * k + h]);
                    /* Accelerate adds the product to +0 even at beta = 0. */
                    vst1q_f64(out + (j + c) * m + i + 2 * l,
                              vaddq_f64(total, vdupq_n_f64(0.0)));
                }
            }
        }
    }
}

/* Vendor kernels can vary by CPU and OS. Before serving a short
 * product, compare a bounded set of non-integral dots with the linked
 * BLAS once. Cache only the decision, never user data. */
static int short_order_matches(void) {
    static int known = -1;
    if (known >= 0) return known;
    double a[16 * 16], b[16 * 12], got[16 * 12], ref[16 * 12];
    const int shape[][3] = {{4,4,2}, {4,4,4}, {8,8,7}, {12,12,12}, {16,8,16}, {4,4,1}};
    const double one = 1, zero = 0;
    for (int i = 0; i < 16 * 16; ++i) a[i] = ((i * 61 + 17) % 139 - 69) / 37.;
    for (int i = 0; i < 16 * 12; ++i) b[i] = ((i * 37 + 29) % 151 - 75) / 19.;
    known = 0;
    for (size_t s = 0; s < sizeof(shape) / sizeof(shape[0]); ++s) {
        int m = shape[s][0], n = shape[s][1], k = shape[s][2];
        if (k == 1) {
            for (int i = 0; i < 4; ++i) {
                a[i] = -0x1p-1022;
                b[i] = 0x1p-1022;
            }
        }
        F77_CALL(dgemm)("N", "N", &m, &n, &k, &one, a, &m, b, &k,
                        &zero, ref, &m FCONE FCONE);
        short_product(a, b, got, m, n, k);
        if (memcmp(ref, got, (size_t) m * n * sizeof(double))) return 0;
    }
    known = 1;
    return 1;
}

static int accelerate_short(SEXP state, SEXP a, SEXP b, double *out, int m, int n, int k) {
    /* Accelerate can change reduction order at the 3072 boundary. */
    if (m % 4 || n % 4 || m > 768 || n > 768 || k > 16 || m * n * k >= 3072 ||
        Rf_asLogical(binding(state, s_accelerate_narrow)) != TRUE || !short_order_matches()) return 0;
    const double *x = REAL_RO(a), *y = REAL_RO(b);
    if (!small_range(x, y, m, n, k)) return 0;
    short_product(x, y, out, m, n, k);
    return 1;
}
#endif

/* op = 0 (A B), 1 (A' B), 2 (A B'), 3 (v' A). For the last case return
 * A' v as a single row with A's column names. No intermediate matrix or
 * transpose is needed. R handles ambiguous vector promotions. */
static SEXP cpu_product(SEXP state, SEXP x, SEXP y, int kind, int planned, SEXP route) {
    am_view a, b;
    int plain = route != R_NilValue;
    SEXP ops[] = {s_matmul, s_crossprod, s_tcrossprod, s_crossprod};
    /* After a CPU decision skip only accelerator selection. The registry,
     * health, residency and all input validation still apply. */
    if (kind < 0 || kind > 3) return R_NilValue;
    SEXP from = plain ? R_NilValue : x;
    int ordinary_left = !plain && !view(x, &a);
    if (ordinary_left && binding(state, s_execution) != R_NilValue) return R_NilValue;
    if (plain) {
        if (kind == 3 || !matrix_view(x, &a)) return R_NilValue;
    } else if (ordinary_left) {
        /* Only the wrapped argument has a registry entry or policy.
         * Never take over a call on two ordinary Matrix objects. */
        if (kind == 3 || !view(y, &b) || !plain_operand(x, &a, kind != 1, 1) ||
            !plain_left_cpu(state, x, y, ops[kind], &a, &b)) return R_NilValue;
        from = y;
    } else if (!builtin_cpu(state, x, ops[kind], y, planned ? NULL : &a)) {
        return R_NilValue;
    }
    int left = kind == 3, ta = kind == 1 || left, tb = kind == 2;
    int m = ta ? a.nc : a.nr, k = ta ? a.nr : a.nc;
    int self = y == R_NilValue;
    if (ordinary_left) {
        if (k != (tb ? b.nc : b.nr)) return R_NilValue;
    } else if (self) {
        if (!kind || left) return R_NilValue;
        b = a;
    } else if ((!kind || left) && TYPEOF(y) == REALSXP && !Rf_isObject(y) &&
               Rf_getAttrib(y, R_DimSymbol) == R_NilValue && XLENGTH(y) == k) {
        b = (am_view) {k, 1, y, R_NilValue, R_NilValue, R_NilValue, R_NilValue};
    } else {
        if (left) return R_NilValue;
        if (x == y) b = a;
        else if (plain) {
            if (Rf_isS4(y) ? !matrix_view(y, &b) :
                !plain_operand(y, &b, 0, kind != 2)) return R_NilValue;
        } else if (!view(y, &b)) {
            if (!plain_operand(y, &b, 0, kind != 2)) return R_NilValue;
        } else if (a.p == R_NilValue && b.p != R_NilValue && !(cpu_first(x) && cpu_first(y)) &&
            (!same_slot(x, y, s_preferred_backend) || !same_slot(x, y, s_policy) ||
             !same_slot(x, y, s_precision))) {
            /* Lowering to the sparse RHS must preserve its own policy. */
            return R_NilValue;
        }
        if (k != (tb ? b.nc : b.nr)) return R_NilValue;
    }
    int n = self ? m : (tb ? b.nr : b.nc);
    if (plain && (!m || !n || !k)) return R_NilValue;
    int sparse = a.p != R_NilValue || b.p != R_NilValue;
    if (sparse && left) return R_NilValue;
    if ((double) m * n > R_XLEN_T_MAX) return R_NilValue;
    /* NULL requests Matrix's own generic. A returned route requests
     * backend planning for a supported, conformable ordinary product. */
    if (plain) {
        SEXP key = pair_key[a.p == R_NilValue ? ARG_DGE : ARG_DGC][rhs_kind(y, &b)];
        if (!matrix_operator(state, kind ? ops[kind] : op_product, key)) return R_NilValue;
        if (!matrix_cpu(state, route, x, y, ops[kind], &a)) return route;
    }
    /* At most one input is ordinary. Convert its integer or logical
     * values only after shape checks and a confirmed CPU decision. */
    am_view *ordinary = ordinary_left ? &a : &b;
    if (TYPEOF(ordinary->data) != REALSXP)
        ordinary->data = Rf_coerceVector(ordinary->data, REALSXP);
    PROTECT(ordinary->data);
    SEXP dims = PROTECT(left ? shape(1, m) : shape(m, n));
    SEXP dn = PROTECT(left ? margins(state, R_NilValue, 0, a.names, 1, 0) :
                             margins(state, a.names, ta, b.names, self ? ta : !tb, 0));
    if (sparse) {
        SEXP ans = am_sparse_product(state, from, &a, &b, kind, self, dims, dn);
        UNPROTECT(3);
        return ans;
    }
    /* Shape and labels above use the logical operands. From here on the
     * BLAS flags describe the underlying buffers and leading dimensions. */
    if (plain) {
        if (ALTREP(a.data) && am_untranspose(&a)) {
            ta = !ta;
            if (self) tb = !tb;
        }
        if (!self && ALTREP(b.data) && am_untranspose(&b)) tb = !tb;
    }
    SEXP data;
    if (self) {
        data = PROTECT(am_gram_data(state, a.data, a.dim, tb, plain));
    } else {
        data = PROTECT(am_cpu_alloc(state, (R_xlen_t) m * n));
        double *out = REAL(data);
        const double one = 1.0, zero = 0.0;
        const int inc = 1;
        if (m && n && k) {
            if (n == 1) {
                const double *upper = am_gram_upper(a.data, a.nr);
                if (upper) {
                    F77_CALL(dsymv)("U", &a.nr, &one, upper, &a.nr, REAL_RO(b.data),
                                    &inc, &zero, out, &inc FCONE);
                } else {
                    int handled = am_direct_gemv(state, a.data, b.data, out, m, k, ta) ||
                                  (m >= 32 && k >= 32 && am_reference_blas(state) &&
                                   am_reference_gemv(a.data, b.data, out, m, k, ta));
#if defined(__APPLE__) && defined(__aarch64__)
                    /* Smaller products already fit in cache on the host
                     * and don't reliably repay the cost of dispatch. */
                    handled = handled || (!ta && !tb && m >= 1280 && m <= 4096 && k >= 1024 && k <= 4096 &&
                              m * k >= 1280 * 1536 &&
                              Rf_asLogical(binding(state, s_accelerate_narrow)) == TRUE &&
                              am_parallel_gemv(a.data, b.data, out, m, k));
#endif
                    if (!handled)
                        F77_CALL(dgemv)(ta ? "T" : "N", &a.nr, &a.nc, &one, REAL_RO(a.data),
                                        &a.nr, REAL_RO(b.data), &inc, &zero, out, &inc FCONE);
                }
            } else if (!ta && !tb && n <= 8 && m >= 1024 && m <= 4096 && k >= 1024 && k <= 4096 &&
                       Rf_asLogical(binding(state, s_accelerate_narrow)) == TRUE) {
                /* For these shapes Accelerate runs B' A' faster than A B.
                 * BLAS reads both inputs in place. Only the narrow output
                 * needs a transpose, with at most 256 KiB of scratch space. */
                double *tmp = (double *) R_alloc((size_t) n * m, sizeof(double));
                F77_CALL(dgemm)("T", "T", &n, &m, &k, &one, REAL_RO(b.data), &k,
                                REAL_RO(a.data), &m, &zero, tmp, &n FCONE FCONE);
                for (int i = 0; i < m; ++i)
                    for (int j = 0; j < n; ++j)
                        out[j * m + i] = tmp[i * n + j];
            } else if (!(m == 1 && am_direct_gemv(state, b.data, a.data, out, n, k, !tb)) &&
                       !(m == 1 && n >= 32 && k >= 32 && am_reference_blas(state) &&
                         am_reference_gemv(b.data, a.data, out, n, k, !tb)) &&
#if defined(__APPLE__) && defined(AM_CSC_NEON)
                       !(!ta && !tb && accelerate_short(state, a.data, b.data, out, m, n, k)) &&
#endif
                       !am_direct_product(state, a.data, b.data, out, m, n, k, ta, tb, 0) &&
                       !am_blocked_product(state, a.data, b.data, out, m, n, k, ta, tb, 0)) {
                F77_CALL(dgemm)(ta ? "T" : "N", tb ? "T" : "N", &m, &n, &k,
                                &one, REAL_RO(a.data), &a.nr, REAL_RO(b.data), &b.nr,
                                &zero, out, &m FCONE FCONE);
            }
        } else if (m && n) memset(out, 0, (size_t) XLENGTH(data) * sizeof(double));
    }
    SEXP ans = plain && self
        ? am_matrix_result(state, data, dims, dn, R_NilValue, R_NilValue, 1, R_NilValue)
        : am_cpu_wrap(state, from, data, dims, dn, R_NilValue, R_NilValue);
    UNPROTECT(4);
    return ans;
}

static int product_kind(SEXP op) {
    return TYPEOF(op) == INTSXP && XLENGTH(op) == 1 ? INTEGER(op)[0] : -1;
}

SEXP am_cpu_product(SEXP state, SEXP x, SEXP y, SEXP op) {
    return cpu_product(state, x, y, product_kind(op), 0, R_NilValue);
}

SEXP am_cpu_planned_product(SEXP state, SEXP x, SEXP y, SEXP op) {
    return cpu_product(state, x, y, product_kind(op), 1, R_NilValue);
}

SEXP am_matrix_product(SEXP state, SEXP x, SEXP y, SEXP op, SEXP route) {
    return cpu_product(state, x, y, product_kind(op), 0, route);
}

static int scalar(SEXP x) {
    return (TYPEOF(x) == REALSXP || TYPEOF(x) == INTSXP) &&
        XLENGTH(x) == 1 && !Rf_isObject(x) && Rf_getAttrib(x, R_DimSymbol) == R_NilValue &&
        Rf_getAttrib(x, R_NamesSymbol) == R_NilValue;
}

/* Some x86-64 builds at -O2 leave a variable-length loop scalar. Pair
 * the multiplies explicitly, with no alignment or vector length contract
 * on R's input, the result or the start of a worker's slice. */
static inline void scale_values(double *restrict out, const double *u, R_xlen_t len, double s) {
    R_xlen_t i = 0;
#if defined(__x86_64__) && defined(__SSE2__)
    const __m128d factor = _mm_set1_pd(s);
    for (; i <= len - 8; i += 8) {
        _mm_storeu_pd(out + i,     _mm_mul_pd(_mm_loadu_pd(u + i),     factor));
        _mm_storeu_pd(out + i + 2, _mm_mul_pd(_mm_loadu_pd(u + i + 2), factor));
        _mm_storeu_pd(out + i + 4, _mm_mul_pd(_mm_loadu_pd(u + i + 4), factor));
        _mm_storeu_pd(out + i + 6, _mm_mul_pd(_mm_loadu_pd(u + i + 6), factor));
    }
#endif
    for (; i < len; ++i) out[i] = u[i] * s;
}

/* Branch outside the scalar tail too. Keep true division in both orders
 * to preserve rounding, signed zeros, missing values and infinities. */
static inline void divide_values(double *restrict out, const double *u, R_xlen_t len,
                                 double s, int reverse) {
    R_xlen_t i = 0;
#if defined(__x86_64__) && defined(__SSE2__)
    const __m128d factor = _mm_set1_pd(s);
    if (reverse) {
        for (; i <= len - 2; i += 2)
            _mm_storeu_pd(out + i, _mm_div_pd(factor, _mm_loadu_pd(u + i)));
    } else {
        for (; i <= len - 2; i += 2)
            _mm_storeu_pd(out + i, _mm_div_pd(_mm_loadu_pd(u + i), factor));
    }
#endif
    if (reverse) {
        for (; i < len; ++i) out[i] = s / u[i];
    } else {
        for (; i < len; ++i) out[i] = u[i] / s;
    }
}

static inline void arithmetic(double *restrict out, const double *u, const double *v,
                              R_xlen_t len, char op, double s, int reverse) {
    if (v) {
        switch (op) {
        case '+': for (R_xlen_t i = 0; i < len; ++i) out[i] = u[i] + v[i]; break;
        case '-': for (R_xlen_t i = 0; i < len; ++i) out[i] = u[i] - v[i]; break;
        case '*': for (R_xlen_t i = 0; i < len; ++i) out[i] = u[i] * v[i]; break;
        case '/': for (R_xlen_t i = 0; i < len; ++i) out[i] = u[i] / v[i]; break;
        }
    } else {
        switch (op) {
        case '+': for (R_xlen_t i = 0; i < len; ++i) out[i] = u[i] + s; break;
        case '*': scale_values(out, u, len, s); break;
        case '-': for (R_xlen_t i = 0; i < len; ++i) out[i] = reverse ? s - u[i] : u[i] - s; break;
        case '/': divide_values(out, u, len, s, reverse); break;
        }
    }
}

struct arith_work {
    double *out;
    const double *u, *v;
    R_xlen_t len;
    char op;
    double s;
    int reverse, workers;
};

static void arithmetic_range(void *arg, size_t part) {
    const struct arith_work *w = arg;
    R_xlen_t size = w->len / w->workers;
    R_xlen_t start = size * part;
    R_xlen_t end = part + 1 == (size_t) w->workers ? w->len : start + size;
    arithmetic(w->out + start, w->u + start, w->v ? w->v + start : NULL,
               end - start, w->op, w->s, w->reverse);
}

/* Only operations preserving the output layout. Sparse scaling by zero
 * keeps explicit zeros, while non-finite multipliers must go to Matrix. */
static SEXP cpu_arith(SEXP state, SEXP x, SEXP y, SEXP op, SEXP route) {
    int plain = route != R_NilValue;
    if (TYPEOF(op) != STRSXP || XLENGTH(op) != 1) return R_NilValue;
    const char *name = CHAR(STRING_ELT(op, 0));
    if (!name[0] || name[1] || !strchr("+-*/", name[0])) return R_NilValue;
    int reverse = scalar(x);
    SEXP obj = reverse ? y : x;
    SEXP rhs = reverse ? x : y;
    am_view a, b;
    int wrapped = 0, other_wrapped = 0;
    if (plain) {
        if (!matrix_view(obj, &a)) {
            if (!wrapped_slots(obj, &a)) return R_NilValue;
            wrapped = 1;
        }
    } else if (!view(obj, &a) || !builtin_cpu(state, obj, s_ewise, rhs, &a)) return R_NilValue;
    if (!am_valid_csc(&a)) return R_NilValue;
    SEXP second = R_NilValue;
    double s = 0;
    if (scalar(rhs)) {
        s = Rf_asReal(rhs);
        if (!R_FINITE(s)) return R_NilValue;
        if (a.p != R_NilValue && name[0] != '*' &&
            !(name[0] == '/' && !reverse && s != 0)) return R_NilValue;
    } else {
        if (a.p != R_NilValue || !Rf_isS4(rhs)) return R_NilValue;
        if (plain) {
            if (!matrix_view(rhs, &b)) {
                if (!wrapped_slots(rhs, &b)) return R_NilValue;
                other_wrapped = 1;
            }
        } else if (!view(rhs, &b)) return R_NilValue;
        if (b.p != R_NilValue || a.nr != b.nr || a.nc != b.nc ||
            !R_compute_identical(a.names, b.names, 0)) return R_NilValue;
        second = b.data;
    }
    if (wrapped || other_wrapped) {
        /* Existing inputs retain their policy and device binding. Delay
         * reading either data slot until both host copies are current. */
        if ((wrapped && !current_host(obj)) || (other_wrapped && !current_host(rhs)) ||
            !(wrapped ? builtin_cpu(state, obj, s_ewise, rhs, &a)
                      : builtin_cpu(state, rhs, s_ewise, obj, &b))) return route;
    } else if (plain) {
        int i = a.p == R_NilValue ? ARG_DGE : ARG_DGC, j = rhs_kind(rhs, &b);
        SEXP key = reverse ? pair_key[j][i] : pair_key[i][j];
        int idx = *name == '+' ? 0 : *name == '-' ? 1 : *name == '*' ? 2 : 3;
        if (!matrix_operator(state, op_arith[idx], key)) return R_NilValue;
        if (!matrix_cpu(state, route, obj, rhs, s_ewise, &a)) return route;
    }
    /* Request pointers only after choosing the host. Both operands may
     * be unread results that the device can consume without a transfer. */
    const double *u = REAL_RO(a.data), *v = second == R_NilValue ? NULL : REAL_RO(second);
    R_xlen_t len = XLENGTH(a.data);
    int reused = 0;
    SEXP data = PROTECT(a.p == R_NilValue ? alloc_output(state, len, &reused) :
                        Rf_allocVector(REALSXP, len));
    double *restrict out = REAL(data);
    /* Materialize ALTREP input and output pointers on the R thread.
     * The workers only visit disjoint ranges of plain doubles. */
    int workers = 1;
#if defined(__APPLE__) && defined(__aarch64__)
    /* A second input or a first write to newly allocated pages makes
     * a parallel pass pay off earlier than for a recycled buffer. */
    const R_xlen_t threshold = !reused ? 131072 : (v ? 262144 : 393216);
    if (len >= threshold) workers = am_cpu_workers(4);
    /* Under a two-worker cap, scalar / matrix can lose to scheduling
     * overhead. Compare like allocations: writing fresh pages is much
     * more expensive than overwriting a recycled buffer. */
    static am_cpu_trial division[2];
    am_cpu_trial *trial = NULL;
    if (workers == 2 && reverse && name[0] == '/' && len <= 1048576) {
        trial = &division[reused];
        if (!am_trial_begin(trial, len, 1, workers)) workers = 1;
    }
#else
    if (len >= 1048576) workers = am_cpu_workers(4);
# if defined(__linux__)
    /* A second worker paid off for 2 MiB inputs on Linux. */
    else if (len >= 262144) workers = am_cpu_workers(2);
# endif
#endif
    if (workers == 1) {
        arithmetic(out, u, v, len, name[0], s, reverse);
    } else {
        struct arith_work work = {out, u, v, len, name[0], s, reverse, workers};
        am_cpu_for(workers, &work, arithmetic_range);
    }
#if defined(__APPLE__) && defined(__aarch64__)
    if (trial) am_trial_end(trial);
#endif
    SEXP ans = am_cpu_wrap(state, plain ? R_NilValue : obj, data, a.dim, a.names, a.i, a.p);
    UNPROTECT(1);
    return ans;
}

SEXP am_cpu_arith(SEXP state, SEXP x, SEXP y, SEXP op) {
    return cpu_arith(state, x, y, op, R_NilValue);
}

SEXP am_matrix_arith(SEXP state, SEXP x, SEXP y, SEXP op, SEXP route) {
    return cpu_arith(state, x, y, op, route);
}

/* The first pass checked the compressed offsets or row indices it used.
 * Repair isolated non-finite margins, or stream through a dense matrix
 * again when too many individual rows would need strided reads. Count
 * from the full margin so unstored sparse zeros stay in the mean. */
static void omit_missing(double *out, const am_view *a, int cols, int mean, double empty) {
    const double *x = REAL_RO(a->data);
    if (a->p == R_NilValue) {
        int n = cols ? a->nc : a->nr;
        int affected = 0, limit = n < 8 ? 1 : n < 64 ? n / 8 : 8;
        for (int i = 0; i < n && affected <= limit; ++i) affected += !isfinite(out[i]);
        if (affected > limit) {
            am_dense_sums(out, x, a->nr, a->nc, cols, 1, mean, empty);
            return;
        }
    }
    if (cols) {
        const int *p = a->p == R_NilValue ? NULL : INTEGER(a->p);
        for (int j = 0; j < a->nc; ++j) {
            if (isfinite(out[j])) {
                if (mean) out[j] /= a->nr;
                continue;
            }
            R_xlen_t start = p ? p[j] : (R_xlen_t) j * a->nr;
            R_xlen_t end = p ? p[j+1] : start + a->nr;
            int n = a->nr;
            double sum = 0;
            for (R_xlen_t k = start; k < end; ++k) {
                if (isnan(x[k])) --n;
                else sum += x[k];
            }
            out[j] = !mean ? sum : (n ? sum / n : empty);
        }
    } else {
        if (a->p == R_NilValue) {
            for (int r = 0; r < a->nr; ++r) {
                if (isfinite(out[r])) {
                    if (mean) out[r] /= a->nc;
                    continue;
                }
                double sum = 0;
                int n = a->nc;
                for (int j = 0; j < a->nc; ++j) {
                    double value = x[r + (R_xlen_t) j * a->nr];
                    if (isnan(value)) --n;
                    else sum += value;
                }
                out[r] = !mean ? sum : (n ? sum / n : empty);
            }
            return;
        }

        int *count = mean ? (int *) R_alloc(a->nr, sizeof(int)) : NULL;
        if (mean) for (int r = 0; r < a->nr; ++r) count[r] = a->nc;
        memset(out, 0, (size_t) a->nr * sizeof(double));
        const int *i = INTEGER(a->i);
        int nnz = (int) XLENGTH(a->i);
        for (int k = 0; k < nnz; ++k) {
            if (!isnan(x[k])) out[i[k]] += x[k];
            else if (mean) --count[i[k]];
        }
        if (mean) for (int r = 0; r < a->nr; ++r)
            out[r] = count[r] ? out[r] / count[r] : empty;
    }
}

/* Accumulate short row blocks in registers. Each lane follows the
 * original column order, even on inputs subject to cancellation. */
static inline void short_rows(double *restrict out, const double *x, int nr, int nc) {
    int i = 0;
    for (; i <= nr - 4; i += 4) {
        double a = 0, b = 0, c = 0, d = 0;
        for (int j = 0; j < nc; ++j) {
            const double *p = x + i + j * nr;
            a += p[0]; b += p[1]; c += p[2]; d += p[3];
        }
        out[i] = a; out[i+1] = b; out[i+2] = c; out[i+3] = d;
    }
    if (i <= nr - 2) {
        double a = 0, b = 0;
        for (int j = 0; j < nc; ++j) {
            const double *p = x + i + j * nr;
            a += p[0]; b += p[1];
        }
        out[i] = a; out[i+1] = b;
        i += 2;
    }
    if (i < nr) {
        double a = 0;
        for (int j = 0; j < nc; ++j) a += x[i + j * nr];
        out[i] = a;
    }
}

/* Only an ordinary scalar logical can take the native shortcut.
 * The installed method owns coercion, errors and nonstandard flags. */
static inline int margin_flag(SEXP x) {
    if (TYPEOF(x) != LGLSXP || XLENGTH(x) != 1 || Rf_isObject(x) ||
        Rf_getAttrib(x, R_DimSymbol) != R_NilValue) return NA_LOGICAL;
    return LOGICAL(x)[0];
}

/* Matrix can assign NA for an input NA or NaN, yet leave a computed
 * NaN (Inf - Inf) alone. A subsequent addition quiets that NA. This
 * distinction matters when the result is later combined with NaN.
 * Inspect only ambiguous margins, and never count implicit CSC zeros. */
static void restore_missing(double *out, const am_view *a, int cols) {
    int len = cols ? a->nc : a->nr, first = 0;
    while (first < len && !isnan(out[first])) ++first;
    if (first == len) return;
    const double *x = REAL_RO(a->data);
    const int *p = a->p == R_NilValue ? NULL : INTEGER(a->p);
    if (p && !cols) {
        /* CSC rows are interleaved. Replay the stored entries in order
         * so the actual additions, including explicit zeros, are retained. */
        const int *rows = INTEGER(a->i);
        memset(out, 0, (size_t) len * sizeof(double));
        for (int k = 0; k < p[a->nc]; ++k) {
            int r = rows[k];
            out[r] = isnan(x[k]) ? NA_REAL : out[r] + x[k];
        }
        return;
    }
    R_xlen_t stride = cols ? 1 : a->nr;
    for (int i = first; i < len; ++i) {
        if (!isnan(out[i])) continue;
        R_xlen_t start = p ? p[i] : cols ? (R_xlen_t) i * a->nr : i;
        int n = p ? p[i+1] - p[i] : cols ? a->nr : a->nc;
        for (int j = n - 1; j >= 0; --j) {
            if (isnan(x[start + j * stride])) {
                out[i] = j == n - 1 ? NA_REAL : NA_REAL + 0.0;
                break;
            }
        }
    }
}

/* op = 0 rowSums, 1 colSums, 2 rowMeans, 3 colMeans. Leave empty
 * margins and sparseResult to the installed Matrix methods. */
static SEXP cpu_reduce(SEXP state, SEXP x, int kind, int remove, SEXP route, SEXP frame) {
    am_view a;
    if (kind < 0 || kind > 3) return R_NilValue;
    if (route != R_NilValue) {
        if (!matrix_view(x, &a) || !a.nr || !a.nc) return R_NilValue;
        SEXP methods[] = {s_rowSums, s_colSums, s_rowMeans, s_colMeans};
        if (!matrix_operator(state, methods[kind], arg_key[a.p == R_NilValue ? ARG_DGE : ARG_DGC]))
            return R_NilValue;
        if (frame != R_NilValue) {
            SEXP flag = PROTECT(Rf_eval(s_na_rm, frame));
            remove = margin_flag(flag);
            UNPROTECT(1);
            if (remove == NA_LOGICAL) return R_NilValue;
        }
        if (!matrix_cpu(state, route, x, R_NilValue, (kind & 1) ? s_colSums : s_rowSums, &a))
            return route;
    } else if (!view(x, &a) ||
               !builtin_cpu(state, x, (kind & 1) ? s_colSums : s_rowSums, R_NilValue, &a))
        return R_NilValue;
    if (!a.nr || !a.nc) return R_NilValue;
    int cols = kind & 1, len = cols ? a.nc : a.nr, count = cols ? a.nr : a.nc;
    /* Keep the visible names and output length. The physical margin is
     * opposite for an unread transpose, including when dropping NAs. */
    if (route != R_NilValue && ALTREP(a.data) && am_untranspose(&a)) cols = !cols;
    if (a.p == R_NilValue && len == 1 && count == 1 &&
        VECTOR_ELT(a.names, cols) == R_NilValue) {
        double value = REAL_RO(a.data)[0];
        if (!isnan(value)) return Rf_ScalarReal(0.0 + value);
        if (remove) return Rf_ScalarReal(kind >= 2 ? Rf_asReal(binding(state, s_empty_mean)) : 0);
    }
    SEXP ans = PROTECT(Rf_allocVector(REALSXP, len));
    double *restrict out = REAL(ans);
    SEXP names = VECTOR_ELT(a.names, kind & 1);
    /* A user may reuse a dense result vector as the values of a CSC
     * matrix. Its original shape has no bearing on the sparse indices. */
    const double *upper = ALTREP(a.data) && a.p == R_NilValue && a.nr == a.nc ?
                          am_gram_upper(a.data, a.nr) : NULL;
    const double *data = upper ? upper : REAL_RO(a.data);
    if (upper) {
        /* Every off-diagonal contribution belongs to two sums. Give
         * each row its prefix before adding entries from later columns
         * so the order matches a full left-to-right traversal. */
        for (int j = 0; j < len; ++j) {
            double sum = 0;
            for (int i = 0; i < j; ++i) {
                out[i] += data[i];
                sum += data[i];
            }
            out[j] = sum + data[j];
            data += len;
        }
    } else if (a.p == R_NilValue) {
        /* A short contiguous sample selects a kernel, never a result.
         * With few missing entries, correct just the affected margins. */
        if (remove && XLENGTH(a.data) >= 256) {
            int missing = 0;
            for (int i = 0; i < 256; ++i) missing += isnan(data[i]) != 0;
            if (missing >= 2) {
                double empty = kind >= 2 ? Rf_asReal(binding(state, s_empty_mean)) : 0;
                am_dense_sums(out, data, a.nr, a.nc, cols, 1, kind >= 2, empty);
                goto labels;
            }
        }
        if (!cols && a.nr <= 16 && a.nc <= 16)
            short_rows(out, data, a.nr, a.nc);
        else am_dense_sums(out, data, a.nr, a.nc, cols, 0, 0, 0);
    } else if (!cols) {
        memset(out, 0, (size_t)len * sizeof(double));
        const int *i = INTEGER(a.i);
        int nnz = (int) XLENGTH(a.i);
        /* Load independent indices together. Keep the additions in
         * order since the same row can occur in adjacent columns. */
        int k = 0;
        for (; k <= nnz - 4; k += 4) {
            unsigned r = i[k], s = i[k+1], t = i[k+2], u = i[k+3];
            if (r >= (unsigned)len || s >= (unsigned)len ||
                t >= (unsigned)len || u >= (unsigned)len) {
                UNPROTECT(1);
                return R_NilValue;
            }
            out[r] += data[k]; out[s] += data[k+1];
            out[t] += data[k+2]; out[u] += data[k+3];
        }
        for (; k < nnz; ++k) {
            if ((unsigned)i[k] >= (unsigned)len) {
                UNPROTECT(1);
                return R_NilValue;
            }
            out[i[k]] += data[k];
        }
    } else {
        const int *p = INTEGER(a.p);
        for (int j = 0; j < a.nc; ++j) {
            if (p[j+1] < p[j] || p[j+1] > p[a.nc]) {
                UNPROTECT(1);
                return R_NilValue;
            }
            double sum = 0;
            for (int k = p[j]; k < p[j+1]; ++k) sum += data[k];
            out[j] = sum;
        }
    }
    int finite = 1;
    for (int i = 0; i < len; ++i) finite &= isfinite(out[i]);
    if (!finite && remove) {
        double empty = kind >= 2 ? Rf_asReal(binding(state, s_empty_mean)) : 0;
        omit_missing(out, &a, cols, kind >= 2, empty);
    } else {
        if (!finite) {
            if (Rf_asLogical(binding(state, s_nan_as_missing)) != TRUE) {
                UNPROTECT(1);
                return R_NilValue;
            }
            restore_missing(out, &a, cols);
        }
        if (kind >= 2)
            for (int i = 0; i < len; ++i) out[i] /= count;
    }
labels:
    if (names != R_NilValue) Rf_setAttrib(ans, R_NamesSymbol, names);
    UNPROTECT(1);
    return ans;
}

/* Default S4 calls need only the operands. Keep the namespace state
 * weakly and recheck live routing for both products and reductions. */
static SEXP context_ref = NULL;

/* Let the installed generic populate or refresh its own dispatch entry,
 * including group methods. Never force ALTREP data to inspect a summary. */
SEXP am_summary_data(SEXP x, SEXP op) {
    if (TYPEOF(op) != SYMSXP) return R_NilValue;
    SEXP state = PROTECT(context_ref ? R_WeakRefKey(context_ref) : R_NilValue);
    SEXP tables = PROTECT(binding(state, s_matrix_methods));
    SEXP table = PROTECT(binding(tables, op));
    SEXP method = PROTECT(binding(table, arg_key[ARG_DGE]));
    int stock = matrix_method(tables, method) != R_NilValue;
    UNPROTECT(4);
    if (!stock) return R_NilValue;
    am_view a;
    if (!view(x, &a) || a.p != R_NilValue || ALTREP(a.data) || XLENGTH(a.data) == 0)
        return R_NilValue;
#if R_VERSION >= R_Version(4, 5, 0)
    if (ANY_ATTRIB(a.data)) return R_NilValue;
#else
    if (ATTRIB(a.data) != R_NilValue) return R_NilValue;
#endif
    return a.data;
}

/* Modern Matrix delegates to mean.default. Match its correction pass
 * on finite data and leave its overflow recovery to R. The live method
 * and the argument name have been checked before forcing na.rm. */
static SEXP dense_mean(SEXP data, int omit) {
    const double *p = REAL(data);
    R_xlen_t n = XLENGTH(data), count = n;
#if LDBL_MANT_DIG > DBL_MANT_DIG
    /* Avoid alternating extended precision arithmetic with NaN tests
     * in both passes on x87. Compact in order with at most 512 KiB
     * of scratch. Larger mixed inputs use the streaming loops below. */
    if (omit && n >= 128 && Rf_asLogical(am_all_finite(data))) omit = 0;
    if (omit && n >= 128 && n <= 65536) {
        double *values = (double *) R_alloc(n, sizeof(double));
        count = 0;
        for (R_xlen_t i = 0; i < n; ++i)
            if (!isnan(p[i])) values[count++] = p[i];
        p = values;
        n = count;
        omit = 0;
    }
#endif
    long double v = 0, correction = 0;
    if (omit) {
        for (R_xlen_t i = 0; i < n; ++i) {
            if (isnan(p[i])) --count;
            else v += p[i];
        }
    } else {
        for (R_xlen_t i = 0; i < n; ++i) v += p[i];
    }
    if (!count || !(fabsl(v) <= DBL_MAX)) return R_NilValue;
    v /= count;
    if (omit) {
        for (R_xlen_t i = 0; i < n; ++i) if (!isnan(p[i])) correction += p[i] - v;
    } else {
        for (R_xlen_t i = 0; i < n; ++i) correction += p[i] - v;
    }
    v += correction / count;
    return fabsl(v) <= DBL_MAX ? Rf_ScalarReal((double) v) : R_NilValue;
}

SEXP am_cpu_reduce(SEXP state, SEXP x, SEXP op) {
    if (TYPEOF(op) != INTSXP || XLENGTH(op) != 1) return R_NilValue;
    return cpu_reduce(state, x, INTEGER(op)[0], 0, R_NilValue, R_NilValue);
}

/* Only an opted-in, healthy, currently available first-choice driver
 * can read a shared buffer. It owns the key lookup and byte strides.
 * Returning NULL leaves the full planner and error handling in charge. */
extern SEXP am_first_fast(SEXP state);
static SEXP shared_margin(SEXP state, SEXP x, int kind, int remove) {
    am_view a;
    if (kind < 0 || kind > 3 || remove == NA_LOGICAL ||
        TYPEOF(binding(state, s_shared_margin)) != CLOSXP ||
        binding(state, s_execution) != R_NilValue || binding(state, s_strict_scope) != R_NilValue ||
        !wrapped_slots(x, &a) || !string_is(Rf_getAttrib(x, s_precision), "fast"))
        return R_NilValue;
    SEXP entry = margin_entry(state, x, &a);
    if (entry == R_NilValue) return R_NilValue;
    PROTECT(entry);
    SEXP name = PROTECT(am_first_fast(state));
    SEXP fn = PROTECT(binding(state, s_shared_margin));
    if (name == R_NilValue || TYPEOF(fn) != CLOSXP ||
        string_value(VECTOR_ELT(entry, 1)) == R_NilValue ||
        string_value(name) != string_value(VECTOR_ELT(entry, 0)) ||
        margin_entry(state, x, &a) != entry) {
        UNPROTECT(3);
        return R_NilValue;
    }
    SEXP op = PROTECT(Rf_ScalarInteger(kind));
    SEXP flag = PROTECT(Rf_ScalarLogical(remove));
    SEXP call = PROTECT(Rf_lang5(fn, VECTOR_ELT(entry, 1), op, flag, binding(state, s_empty_mean)));
    SEXP out = PROTECT(Rf_eval(call, R_BaseEnv));
    int len = (kind & 1) ? a.nc : a.nr;
    if (TYPEOF(out) != REALSXP || XLENGTH(out) != len || Rf_isObject(out) ||
        Rf_getAttrib(out, R_DimSymbol) != R_NilValue) out = R_NilValue;
    /* A raw float NaN has lost the distinction between NA and Inf - Inf.
     * Only the optional input-aware callback has already resolved it. */
    if (!remove && out != R_NilValue && binding(state, s_matrix_margin) != fn) {
        const double *p = REAL_RO(out);
        for (int i = 0; i < len; ++i)
            if (isnan(p[i])) { out = R_NilValue; break; }
    }
    SEXP names = VECTOR_ELT(a.names, kind & 1);
    if (out != R_NilValue && Rf_getAttrib(out, R_NamesSymbol) != names) {
        PROTECT(out = MAYBE_SHARED(out) ? Rf_shallow_duplicate(out) : out);
        Rf_setAttrib(out, R_NamesSymbol, names);
        UNPROTECT(1);
    }
    UNPROTECT(7);
    return out;
}

SEXP am_matrix_reduce(SEXP state, SEXP x, SEXP op, SEXP frame, SEXP route) {
    if (TYPEOF(op) != INTSXP || XLENGTH(op) != 1 ||
        (frame != R_NilValue && TYPEOF(frame) != ENVSXP)) return R_NilValue;
    return cpu_reduce(state, x, INTEGER(op)[0], 0, route, frame);
}

/* Operation indices follow s_simple in short_scope.c. */
SEXP am_matrix_simple(SEXP state, SEXP x, SEXP y, int kind, SEXP route) {
    return kind < 3 ? cpu_product(state, x, y, kind, 0, route) :
                      cpu_reduce(state, x, kind - 3, 0, route, R_NilValue);
}

SEXP am_margin_options(SEXP state, SEXP x, SEXP op, SEXP remove, SEXP dims) {
    int flag = margin_flag(remove);
    if (TYPEOF(op) != INTSXP || XLENGTH(op) != 1 || flag == NA_LOGICAL ||
        (TYPEOF(dims) != INTSXP && TYPEOF(dims) != REALSXP) || XLENGTH(dims) != 1 ||
        Rf_isObject(dims) || Rf_asReal(dims) != 1 ||
        Rf_getAttrib(dims, R_DimSymbol) != R_NilValue) return R_NilValue;
    int kind = INTEGER(op)[0];
    SEXP result = cpu_reduce(state, x, kind, flag, R_NilValue, R_NilValue);
    return result == R_NilValue ? shared_margin(state, x, kind, flag) : result;
}

/* A device or general operation still goes to the R planner. Pass
 * already evaluated inputs literally, including any language objects. */
static SEXP call_pair_handler(SEXP fn, SEXP x, SEXP y) {
    if (TYPEOF(fn) != CLOSXP) Rf_error("invalid amatrix handler");
    PROTECT(fn);
    SEXP a = PROTECT(Rf_lang2(R_QuoteSymbol, x));
    SEXP b = PROTECT(Rf_lang2(R_QuoteSymbol, y));
    SEXP call = PROTECT(Rf_lang3(fn, a, b));
    SEXP ans = Rf_eval(call, R_BaseEnv);
    UNPROTECT(4);
    return ans;
}

SEXP am_default_matmul(SEXP x, SEXP y) {
    SEXP state = PROTECT(context_ref ? R_WeakRefKey(context_ref) : R_NilValue);
    if (state == R_NilValue) Rf_error("amatrix is no longer loaded");
    SEXP ans = cpu_product(state, x, y, 0, 0, R_NilValue);
    if (ans == R_NilValue)
        ans = call_pair_handler(binding(state, s_matmul_fallback), x, y);
    UNPROTECT(1);
    return ans;
}

/* At most 4 MiB of snapshots and 1 MiB of margin values. Keys are
 * weak so the table cannot keep an otherwise unused matrix alive.
 * The hash and address guide admission only. Always check a live owner
 * and compare every input byte before returning a saved reduction. */
#define MARGIN_WAYS 4
#define MARGIN_BITS 5
#define MARGIN_SLOTS (MARGIN_WAYS << MARGIN_BITS)
#define MARGIN_CELLS 4096
/* A resident record has several extra live checks. Above 32 x 32 the
 * snapshot comparison can cost more than another host reduction. */
#define EAGER_MARGIN_CELLS 1024
#define MARGIN_LENGTH 128
/* The previous run of calls predicts whether a snapshot will pay off.
 * For streams of different inputs, never copy the data on first use.
 * For short bursts wait longer, and after sustained reuse start earlier.
 * The thresholds only affect admission, never validity. */
#define MARGIN_SHORT 4
#define MARGIN_WARMUP 8
#define MARGIN_LONG 16
typedef struct {
    uintptr_t recent;
    SEXP ref;
    unsigned last;
    int repeats;
    int admit; /* 0: check ref, positive: save on that call, -1: ineligible */
} margin_slot;
static margin_slot margin_slots[MARGIN_SLOTS];
static margin_slot *last_margin;
static SEXP margin_refs;
static unsigned margin_clock;

/* Margins, totals and at most one vector share an input snapshot.
 * A collision alone never displaces a recently used snapshot. */
static inline margin_slot *margin_find(SEXP x) {
    uintptr_t key = (uintptr_t)x;
    margin_slot *slot = last_margin;
    ++margin_clock;
    if (!slot || slot->recent != key) {
        uint64_t hash = key * UINT64_C(11400714819323198485);
        margin_slot *bucket = margin_slots + (hash >> (64 - MARGIN_BITS)) * MARGIN_WAYS;
        slot = bucket;
        for (int i = 0; i < MARGIN_WAYS; ++i) {
            margin_slot *p = bucket + i;
            if (!p->recent || p->recent == key) {
                slot = p;
                break;
            }
            if (margin_clock - p->last > margin_clock - slot->last) slot = p;
        }
        if (slot->recent != key && !slot->admit && slot->ref &&
            margin_clock - slot->last < 2 * MARGIN_SLOTS) return NULL;
        last_margin = slot;
    }
    slot->last = margin_clock;
    return slot;
}
enum {
    M_OWNER, M_VALUES, M_SNAPSHOT, M_GENERATION, M_SESSION,
    M_DEVICE, M_DRIVER, M_OVERRIDE, M_ENTRY, M_RESULT, M_SCALAR = M_RESULT + 8,
    M_VECTOR = M_SCALAR + 6, M_SIZE
};

static void clear_margins(void) {
    for (int k = 0; k < MARGIN_SLOTS; ++k) {
        if (margin_slots[k].ref) R_RunWeakRefFinalizer(margin_slots[k].ref);
        margin_slots[k] = (margin_slot) {0};
    }
    last_margin = NULL;
    margin_clock = 0;
    if (margin_refs) {
        R_ReleaseObject(margin_refs);
        margin_refs = NULL;
    }
}

/* The same object id can be rebound or written through a handle without
 * replacing the R object. An eager copy is reusable only while both the
 * registry and its cache still identify the original, unmodified data. */
static int eager_margin_current(SEXP state, SEXP x, SEXP env, SEXP entry) {
    SEXP cache = VECTOR_ELT(entry, 3);
    return binding(env, s_cache_state) == cache && registry_entry(state, cache) == entry &&
           Rf_asLogical(binding(cache, s_host_cache_valid)) == TRUE &&
           Rf_asLogical(binding(cache, s_modified)) != TRUE &&
           binding(env, s_host_view) == R_NilValue &&
           same_owner(env, x);
}

/* A C NULL denotes an invalid record. A valid record may still have
 * an empty (R NULL) result for a new operation. */
static inline SEXP margin_read(SEXP state, SEXP x, SEXP ref, int key) {
    SEXP env = R_WeakRefKey(ref);
    if (env == R_NilValue || R_existsVarInFrame(env, s_host_deferred)) return NULL;
    SEXP saved = PROTECT(R_WeakRefValue(ref));
    const SEXP *r = DATAPTR_RO(saved);
    SEXP result = NULL;
    /* Deserialization and slot replacements never inherit the owner's
     * identity. A device write, even through an alias, takes precedence. */
    if (r[M_OWNER] == x && binding(state, s_residency_generation) == r[M_GENERATION] &&
        (r[M_ENTRY] == R_NilValue ? !R_existsVarInFrame(env, s_cache_state) :
         key < M_SCALAR && eager_margin_current(state, x, env, r[M_ENTRY]))) {
        SEXP registry = PROTECT(binding(state, s_backends));
        SEXP device = r[M_DEVICE], data = r[M_VALUES];
        if (Rf_getAttrib(x, s_x) == data && XLENGTH(data) == XLENGTH(r[M_SNAPSHOT]) &&
            original_cpu(state, registry) &&
            (device == R_NilValue ||
             (binding(registry, device) == r[M_DRIVER] &&
              binding(state, s_default_policy) == r[M_SESSION] &&
              Rf_GetOption1(r[M_OVERRIDE]) == R_NilValue)) &&
            !memcmp(REAL_RO(data), REAL_RO(r[M_SNAPSHOT]), XLENGTH(data) * sizeof(double)))
            result = key < 0 ? saved : r[key];
        UNPROTECT(1);
    }
    UNPROTECT(1);
    return result;
}

static inline R_xlen_t result_limit(int key) {
    return key == M_VECTOR ? 2 * MARGIN_CELLS : MARGIN_LENGTH;
}

/* Store what a later read has to find unchanged. Return 0 if the backend
 * does not allow reuse, or if an eager owner has no current registry entry
 * or a stale host copy. */
static int margin_rules(SEXP state, SEXP x, SEXP env, SEXP rec, int eager) {
    am_view a;
    SEXP registry = PROTECT(binding(state, s_backends));
    SEXP entry = PROTECT(eager && matrix_slots(x, &a, 0) ?
                         cached_margin_entry(state, registry, x, &a) : R_NilValue);
    int ok = !eager || (entry != R_NilValue && eager_margin_current(state, x, env, entry));
    SEXP pref = PROTECT(eager && ok ? VECTOR_ELT(entry, 0) : Rf_getAttrib(x, s_preferred_backend));
    if (eager && ok) SET_VECTOR_ELT(rec, M_ENTRY, entry);
    if (ok && (eager || string_value(pref) != name_cpu)) {
        SEXP policy = PROTECT(Rf_getAttrib(x, s_policy));
        SEXP rule = PROTECT(cold_support(state, registry, pref, policy));
        /* For cold data, rule out both axes independently of calibration. */
        ok = rule != R_NilValue && (eager ||
            (matrix_slots(x, &a, 0) && dense_cpu(rule, s_rowSums, &a) &&
             dense_cpu(rule, s_colSums, &a)));
        if (ok) {
            SET_VECTOR_ELT(rec, M_DEVICE, Rf_installTrChar(string_value(pref)));
            SET_VECTOR_ELT(rec, M_DRIVER, VECTOR_ELT(rule, 0));
            SET_VECTOR_ELT(rec, M_OVERRIDE, VECTOR_ELT(rule, 2));
            SET_VECTOR_ELT(rec, M_SESSION, binding(state, s_default_policy));
        }
        UNPROTECT(2);
    }
    UNPROTECT(3);
    return ok;
}

static void margin_record(SEXP state, SEXP x, SEXP data, SEXP env, int key,
                          SEXP result, margin_slot *slot) {
    int eager = R_existsVarInFrame(env, s_cache_state);
    if (eager && (key >= M_SCALAR || XLENGTH(data) > EAGER_MARGIN_CELLS)) return;
    /* Cold owners require a confirmed registry miss in this generation.
     * For eager owners the registered driver must explicitly allow reuse. */
    SEXP generation = PROTECT(binding(state, s_residency_generation));
    if (!eager && generation != R_NilValue && binding(env, s_host_only) != generation) {
        UNPROTECT(1);
        return;
    }
    SEXP rec = PROTECT(Rf_allocVector(VECSXP, M_SIZE));
    SET_VECTOR_ELT(rec, M_GENERATION, generation);
    if (!margin_rules(state, x, env, rec, eager)) {
        UNPROTECT(2);
        return;
    }
    SEXP copy = PROTECT(Rf_allocVector(REALSXP, XLENGTH(data)));
    memcpy(REAL(copy), REAL_RO(data), XLENGTH(data) * sizeof(double));
    SET_VECTOR_ELT(rec, M_OWNER, x);
    SET_VECTOR_ELT(rec, M_VALUES, data);
    SET_VECTOR_ELT(rec, M_SNAPSHOT, copy);
    SET_VECTOR_ELT(rec, key, result);
    /* R edits must copy both objects. Defend against writes through a
     * shared native input buffer as well by comparing the stored bytes. */
    MARK_NOT_MUTABLE(x);
    MARK_NOT_MUTABLE(result);
    SEXP ref = PROTECT(R_MakeWeakRef(env, rec, R_NilValue, FALSE));
    if (slot->recent == (uintptr_t)x && margin_refs) {
        if (slot->ref) R_RunWeakRefFinalizer(slot->ref);
        SET_VECTOR_ELT(margin_refs, slot - margin_slots, ref);
        slot->ref = ref;
        slot->admit = 0;
    }
    UNPROTECT(4);
}

static void margin_save(SEXP state, SEXP x, int key,
                        SEXP result, margin_slot *slot) {
    SEXP data = PROTECT(Rf_getAttrib(x, s_x)), env = PROTECT(Rf_getAttrib(x, s_finalizer_env));
    if (!ALTREP(data) && XLENGTH(data) <= MARGIN_CELLS && XLENGTH(result) <= result_limit(key) &&
        string_value(Rf_getAttrib(x, R_ClassSymbol)) == cls_dense &&
        Rf_getAttrib(result, R_NamesSymbol) == R_NilValue &&
        TYPEOF(env) == ENVSXP && !R_existsVarInFrame(env, s_host_deferred))
        margin_record(state, x, data, env, key, result, slot);
    UNPROTECT(2);
}

SEXP am_cpu_context(SEXP state, SEXP active) {
    if (TYPEOF(state) != ENVSXP || TYPEOF(active) != LGLSXP || XLENGTH(active) != 1 ||
        LOGICAL(active)[0] == NA_LOGICAL)
        Rf_error("invalid amatrix CPU context");
    int current = context_ref && R_WeakRefKey(context_ref) == state;
    if (LOGICAL(active)[0] == TRUE) {
        if (current) return R_NilValue;
        clear_margins();
        SEXP refs = PROTECT(Rf_allocVector(VECSXP, MARGIN_SLOTS));
        R_PreserveObject(refs);
        margin_refs = refs;
        UNPROTECT(1);
        SEXP ref = PROTECT(R_MakeWeakRef(state, R_NilValue, R_NilValue, FALSE));
        R_PreserveObject(ref);
        if (context_ref) R_ReleaseObject(context_ref);
        context_ref = ref;
        UNPROTECT(1);
    } else if (current) {
        clear_margins();
        R_ReleaseObject(context_ref);
        context_ref = NULL;
    }
    return R_NilValue;
}

static inline SEXP margin_lookup(SEXP state, SEXP x, int key, margin_slot *slot) {
    if (slot && slot->recent == (uintptr_t)x && !slot->admit && slot->ref) {
        SEXP cached = margin_read(state, x, slot->ref, key);
        if (cached && cached != R_NilValue) {
            if (slot->repeats < MARGIN_LONG) ++slot->repeats;
            return cached;
        }
        if (!cached) {
            slot->repeats = 0;
            slot->admit = MARGIN_WARMUP;
        }
    }
    return R_NilValue;
}

static inline void margin_update(SEXP state, SEXP x, int key, SEXP ans, margin_slot *slot) {
    if (slot->recent != (uintptr_t)x) {
        slot->admit = slot->repeats >= MARGIN_LONG ? MARGIN_SHORT :
                      slot->repeats >= MARGIN_SHORT ? MARGIN_LONG : MARGIN_WARMUP;
        slot->recent = (uintptr_t)x;
        slot->repeats = 1;
    } else if (slot->admit > 0 && ++slot->repeats == slot->admit) {
        PROTECT(ans);
        slot->admit = -1;
        margin_save(state, x, key, ans, slot);
        UNPROTECT(1);
    } else if (!slot->admit && slot->ref && XLENGTH(ans) <= result_limit(key)) {
        /* Only extend an unchanged snapshot after the full CPU call. */
        PROTECT(ans);
        SEXP rec = margin_read(state, x, slot->ref, -1);
        if (rec) {
            PROTECT(rec);
            if (Rf_getAttrib(ans, R_NamesSymbol) == R_NilValue) {
                MARK_NOT_MUTABLE(ans);
                SET_VECTOR_ELT(rec, key, ans);
            }
            UNPROTECT(1);
        }
        UNPROTECT(1);
    }
}

/* One optional vector per warm input. The result type distinguishes
 * logical, integer and repeated double values. For whole repetitions
 * the output length uniquely identifies the repeat count. */
static SEXP dense_vector(SEXP x, SEXP data, SEXPTYPE type, R_xlen_t size) {
    R_xlen_t n = XLENGTH(data);
    margin_slot *slot = n >= 128 && n <= MARGIN_CELLS && size <= 2 * MARGIN_CELLS
                      ? margin_find(x) : NULL;
    SEXP state = PROTECT(slot && context_ref ? R_WeakRefKey(context_ref) : R_NilValue);
    if (slot) {
        SEXP known = margin_lookup(state, x, M_VECTOR, slot);
        if (TYPEOF(known) == (int)type && XLENGTH(known) == size) {
            UNPROTECT(1);
            return known;
        }
    }
    SEXP ans = PROTECT(Rf_allocVector(type, size));
    const double *p = REAL(data);
    if (type == REALSXP) {
        double *out = REAL(ans);
        for (R_xlen_t i = 0; i < size; i += n)
            memcpy(out + i, p, n * sizeof(double));
    } else if (type == LGLSXP) {
        int *restrict out = LOGICAL(ans);
        for (R_xlen_t i = 0; i < n; ++i)
            out[i] = isnan(p[i]) ? NA_LOGICAL : p[i] != 0;
    } else {
        int *restrict out = INTEGER(ans);
        int invalid = 0;
        for (R_xlen_t i = 0; i < n; ++i) {
            double v = p[i];
            int ok = v > INT_MIN && v < (double)INT_MAX + 1;
            invalid |= !ok;
            out[i] = ok ? (int)v : NA_INTEGER;
        }
        /* R owns range warnings. Never reuse or suppress one. */
        if (invalid) {
            UNPROTECT(2);
            return Rf_coerceVector(data, INTSXP);
        }
    }
    if (slot) margin_update(state, x, M_VECTOR, ans, slot);
    UNPROTECT(2);
    return ans;
}

/* Check the method and host copy before forcing any of the dots.
 * Small vectors go straight to base rep. TRUE selects the bulk path,
 * and NULL defers to Matrix (including a user's replacement method). */
SEXP am_repeat_input(SEXP x) {
    SEXP data = am_summary_data(x, s_rep);
    if (data == R_NilValue || XLENGTH(data) < 256) return data;
    return Rf_ScalarLogical(TRUE);
}

SEXP am_dense_repeat(SEXP x, SEXP data, SEXP times) {
    if (TYPEOF(data) != REALSXP || ALTREP(data) || Rf_isObject(data) ||
        (TYPEOF(times) != INTSXP && TYPEOF(times) != REALSXP) ||
        XLENGTH(times) != 1 || Rf_isObject(times) || ALTREP(times) ||
        Rf_getAttrib(x, s_x) != data)
        return R_NilValue;
    double copies = Rf_asReal(times);
    R_xlen_t n = XLENGTH(data);
    if (!(copies >= 1 && copies <= INT_MAX) || copies != (int)copies ||
        !n || n > INT_MAX / (int)copies)
        return R_NilValue;
    return dense_vector(x, data, REALSXP, n * (int)copies);
}

static SEXP ordered_total(SEXP data, int product, int omit) {
    R_xlen_t n = XLENGTH(data);
    const double *p = REAL(data);
    long double v;
    if (product) {
        v = 1;
        if (omit) {
            for (R_xlen_t i = 0; i < n; ++i) v *= isnan(p[i]) ? 1 : p[i];
        } else {
            for (R_xlen_t i = 0; i < n; ++i) v *= p[i];
        }
    } else {
        v = 0;
        if (omit) {
            for (R_xlen_t i = 0; i < n; ++i) v += isnan(p[i]) ? 0 : p[i];
        } else {
            for (R_xlen_t i = 0; i < n; ++i) v += p[i];
        }
    }
    return fabsl(v) <= DBL_MAX ? Rf_ScalarReal((double)v) : R_NilValue;
}

/* Reading a snapshot costs more than adding a handful of values.
 * The corrected mean needs two passes and repays that check sooner. */
static SEXP dense_total(SEXP x, SEXP data, int kind, int omit) {
    int index = M_SCALAR + 2 * kind + omit;
    R_xlen_t n = XLENGTH(data);
    margin_slot *slot = n >= (kind == 2 ? 128 : 512) && n <= MARGIN_CELLS
                      ? margin_find(x) : NULL;
    SEXP state = PROTECT(slot && context_ref ? R_WeakRefKey(context_ref) : R_NilValue);
    if (slot) {
        SEXP known = margin_lookup(state, x, index, slot);
        if (known != R_NilValue) {
            UNPROTECT(1);
            return known;
        }
    }
    SEXP ans = kind == 2 ? dense_mean(data, omit) : ordered_total(data, kind, omit);
    if (slot && ans != R_NilValue) margin_update(state, x, index, ans, slot);
    UNPROTECT(1);
    return ans;
}

SEXP am_dense_mean(SEXP x, SEXP data, SEXP remove) {
    int omit = margin_flag(remove);
    if (omit == NA_LOGICAL || TYPEOF(data) != REALSXP || ALTREP(data) ||
        Rf_getAttrib(x, s_x) != data) return R_NilValue;
    return dense_total(x, data, 2, omit);
}

/* Resolve a current installed method before using general dense data.
 * Sum and product accumulate in slot order. Non-finite totals (including
 * overflow) have release-specific behavior, so defer them to Matrix. */
SEXP am_dense_summary(SEXP x, SEXP op, SEXP remove) {
    int omit = 0;
    SEXP key = op;
    if (TYPEOF(op) == STRSXP) {
        SEXP name = string_value(op);
        omit = margin_flag(remove);
        if (name == R_NilValue || name == NA_STRING || !CHAR(name)[0] ||
            omit == NA_LOGICAL) return R_NilValue;
        key = Rf_installTrChar(name);
    }
    SEXP data = am_summary_data(x, key);
    if (data == R_NilValue) return R_NilValue;
    R_xlen_t n = XLENGTH(data);
    if (key == op_integer || key == op_logical) {
        SEXPTYPE type = key == op_integer ? INTSXP : LGLSXP;
        return n < 32 ? Rf_coerceVector(data, type) : dense_vector(x, data, type, n);
    }
    const double *p = REAL(data);
    if (key == s_nnzero) {
        if (n > INT_MAX) return R_NilValue;
        int count = 0, missing = 0;
        for (int i = 0; i < (int) n; ++i) {
            missing |= isnan(p[i]);
            count += p[i] != 0;
        }
        return Rf_ScalarInteger(missing ? NA_INTEGER : count);
    }
    if (key == s_sum || key == s_prod)
        return dense_total(x, data, key == s_prod, omit);
    if (key == s_min || key == s_max || key == s_range) {
        R_xlen_t i = 0;
        if (omit) while (i < n && isnan(p[i])) ++i;
        if (i == n) return R_NilValue;
        double lo = p[i], hi = p[i];
        for (; i < n; ++i) {
            if (isnan(p[i])) {
                if (omit) continue;
                return R_NilValue;
            }
            if (p[i] < lo) lo = p[i];
            if (p[i] > hi) hi = p[i];
        }
        if (key == s_min) return Rf_ScalarReal(lo);
        if (key == s_max) return Rf_ScalarReal(hi);
        SEXP ans = Rf_allocVector(REALSXP, 2);
        REAL(ans)[0] = lo;
        REAL(ans)[1] = hi;
        return ans;
    }
    return R_NilValue;
}

static SEXP default_reduce(SEXP x, int kind, SEXP flag) {
    SEXP state = PROTECT(context_ref ? R_WeakRefKey(context_ref) : R_NilValue);
    if (state == R_NilValue) Rf_error("amatrix is no longer loaded");
    /* A NULL pointer marks an omitted flag. An explicit R NULL or any
     * other non-scalar flag goes to the planner with its original value. */
    int remove = flag ? margin_flag(flag) : 0;
    int key = M_RESULT + kind + (remove == TRUE ? 4 : 0);
    margin_slot *slot = remove == NA_LOGICAL || binding(state, s_execution) != R_NilValue ? NULL : margin_find(x);
    SEXP cached = margin_lookup(state, x, key, slot);
    if (cached != R_NilValue) {
        UNPROTECT(1);
        return cached;
    }
    SEXP ans = remove == NA_LOGICAL ? R_NilValue :
               cpu_reduce(state, x, kind, remove, R_NilValue, R_NilValue);
    if (ans != R_NilValue) {
        if (slot) margin_update(state, x, key, ans, slot);
        UNPROTECT(1);
        return ans;
    }

    /* The full planner handles devices, empty means and non-finite data. */
    ans = shared_margin(state, x, kind, remove);
    if (ans != R_NilValue) {
        UNPROTECT(1);
        return ans;
    }
    SEXP fns = PROTECT(binding(state, s_margin_fallback));
    if (TYPEOF(fns) != VECSXP || XLENGTH(fns) != 4)
        Rf_error("invalid amatrix margin handlers");
    ans = flag ? call_pair_handler(VECTOR_ELT(fns, kind), x, flag) :
                 call_matrix_handler(VECTOR_ELT(fns, kind), x);
    UNPROTECT(2);
    return ans;
}

SEXP am_na_rowSums(SEXP x, SEXP flag) { return default_reduce(x, 0, flag); }
SEXP am_na_colSums(SEXP x, SEXP flag) { return default_reduce(x, 1, flag); }
SEXP am_na_rowMeans(SEXP x, SEXP flag) { return default_reduce(x, 2, flag); }
SEXP am_na_colMeans(SEXP x, SEXP flag) { return default_reduce(x, 3, flag); }

SEXP am_default_rowSums(SEXP x)  { return default_reduce(x, 0, NULL); }
SEXP am_default_colSums(SEXP x)  { return default_reduce(x, 1, NULL); }
SEXP am_default_rowMeans(SEXP x) { return default_reduce(x, 2, NULL); }
SEXP am_default_colMeans(SEXP x) { return default_reduce(x, 3, NULL); }

/* Leave partial labels and unusual names arguments to the installed
 * Matrix method. The diagonal is invariant under transposition. */
static SEXP read_diagonal(am_view a, SEXP diagonal) {
    SEXP rows = VECTOR_ELT(a.names, 0), cols = VECTOR_ELT(a.names, 1);
    if (TYPEOF(diagonal) != LGLSXP || XLENGTH(diagonal) != 1 || Rf_isObject(diagonal) ||
        LOGICAL(diagonal)[0] == NA_LOGICAL) return R_NilValue;
    int named = LOGICAL(diagonal)[0] && (rows != R_NilValue || cols != R_NilValue);
    if (named && (a.nr != a.nc || !R_compute_identical(rows, cols, 0))) return R_NilValue;
    int len = a.nr < a.nc ? a.nr : a.nc;
    SEXP ans = PROTECT(Rf_allocVector(REALSXP, len));
    double *out = REAL(ans);
    if (a.p == R_NilValue) {
        if (ALTREP(a.data)) am_untranspose(&a);
        const double *data = am_gram_upper(a.data, a.nr);
        if (!data) data = REAL_RO(a.data);
        R_xlen_t step = (R_xlen_t) a.nr + 1;
        for (int i = 0; i < len; ++i) out[i] = data[i * step];
    } else {
        /* CSC row indices are sorted within each column. Check both
         * bounds before searching, including for empty columns. */
        const int *p = INTEGER(a.p), *i = INTEGER(a.i);
        int nnz = (int) XLENGTH(a.i);
        const double *data = REAL_RO(a.data);
        for (int j = 0; j < len; ++j) {
            int lo = p[j], end = p[j + 1], hi = end;
            if (lo < 0 || hi < lo || hi > nnz) {
                UNPROTECT(1);
                return R_NilValue;
            }
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (i[mid] < j) lo = mid + 1;
                else hi = mid;
            }
            out[j] = lo < end && i[lo] == j ? data[lo] : 0.0;
        }
    }
    if (named) Rf_setAttrib(ans, R_NamesSymbol, rows);
    UNPROTECT(1);
    return ans;
}

SEXP am_cpu_read(SEXP state, SEXP x, SEXP diagonal) {
    am_view a;
    if (!builtin_cpu(state, x, R_NilValue, R_NilValue, NULL) ||
        !view(x, &a)) return R_NilValue;
    if (diagonal != R_NilValue) return read_diagonal(a, diagonal);
    if (a.p != R_NilValue) return R_NilValue;
    return am_host_matrix(a.data, a.dim, a.names);
}

SEXP am_matrix_diagonal(SEXP state, SEXP x, SEXP names) {
    am_view a;
    if (!matrix_view(x, &a) ||
        !matrix_operator(state, s_diag, arg_key[a.p == R_NilValue ? ARG_DGE : ARG_DGC])) return R_NilValue;
    return read_diagonal(a, names);
}

/* Common dense column extraction. Index conversion, named axes, dropping
 * dimensions and nonstandard subscripts remain Matrix's responsibility. */
static SEXP cpu_columns(SEXP state, SEXP x, SEXP j, SEXP drop, int plain, int omitted) {
    am_view a;
    if (TYPEOF(j) != INTSXP || Rf_isObject(j) || XLENGTH(j) > INT_MAX ||
        Rf_getAttrib(j, R_DimSymbol) != R_NilValue ||
        TYPEOF(drop) != LGLSXP || XLENGTH(drop) != 1 || LOGICAL(drop)[0] == NA_LOGICAL ||
        !((plain && matrix_view(x, &a)) ||
          (builtin_cpu(state, x, R_NilValue, R_NilValue, NULL) && view(x, &a))) ||
        a.p != R_NilValue ||
        VECTOR_ELT(a.names, 1) != R_NilValue || Rf_getAttrib(a.names, R_NamesSymbol) != R_NilValue)
        return R_NilValue;
    int n = (int) XLENGTH(j);
    if ((LOGICAL(drop)[0] && (a.nr == 1 || n == 1)) ||
        (double) a.nr * n > R_XLEN_T_MAX) return R_NilValue;
    if (plain && string_value(Rf_getAttrib(x, R_ClassSymbol)) == cls_dge &&
        (Rf_isObject(drop) || !matrix_operator(state, R_BracketSymbol, columns_key[omitted])))
        return R_NilValue;
    const int *index = INTEGER(j);
    for (int k = 0; k < n; ++k)
        if (index[k] < 1 || index[k] > a.nc) return R_NilValue;
    SEXP dims = PROTECT(shape(a.nr, n));
    SEXP data = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t) a.nr * n));
    double *out = REAL(data);
    if (am_gram_upper(a.data, a.nr) && n < a.nc / 4) {
        for (int k = 0; k < n; ++k)
            REAL_GET_REGION(a.data, (R_xlen_t) (index[k]-1) * a.nr, a.nr,
                            out + (R_xlen_t) k * a.nr);
    } else {
        const double *in = REAL_RO(a.data);
        for (int k = 0; k < n; ++k)
            memcpy(out + (R_xlen_t) k * a.nr, in + (R_xlen_t) (index[k]-1) * a.nr,
                   (size_t) a.nr * sizeof(double));
    }
    SEXP ans = am_cpu_wrap(state, plain ? R_NilValue : x, data, dims, a.names, R_NilValue, R_NilValue);
    UNPROTECT(2);
    return ans;
}

SEXP am_cpu_columns(SEXP state, SEXP x, SEXP j, SEXP drop) {
    return cpu_columns(state, x, j, drop, 0, 0);
}

SEXP am_matrix_columns(SEXP state, SEXP x, SEXP j, SEXP drop, SEXP omitted) {
    return cpu_columns(state, x, j, drop, 1, Rf_asLogical(omitted) == TRUE);
}

SEXP am_matrix_read(SEXP state, SEXP x) {
    am_view a;
    if (matrix_view(x, &a) && a.p == R_NilValue && matrix_operator(state, op_read, arg_key[ARG_DGE]))
        return am_host_matrix(a.data, a.dim, a.names);
    if (!Rf_isS4(x)) return R_NilValue;
    SEXP cls = Rf_getAttrib(x, R_ClassSymbol);
    int positive = string_is(cls, "dpoMatrix");
    if ((!positive && !string_is(cls, "dsyMatrix")) || !from_matrix(cls) ||
        !matrix_slots(x, &a, 0) || a.nr != a.nc) return R_NilValue;
    if (!matrix_operator(state, op_read, positive ? s_dpoMatrix : s_dsyMatrix))
        return R_NilValue;
    /* Let the installed Matrix select labels for asymmetric dimnames. */
    SEXP labels = Rf_getAttrib(a.names, R_NamesSymbol);
    if (VECTOR_ELT(a.names, 0) != VECTOR_ELT(a.names, 1) ||
        (labels != R_NilValue && (TYPEOF(labels) != STRSXP || XLENGTH(labels) != 2 ||
         STRING_ELT(labels, 0) != STRING_ELT(labels, 1)))) return R_NilValue;
    int named = VECTOR_ELT(a.names, 0) != R_NilValue || labels != R_NilValue;
    SEXP uplo = Rf_getAttrib(x, s_uplo);
    if (!string_is(uplo, "U") && !string_is(uplo, "L")) return R_NilValue;
    char triangle = CHAR(STRING_ELT(uplo, 0))[0];
    SEXP out = PROTECT(Rf_allocMatrix(REALSXP, a.nr, a.nr));
    am_symmetric_copy(REAL(out), REAL_RO(a.data), a.nr, triangle);
    if (named)
        Rf_setAttrib(out, R_DimNamesSymbol, a.names);
    UNPROTECT(1);
    return out;
}

/* A device may return a full symmetric matrix. Copy its authoritative
 * triangle without writing to a shared backend view. */
SEXP am_matrix_upper(SEXP state, SEXP x) {
    am_view a;
    if (!matrix_view(x, &a) || a.p != R_NilValue || a.nr != a.nc)
        Rf_error("expected a square dense Gram result");
    SEXP data = PROTECT(am_cpu_alloc(state, XLENGTH(a.data)));
    const double *src = am_gram_upper(a.data, a.nr);
    if (!src) src = REAL_RO(a.data);
    am_symmetric_copy(REAL(data), src, a.nr, 'Z');
    SEXP out = am_matrix_result(state, data, a.dim, a.names, R_NilValue, R_NilValue, 1, R_NilValue);
    UNPROTECT(1);
    return out;
}
