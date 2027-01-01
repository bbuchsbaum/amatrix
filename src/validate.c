#include <R.h>
#include <Rinternals.h>
#include <Rversion.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
# include <arm_neon.h>
#elif defined(__x86_64__) && defined(__SSE2__)
# include <emmintrin.h>
#endif

#if R_VERSION < R_Version(4, 5, 0)
# define R_ParentEnv(x) ENCLOS(x)
#endif

/* On the usual attached-package path, look for exactly the expected
 * functions. Inspect bindings before reading them. An active or unlocked
 * binding, a mask, or a classed environment needs the full lookup. */
static int package_bindings(SEXP env, SEXP symbols, SEXP original) {
    R_xlen_t n = XLENGTH(symbols);
    if (TYPEOF(original) != VECSXP || XLENGTH(original) != n || n > 64) return 0;
    uint64_t found = 0;
    R_xlen_t left = n;
    for (; env != R_EmptyEnv; env = R_ParentEnv(env)) {
        /* The standard Autoloads frame may also appear before base. */
        if (Rf_isObject(env)) return 0;
        for (R_xlen_t i = 0; i < n; ++i) {
            uint64_t bit = UINT64_C(1) << i;
            if (found & bit) continue;
            SEXP key = VECTOR_ELT(symbols, i);
            if (TYPEOF(key) != SYMSXP) Rf_error("invalid scope name");
            if (!R_existsVarInFrame(env, key)) continue;
            if (R_BindingIsActive(key, env) || !R_BindingIsLocked(key, env)) return 0;
#if R_VERSION >= R_Version(4, 5, 0)
            SEXP fn = R_getVarEx(key, env, FALSE, R_NilValue);
#else
            SEXP fn = Rf_eval(key, env);
#endif
            if (fn != VECTOR_ELT(original, i)) return 0;
            if (!--left) return 1;
            found |= bit;
        }
    }
    return 0;
}

/* An integer vector identifies local names without forcing promises.
 * With none, NULL means a complete match and FALSE requests mget(). */
SEXP am_scope_lookup(SEXP env, SEXP symbols, SEXP original) {
    if (TYPEOF(env) != ENVSXP || TYPEOF(symbols) != VECSXP)
        Rf_error("invalid scope lookup");
    R_xlen_t n = XLENGTH(symbols);
    SEXP out = R_NilValue;
    for (; env != R_EmptyEnv && env != R_BaseEnv &&
           !R_IsPackageEnv(env) && !R_IsNamespaceEnv(env); env = R_ParentEnv(env)) {
        for (R_xlen_t i = 0; i < n; ++i) {
            if (out != R_NilValue && INTEGER(out)[i]) continue;
            SEXP key = VECTOR_ELT(symbols, i);
            if (TYPEOF(key) != SYMSXP) Rf_error("invalid scope name");
            if (!R_existsVarInFrame(env, key)) continue;
            if (out == R_NilValue) {
                out = PROTECT(Rf_allocVector(INTSXP, n));
                memset(INTEGER(out), 0, n * sizeof(int));
            }
            INTEGER(out)[i] = R_BindingIsActive(key, env) ? 2 : 1;
        }
    }
    if (out == R_NilValue)
        return package_bindings(env, symbols, original) ? R_NilValue : Rf_ScalarLogical(FALSE);
    UNPROTECT(1);
    return out;
}

/* Check the entire input list before forcing even one binding. Use R's
 * duplicate test for equivalent encodings. All scoped function names
 * are ASCII, so a byte comparison is sufficient for masking. */
SEXP am_scope_masked(SEXP inputs, SEXP keys) {
    if (TYPEOF(inputs) != STRSXP || TYPEOF(keys) != STRSXP ||
        !XLENGTH(inputs) || Rf_any_duplicated(inputs, FALSE))
        Rf_error("wrap needs distinct, nonempty input names");
    int masked = 0;
    for (R_xlen_t i = 0; i < XLENGTH(inputs); ++i) {
        SEXP name = STRING_ELT(inputs, i);
        if (name == NA_STRING || !CHAR(name)[0])
            Rf_error("wrap needs distinct, nonempty input names");
        for (R_xlen_t j = 0; !masked && j < XLENGTH(keys); ++j) {
            SEXP key = STRING_ELT(keys, j);
            masked = name == key || !strcmp(CHAR(name), CHAR(key));
        }
    }
    return Rf_ScalarLogical(masked);
}

/* The caller has just resolved the same set of function names, in order.
 * A different pointer is only a miss: R handles equivalent functions,
 * missing constructors, base generics and local replacements as before. */
SEXP am_scope_matches(SEXP visible, SEXP original) {
    if (TYPEOF(visible) != VECSXP || TYPEOF(original) != VECSXP ||
        XLENGTH(visible) != XLENGTH(original)) return Rf_ScalarLogical(FALSE);
    for (R_xlen_t i = 0; i < XLENGTH(visible); ++i)
        if (VECTOR_ELT(visible, i) != VECTOR_ELT(original, i)) return Rf_ScalarLogical(FALSE);
    return Rf_ScalarLogical(TRUE);
}

/* A binary64 value is infinite or NaN (including R's NA) exactly when
 * all 11 exponent bits are set. Keep only the high word of each double.
 * The loads allow unaligned input and never do arithmetic on a NaN. */
#if defined(__aarch64__) && defined(__ARM_NEON)
static inline uint32x4_t high_words(const double *p) {
    uint64x2_t a = vreinterpretq_u64_f64(vld1q_f64(p));
    uint64x2_t b = vreinterpretq_u64_f64(vld1q_f64(p + 2));
    return vshrn_high_n_u64(vshrn_n_u64(a, 32), b, 32);
}
#elif defined(__x86_64__) && defined(__SSE2__)
static inline __m128i high_words(const double *p) {
    __m128 a = _mm_castpd_ps(_mm_loadu_pd(p));
    __m128 b = _mm_castpd_ps(_mm_loadu_pd(p + 2));
    return _mm_castps_si128(_mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1)));
}
#endif

static inline int finite_region(const double *p, R_xlen_t len) {
    R_xlen_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint32x4_t mask = vdupq_n_u32(0x7ff00000);
    uint32x4_t a = vdupq_n_u32(0), b = a;
    for (; i + 7 < len; i += 8) {
        a = vmaxq_u32(a, vandq_u32(high_words(p + i), mask));
        b = vmaxq_u32(b, vandq_u32(high_words(p + i + 4), mask));
    }
    if (vmaxvq_u32(vmaxq_u32(a, b)) == 0x7ff00000) return 0;
#elif defined(__x86_64__) && defined(__SSE2__)
    const __m128i mask = _mm_set1_epi32(0x7ff00000);
    __m128i a = _mm_setzero_si128(), b = a;
    for (; i + 7 < len; i += 8) {
        a = _mm_or_si128(a, _mm_cmpeq_epi32(_mm_and_si128(high_words(p + i), mask), mask));
        b = _mm_or_si128(b, _mm_cmpeq_epi32(_mm_and_si128(high_words(p + i + 4), mask), mask));
    }
    if (_mm_movemask_epi8(_mm_or_si128(a, b))) return 0;
#endif
    int finite = 1;
    for (; i < len; ++i) finite &= isfinite(p[i]) != 0;
    return finite;
}

int am_finite_region(const double *p, R_xlen_t len) { return finite_region(p, len); }

/* Check a real payload without allocating a logical vector as large as the
 * input. Never request a writable pointer from a shared matrix or a lazy
 * device result. Read pointerless ALTREP vectors in bounded regions. */
SEXP am_all_finite(SEXP x) {
    if (TYPEOF(x) != REALSXP) Rf_error("expected a double vector");
    const R_xlen_t n = XLENGTH(x);
    const double *data = DATAPTR_OR_NULL(x);
    double region[1024];
    for (R_xlen_t pos = 0; pos < n; ) {
        const double *p;
        R_xlen_t len = n - pos;
        if (data) {
            if (len > 1048576) len = 1048576;
            p = data + pos;
        } else {
            if (len > 1024) len = 1024;
            R_xlen_t count = REAL_GET_REGION(x, pos, len, region);
            if (count <= 0 || count > len) Rf_error("incomplete numeric region");
            len = count;
            p = region;
        }
        if (!finite_region(p, len)) return Rf_ScalarLogical(FALSE);
        pos += len;
        if (pos < n && (data || pos % 1048576 == 0)) R_CheckUserInterrupt();
    }
    return Rf_ScalarLogical(TRUE);
}
