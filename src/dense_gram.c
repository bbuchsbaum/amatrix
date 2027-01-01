#define USE_FC_LEN_T
#include "cpu_fast.h"
#include <R_ext/Altrep.h>
#include <R_ext/BLAS.h>
#include <R_ext/Rdynload.h>
#include <string.h>

/* Each worker owns whole output columns. Copy the stored half in
 * contiguous runs and transpose blocks of the other half. 'Z' packs
 * a full device result into upper-triangular Matrix storage. */
struct symmetric_copy {
  double *out;
  const double *src;
  R_xlen_t n;
  int workers;
  char uplo;
};

static void symmetric_columns(void *ctx, size_t part) {
  const struct symmetric_copy *work = ctx;
  const R_xlen_t n = work->n, blocks = (n + 7) / 8;
  const R_xlen_t begin = blocks * part / work->workers;
  const R_xlen_t end = blocks * (part + 1) / work->workers;
  const double *restrict src = work->src;
  double *restrict out = work->out;
  int upper = work->uplo != 'L';
  for (R_xlen_t block = begin; block < end; ++block) {
    R_xlen_t base = block * 8, limit = base + 8 < n ? base + 8 : n;
    for (R_xlen_t j = base; j < limit; ++j) {
      R_xlen_t start = j * n + (upper ? 0 : j);
      memcpy(out + start, src + start, (size_t) (upper ? j + 1 : n - j) * sizeof(double));
      if (work->uplo == 'Z') {
        memset(out + start + j + 1, 0, (size_t) (n - j - 1) * sizeof(double));
      } else {
        for (R_xlen_t i = upper ? j + 1 : base; i < (upper ? limit : j); ++i)
          out[j * n + i] = src[i * n + j];
      }
    }
    if (work->uplo == 'Z') continue;
    R_xlen_t i = upper ? limit : 0, stop = upper ? n : base;
    if (limit - base == 8) {
      for (; i + 3 < stop; i += 4) {
        const double *a = src + i * n + base, *b = a + n, *c = b + n, *d = c + n;
        for (int t = 0; t < 8; ++t) {
          double *target = out + (base + t) * n + i;
          target[0] = a[t]; target[1] = b[t]; target[2] = c[t]; target[3] = d[t];
        }
      }
    }
    for (; i < stop; ++i)
      for (R_xlen_t j = base; j < limit; ++j)
        out[j * n + i] = src[i * n + j];
  }
}

void am_symmetric_copy(double *out, const double *src, int n, char uplo) {
  int workers = n < 512 ? 1 : am_cpu_workers(n < 1024 ? 2 : 4);
  struct symmetric_copy work = {out, src, n, workers, uplo};
  if (workers == 1) symmetric_columns(&work, 0);
  else am_cpu_for(workers, &work, symmetric_columns);
}

/* Read four adjacent columns together and write contiguous runs of four
 * doubles. Keep only eight output columns active to limit cache conflicts
 * when the leading dimension is a power of two. */
static void mirror_upper(double *out, R_xlen_t n) {
  for (R_xlen_t base = 0; base < n; base += 8) {
    R_xlen_t end = base + 8 < n ? base + 8 : n;
    for (R_xlen_t j = base; j < end; ++j)
      for (R_xlen_t i = base; i < j; ++i)
        out[j + i * n] = out[i + j * n];
    R_xlen_t j = end;
    for (; j + 3 < n; j += 4) {
      const double *a = out + base + j * n, *b = a + n, *c = b + n, *d = c + n;
      for (R_xlen_t i = 0; i < 8; ++i) {
        double *t = out + (base + i) * n + j;
        t[0] = a[i]; t[1] = b[i]; t[2] = c[i]; t[3] = d[i];
      }
    }
    for (; j < n; ++j)
      for (R_xlen_t i = base; i < end; ++i)
        out[j + i * n] = out[i + j * n];
  }
}

/* Pending Gram results retain the upper triangle returned by BLAS. Scalar
 * access, a few columns and a symmetric matrix-vector product can use that
 * triangle directly. The first contiguous read completes the lower half in
 * place. Once a pointer has escaped, never assume symmetry again. */
static R_altrep_class_t gram;

static R_xlen_t gram_length(SEXP x) {
  return XLENGTH(R_altrep_data1(x));
}

static double gram_element(SEXP x, R_xlen_t i) {
  SEXP dim = R_altrep_data2(x);
  if (dim != R_NilValue) {
    R_xlen_t n = INTEGER(dim)[0], row = i % n, col = i / n;
    if (row > col) i = col + row * n;
  }
  return REAL(R_altrep_data1(x))[i];
}

static R_xlen_t gram_region(SEXP x, R_xlen_t i, R_xlen_t count, double *out) {
  R_xlen_t len = gram_length(x);
  if (i < 0 || i >= len || count <= 0) return 0;
  if (count > len - i) count = len - i;
  SEXP dim = R_altrep_data2(x);
  const double *data = REAL(R_altrep_data1(x));
  if (dim == R_NilValue) {
    memcpy(out, data + i, (size_t) count * sizeof(double));
    return count;
  }
  R_xlen_t n = INTEGER(dim)[0], row = i % n, col = i / n;
  for (R_xlen_t left = count; left; ++col, row = 0) {
    R_xlen_t block = left < n - row ? left : n - row;
    R_xlen_t end = row + block;
    if (row <= col) {
      R_xlen_t stop = end <= col ? end : col + 1;
      memcpy(out, data + col * n + row, (size_t) (stop - row) * sizeof(double));
      out += stop - row;
      row = stop;
    }
    for (; row < end; ++row) *out++ = data[row * n + col];
    left -= block;
  }
  return count;
}

static void *gram_pointer(SEXP x, Rboolean writable) {
  SEXP dim = R_altrep_data2(x);
  double *data = REAL(R_altrep_data1(x));
  if (dim != R_NilValue) {
    mirror_upper(data, INTEGER(dim)[0]);
    R_set_altrep_data2(x, R_NilValue);
  }
  return data;
}

static const void *gram_pointer_or_null(SEXP x) {
  return R_altrep_data2(x) == R_NilValue ? REAL(R_altrep_data1(x)) : NULL;
}

const double *am_gram_upper(SEXP x, int n) {
  if (!ALTREP(x) || !R_altrep_inherits(x, gram)) return NULL;
  SEXP dim = R_altrep_data2(x);
  return dim != R_NilValue && INTEGER(dim)[0] == n ? REAL(R_altrep_data1(x)) : NULL;
}

void am_gram_init(DllInfo *dll) {
  gram = R_make_altreal_class("dense_gram", "amatrix", dll);
  R_set_altrep_Length_method(gram, gram_length);
  R_set_altreal_Elt_method(gram, gram_element);
  R_set_altreal_Get_region_method(gram, gram_region);
  R_set_altvec_Dataptr_method(gram, gram_pointer);
  R_set_altvec_Dataptr_or_null_method(gram, gram_pointer_or_null);
}

SEXP am_dense_gram(SEXP state, SEXP data, SEXP dim, SEXP transpose) {
  if (TYPEOF(data) != REALSXP || TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2 ||
      TYPEOF(transpose) != LGLSXP || XLENGTH(transpose) != 1 ||
      LOGICAL(transpose)[0] == NA_LOGICAL)
    error("invalid dense Gram arguments");

  return am_gram_data(state, data, dim, LOGICAL(transpose)[0], 0);
}

/* Matrix's dpoMatrix stores the upper triangle with a zero-filled
 * lower triangle. A general wrapper represents the full symmetric data. */
SEXP am_gram_data(SEXP state, SEXP data, SEXP dim, int trans, int triangle) {
  const int rows = INTEGER(dim)[0], cols = INTEGER(dim)[1];
  const int n = trans ? rows : cols, k = trans ? cols : rows;
  if (rows < 0 || cols < 0 || (double) rows * cols != XLENGTH(data) ||
      (double) n * n > R_XLEN_T_MAX)
    error("invalid dense Gram dimensions");

  const R_xlen_t len = (R_xlen_t) n * n;
  SEXP result = PROTECT(am_cpu_alloc(state, len));
  double *out = REAL(result);
  if (n && k) {
    const double one = 1.0, zero = 0.0;
    /* One contiguous clear is faster than touching each half-column
     * separately. No uninitialized storage even in the private vector. */
    if (triangle || n >= 96) memset(out, 0, (size_t) len * sizeof(double));
    int direct = am_direct_product(state, data, data, out, n, n, k, !trans, trans, 1);
    int blocked = !direct &&
                  am_blocked_product(state, data, data, out, n, n, k, !trans, trans, 1);
    if (!direct && !blocked)
      F77_CALL(dsyrk)("U", trans ? "N" : "T", &n, &k, &one, REAL_RO(data),
                      &rows, &zero, out, &n FCONE FCONE);
    if (triangle) {
      /* A blocked diagonal tile can straddle the lower half. */
      if (blocked)
        for (int col = 0; col < n - 1; ++col)
          memset(out + (R_xlen_t) col * n + col + 1, 0, (size_t) (n - col - 1) * sizeof(double));
      UNPROTECT(1);
      return result;
    }
    if (n >= 96) {
      SEXP size = PROTECT(Rf_ScalarInteger(n));
      SEXP ans = R_new_altrep(gram, result, size);
      UNPROTECT(2);
      return ans;
    }
    mirror_upper(out, n);
  } else if (len) {
    memset(out, 0, (size_t) len * sizeof(double));
  }
  UNPROTECT(1);
  return result;
}
