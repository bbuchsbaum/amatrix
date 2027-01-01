#include <R.h>
#include <float.h>
#include <Rinternals.h>
#include <R_ext/Altrep.h>
#include <R_ext/Rdynload.h>
#include <stdbool.h>
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef HAVE_MLXC
#include <R_ext/Lapack.h>
#include <mlx/c/mlx.h>
#include <mlx/c/linalg.h>
#include <unistd.h>
#if defined(__APPLE__) && defined(__aarch64__)
#include <dispatch/dispatch.h>
#include <arm_neon.h>
#define MLX_PARALLEL_COPY
static pid_t mlx_owner;
static SEXP mlx_threads;
#endif

extern bool amatrix_mlx_has_device(void);

typedef struct {
  char* key;
  mlx_array array;
  SEXP na_bits; /* NULL on an ordinary array, otherwise a preserved missing-value map */
  SEXP sum_bits[2]; /* NA positions for each axis of this immutable array */
  bool in_use;
} amatrix_mlx_resident_entry;

static amatrix_mlx_resident_entry* amatrix_mlx_registry = NULL;
static size_t amatrix_mlx_registry_capacity = 0;

static void amatrix_mlx_free_array_if_needed(mlx_array arr);

/* A cast to float loses R's NA payload. Only operations with known
 * missing positions transfer this map. Reusing a key never does. */
static void clear_na_bits(amatrix_mlx_resident_entry *entry) {
  for (int axis = 0; axis < 2; ++axis) {
    if (entry->sum_bits[axis] && entry->sum_bits[axis] != R_NilValue)
      R_ReleaseObject(entry->sum_bits[axis]);
    entry->sum_bits[axis] = NULL;
  }
  if (entry->na_bits) {
    R_ReleaseObject(entry->na_bits);
    entry->na_bits = NULL;
  }
}

static void amatrix_mlx_registry_init(void) {
  if (amatrix_mlx_registry != NULL) {
    return;
  }

  amatrix_mlx_registry_capacity = 128;
  amatrix_mlx_registry = (amatrix_mlx_resident_entry*) calloc(amatrix_mlx_registry_capacity, sizeof(amatrix_mlx_resident_entry));
  if (amatrix_mlx_registry == NULL) {
    error("failed to allocate mlx residency registry");
  }
}

static amatrix_mlx_resident_entry* amatrix_mlx_registry_find(const char* key) {
  amatrix_mlx_registry_init();

  for (size_t idx = 0; idx < amatrix_mlx_registry_capacity; ++idx) {
    if (amatrix_mlx_registry[idx].in_use && strcmp(amatrix_mlx_registry[idx].key, key) == 0) {
      return &amatrix_mlx_registry[idx];
    }
  }

  return NULL;
}

static amatrix_mlx_resident_entry* amatrix_mlx_registry_reserve(const char* key) {
  amatrix_mlx_resident_entry* existing = amatrix_mlx_registry_find(key);
  if (existing != NULL) {
    clear_na_bits(existing);
    amatrix_mlx_free_array_if_needed(existing->array);
    existing->array = mlx_array_new();
    return existing;
  }

  size_t idx = 0;
  while (idx < amatrix_mlx_registry_capacity && amatrix_mlx_registry[idx].in_use)
    ++idx;
  if (idx == amatrix_mlx_registry_capacity) {
    /* Operations hold MLX handles by value. No entry pointer survives a
     * subsequent reserve, so the table itself can grow without copying data. */
    if (idx > SIZE_MAX / (2 * sizeof(*amatrix_mlx_registry)))
      error("mlx residency registry is too large");
    amatrix_mlx_resident_entry* table =
      realloc(amatrix_mlx_registry, 2 * idx * sizeof(*table));
    if (!table) error("failed to grow mlx residency registry");
    memset(table + idx, 0, idx * sizeof(*table));
    amatrix_mlx_registry = table;
    amatrix_mlx_registry_capacity = 2 * idx;
  }
  amatrix_mlx_resident_entry* slot = &amatrix_mlx_registry[idx];
  slot->key = strdup(key);
  if (!slot->key) error("failed to allocate mlx resident key");
  slot->array = mlx_array_new();
  slot->in_use = true;
  return slot;
}

static void amatrix_mlx_registry_drop(const char* key) {
  amatrix_mlx_resident_entry* entry = amatrix_mlx_registry_find(key);
  if (entry == NULL) {
    return;
  }

  if (entry->key != NULL) {
    free(entry->key);
    entry->key = NULL;
  }
  clear_na_bits(entry);
  amatrix_mlx_free_array_if_needed(entry->array);
  entry->array = mlx_array_new();
  entry->in_use = false;
}
#endif

/* ── Sparse CSC resident store ─────────────────────────────────────────────
 * Caches CSC arrays (values, col-pointers, row-indices, dims) in C memory
 * so that repeated SpMM calls (e.g. irlba Lanczos iterations) avoid the
 * R→C copy overhead on every call.
 */
typedef struct {
  char*   key;
  double* values;   /* NNZ values (col-major CSC) */
  int*    p;        /* col pointers, length ncol+1 */
  int*    i;        /* row indices,  length NNZ    */
  int     nrow;
  int     ncol;
  int     nnz;
  bool    in_use;
#ifdef HAVE_MLXC
  mlx_array csr_values;
  mlx_array csr_row_ptr;
  mlx_array csr_col_idx;
  mlx_array coo_values_col;
  mlx_array coo_row_idx;
  mlx_array coo_col_idx;
#endif
} amatrix_mlx_sparse_entry;

static amatrix_mlx_sparse_entry* amatrix_mlx_sparse_registry = NULL;
static size_t amatrix_mlx_sparse_registry_capacity = 0;

#ifdef HAVE_MLXC
#define AMATRIX_MLX_SPMM_TILE_COLS 32
#define AMATRIX_MLX_SPMM_TILE_MIN_COLS 16
#define AMATRIX_MLX_SPMM_GATHER_CHUNK_NNZ 4096

static mlx_fast_metal_kernel amatrix_mlx_spmm_csr_scalar_kernel = {0};
static mlx_fast_metal_kernel amatrix_mlx_spmm_csr_tiled_kernel = {0};
#endif

static void amatrix_mlx_sparse_registry_init(void) {
  if (amatrix_mlx_sparse_registry != NULL) return;
  amatrix_mlx_sparse_registry_capacity = 32;
  amatrix_mlx_sparse_registry = (amatrix_mlx_sparse_entry*)
      calloc(amatrix_mlx_sparse_registry_capacity, sizeof(amatrix_mlx_sparse_entry));
  if (amatrix_mlx_sparse_registry == NULL)
    error("failed to allocate mlx sparse residency registry");
}

static amatrix_mlx_sparse_entry* amatrix_mlx_sparse_registry_find(const char* key) {
  amatrix_mlx_sparse_registry_init();
  for (size_t idx = 0; idx < amatrix_mlx_sparse_registry_capacity; ++idx) {
    if (amatrix_mlx_sparse_registry[idx].in_use &&
        strcmp(amatrix_mlx_sparse_registry[idx].key, key) == 0)
      return &amatrix_mlx_sparse_registry[idx];
  }
  return NULL;
}

static void amatrix_mlx_sparse_entry_free_data(amatrix_mlx_sparse_entry* entry) {
  if (entry->values) { free(entry->values); entry->values = NULL; }
  if (entry->p)      { free(entry->p);      entry->p = NULL; }
  if (entry->i)      { free(entry->i);      entry->i = NULL; }
#ifdef HAVE_MLXC
  amatrix_mlx_free_array_if_needed(entry->csr_values);
  amatrix_mlx_free_array_if_needed(entry->csr_row_ptr);
  amatrix_mlx_free_array_if_needed(entry->csr_col_idx);
  amatrix_mlx_free_array_if_needed(entry->coo_values_col);
  amatrix_mlx_free_array_if_needed(entry->coo_row_idx);
  amatrix_mlx_free_array_if_needed(entry->coo_col_idx);
  entry->csr_values = mlx_array_new();
  entry->csr_row_ptr = mlx_array_new();
  entry->csr_col_idx = mlx_array_new();
  entry->coo_values_col = mlx_array_new();
  entry->coo_row_idx = mlx_array_new();
  entry->coo_col_idx = mlx_array_new();
#endif
  if (entry->key)    { free(entry->key);    entry->key = NULL; }
  entry->in_use = false;
}

static amatrix_mlx_sparse_entry* amatrix_mlx_sparse_registry_reserve(const char* key) {
  amatrix_mlx_sparse_entry* existing = amatrix_mlx_sparse_registry_find(key);
  if (existing != NULL) {
    /* Free old data, reuse slot */
    if (existing->values) free(existing->values);
    if (existing->p) free(existing->p);
    if (existing->i) free(existing->i);
    existing->values = NULL;
    existing->p = NULL;
    existing->i = NULL;
#ifdef HAVE_MLXC
    amatrix_mlx_free_array_if_needed(existing->csr_values);
    amatrix_mlx_free_array_if_needed(existing->csr_row_ptr);
    amatrix_mlx_free_array_if_needed(existing->csr_col_idx);
    amatrix_mlx_free_array_if_needed(existing->coo_values_col);
    amatrix_mlx_free_array_if_needed(existing->coo_row_idx);
    amatrix_mlx_free_array_if_needed(existing->coo_col_idx);
    existing->csr_values = mlx_array_new();
    existing->csr_row_ptr = mlx_array_new();
    existing->csr_col_idx = mlx_array_new();
    existing->coo_values_col = mlx_array_new();
    existing->coo_row_idx = mlx_array_new();
    existing->coo_col_idx = mlx_array_new();
#endif
    return existing;
  }

  amatrix_mlx_sparse_registry_init();
  for (size_t idx = 0; idx < amatrix_mlx_sparse_registry_capacity; ++idx) {
    if (!amatrix_mlx_sparse_registry[idx].in_use) {
      amatrix_mlx_sparse_registry[idx].in_use = true;
      amatrix_mlx_sparse_registry[idx].key = strdup(key);
      amatrix_mlx_sparse_registry[idx].values = NULL;
      amatrix_mlx_sparse_registry[idx].p = NULL;
      amatrix_mlx_sparse_registry[idx].i = NULL;
#ifdef HAVE_MLXC
      amatrix_mlx_sparse_registry[idx].csr_values = mlx_array_new();
      amatrix_mlx_sparse_registry[idx].csr_row_ptr = mlx_array_new();
      amatrix_mlx_sparse_registry[idx].csr_col_idx = mlx_array_new();
      amatrix_mlx_sparse_registry[idx].coo_values_col = mlx_array_new();
      amatrix_mlx_sparse_registry[idx].coo_row_idx = mlx_array_new();
      amatrix_mlx_sparse_registry[idx].coo_col_idx = mlx_array_new();
#endif
      if (amatrix_mlx_sparse_registry[idx].key == NULL)
        error("failed to allocate mlx sparse resident key");
      return &amatrix_mlx_sparse_registry[idx];
    }
  }

  error("mlx sparse residency registry is full");
  return NULL;
}

static void amatrix_mlx_sparse_registry_drop(const char* key) {
  amatrix_mlx_sparse_entry* entry = amatrix_mlx_sparse_registry_find(key);
  if (entry != NULL)
    amatrix_mlx_sparse_entry_free_data(entry);
}

/* Transpose and cast together, in short strips. Accessing an entire
 * column of a row-major array at once thrashes caches on wide matrices. */
static void copy_r_to_row_major_float(float* restrict out, const double* in, int nrow, int ncol) {
  for (size_t base = 0; base < nrow; base += 16) {
    size_t end = base + 16 < nrow ? base + 16 : nrow;
    for (size_t j = 0; j < ncol; ++j)
      for (size_t i = base; i < end; ++i)
        out[i * ncol + j] = (float)in[i + (size_t)nrow * j];
  }
}

/* Test the running R's encoding, including sign and quiet variants,
 * on the main thread. Workers can then pack ordinary missing values
 * without R calls. Other NaN payloads request a serial check. */
static uint64_t na_marker(void) {
  uint64_t bits;
  double na = NA_REAL;
  memcpy(&bits, &na, sizeof(bits));
  bits &= UINT64_C(0x7ff7ffffffffffff);
  return ISNA(-na) && ISNA(na + 0.0) && bits > UINT64_C(0x7ff0000000000000) ? bits : 0;
}

enum { MAP_EMPTY = 0, MAP_NA = 1, MAP_CHECK = 2 };
static int narrow_range(float *restrict dst, const double *restrict src, size_t count,
                        unsigned char *restrict mask, uint64_t marker) {
  if (!mask) {
    for (size_t i = 0; i < count; ++i) dst[i] = (float)src[i];
    return MAP_EMPTY;
  }
  int status = MAP_EMPTY;
  size_t i = 0;
#ifdef MLX_PARALLEL_COPY
  const uint32x4_t weights = {1, 2, 4, 8};
  const uint64x2_t keep = vdupq_n_u64(UINT64_C(0x7ff7ffffffffffff));
  const uint64x2_t limit = vdupq_n_u64(UINT64_C(0x7ff0000000000000));
  const uint64x2_t na = vdupq_n_u64(marker);
  for (; i + 32 <= count; i += 32) {
    uint32x4_t valid = vdupq_n_u32(UINT32_MAX);
    for (size_t k = i; k < i + 32; k += 4) {
      float32x4_t v = vcvt_high_f32_f64(vcvt_f32_f64(vld1q_f64(src + k)),
                                        vld1q_f64(src + k + 2));
      vst1q_f32(dst + k, v);
      valid = vandq_u32(valid, vceqq_f32(v, v));
    }
    if (vminvq_u32(valid)) {
      memset(mask + i / 8, 0, 4);
      continue;
    }
    uint64x2_t other = vdupq_n_u64(0);
    for (size_t k = i; k < i + 32; k += 8) {
      uint32x4_t missing[4];
      for (int j = 0; j < 4; ++j) {
        uint64x2_t x = vandq_u64(vreinterpretq_u64_f64(vld1q_f64(src + k + 2 * j)), keep);
        uint64x2_t eq = vceqq_u64(x, na);
        other = vorrq_u64(other, vbicq_u64(vcgtq_u64(x, limit), eq));
        missing[j] = vreinterpretq_u32_u64(eq);
      }
      uint32x4_t lo = vuzp1q_u32(missing[0], missing[1]);
      uint32x4_t hi = vuzp1q_u32(missing[2], missing[3]);
      unsigned byte = vaddvq_u32(vorrq_u32(vandq_u32(lo, weights),
                                           vandq_u32(hi, vshlq_n_u32(weights, 4))));
      if (byte) status |= MAP_NA;
      mask[k / 8] = (unsigned char)byte;
    }
    if (!marker || vmaxvq_u32(vreinterpretq_u32_u64(other))) status |= MAP_CHECK;
  }
#endif
  /* Scalar tail, or the whole range without NEON. Do not call R here. */
  for (; i < count; ++i) {
    dst[i] = (float)src[i];
    if (!(i % 8)) mask[i / 8] = 0;
    if (isnan(src[i])) {
      uint64_t bits;
      memcpy(&bits, src + i, sizeof(bits));
      bits &= UINT64_C(0x7ff7ffffffffffff);
      if (marker && bits == marker) {
        mask[i / 8] |= 1u << (i % 8);
        status |= MAP_NA;
      } else if (bits != UINT64_C(0x7ff0000000000000)) status |= MAP_CHECK;
    }
  }
  return status;
}

/* R distinguishes a signalling NA from the quiet NA returned by an
 * arithmetic operation when the other operand is NaN. A raw map means
 * all NA values are signalling. A pair adds a subset of quiet positions
 * (NULL for all quiet). Scalar operations can share the original bytes. */
static SEXP na_positions(SEXP map) {
  return TYPEOF(map) == VECSXP ? VECTOR_ELT(map, 0) : map;
}

static SEXP quiet_positions(SEXP map) {
  if (TYPEOF(map) != VECSXP) return R_NilValue;
  SEXP subset = VECTOR_ELT(map, 1);
  return subset == R_NilValue ? VECTOR_ELT(map, 0) : subset;
}

static SEXP quiet_map(SEXP positions, SEXP subset) {
  SEXP map = PROTECT(allocVector(VECSXP, 2));
  SET_VECTOR_ELT(map, 0, positions);
  SET_VECTOR_ELT(map, 1, subset);
  UNPROTECT(1);
  return map;
}

/* Only examine marked cells. The common finite upload never enters here. */
static SEXP uploaded_map(SEXP positions, const double *values) {
  R_xlen_t len = XLENGTH(positions);
  const unsigned char *mask = RAW(positions);
  SEXP subset = R_NilValue;
  for (R_xlen_t j = 0; j < len; ++j) {
    for (unsigned byte = mask[j]; byte; byte &= byte - 1) {
      unsigned bit = (unsigned)__builtin_ctz(byte);
      uint64_t word;
      memcpy(&word, values + 8 * j + bit, sizeof(word));
      if (word & UINT64_C(0x0008000000000000)) {
        if (subset == R_NilValue) {
          subset = PROTECT(allocVector(RAWSXP, len));
          memset(RAW(subset), 0, len);
        }
        RAW(subset)[j] |= 1u << bit;
      }
    }
  }
  if (subset == R_NilValue) return positions;
  SEXP map = quiet_map(positions, memcmp(mask, RAW(subset), len) ? subset : R_NilValue);
  UNPROTECT(1);
  return map;
}

/* The map is in host column-major order, even after a transpose.
 * Each worker restores only its own complete bytes. */
static void restore_range(double *restrict dst, const unsigned char *mask,
                          size_t n, double na) {
  if (!mask) return;
  for (size_t j = 0; j < (n + 7) / 8; ++j) {
    unsigned byte = mask[j];
    while (byte) {
      unsigned bit = (unsigned)__builtin_ctz(byte);
      if (8 * j + bit < n) dst[8 * j + bit] = na;
      byte &= byte - 1;
    }
  }
}

#ifdef MLX_PARALLEL_COPY
#define MLX_COPY_STRIPES 8
/* Resolve the MLX/R buffers on the main thread before dispatch. Workers
 * convert only their own contiguous stripe. dispatch_apply_f returns
 * after the last write, before either buffer changes ownership. */
struct copy_range {
  const void *from;
  void *to;
  size_t n, parts;
  unsigned char *bits;
  uint64_t marker;
  int status[MLX_COPY_STRIPES];
  double na;
};

/* Align worker boundaries to a vector block and a complete mask byte.
 * The final stripe also owns any incomplete byte. */
static size_t copy_boundary(const struct copy_range *range, size_t part) {
  return part == range->parts ? range->n : 32 * (part * (range->n / 32) / range->parts);
}

static void narrow_block(void *context, size_t part) {
  struct copy_range *range = context;
  const double *restrict src = range->from;
  float *restrict dst = range->to;
  size_t first = copy_boundary(range, part), end = copy_boundary(range, part + 1);
  range->status[part] = narrow_range(dst + first, src + first, end - first,
                                    range->bits ? range->bits + first / 8 : NULL,
                                    range->marker);
}

static void widen_block(void *context, size_t part) {
  const struct copy_range *range = context;
  const float *restrict src = range->from;
  double *restrict dst = range->to;
  size_t first = copy_boundary(range, part), end = copy_boundary(range, part + 1);
  for (size_t i = first; i < end; ++i) dst[i] = src[i];
  if (range->bits)
    restore_range(dst + first, range->bits + first / 8, end - first, range->na);
}

static size_t copy_parts(size_t n, bool widening) {
  /* Downloads write twice as many bytes and repay dispatch sooner.
   * Intermediate transfers plateau at six stripes on an M3 Max. */
  if (n < (widening ? 98304 : 262144) || getenv("_R_CHECK_LIMIT_CORES_")) return 1;
  if (n < 196608) return 4;
  return n < 1048576 ? 6 : MLX_COPY_STRIPES;
}
#endif

static bool narrow_values(float *restrict out, const double *restrict in, size_t count,
                          unsigned char *mask) {
  uint64_t marker = mask ? na_marker() : 0;
  int status;
#ifdef MLX_PARALLEL_COPY
  size_t parts = copy_parts(count, false);
  if (parts > 1) {
    struct copy_range range = {in, out, count, parts, mask, marker, {0}, 0};
    dispatch_apply_f(parts, DISPATCH_APPLY_AUTO, &range, narrow_block);
    status = range.status[0];
    for (size_t j = 1; j < parts; ++j) status |= range.status[j];
  } else
#endif
  {
    status = narrow_range(out, in, count, mask, marker);
  }
  if (status & MAP_CHECK) {
    status = MAP_EMPTY;
    memset(mask, 0, (count + 7) / 8);
    for (size_t i = 0; i < count; ++i) {
      if (isnan(in[i]) && ISNA(in[i])) {
        mask[i / 8] |= 1u << (i % 8);
        status = MAP_NA;
      }
    }
  }
  return status != MAP_EMPTY;
}

static void widen_values(double *restrict out, const float *restrict in,
                         size_t count, unsigned char *mask, double na) {
#ifdef MLX_PARALLEL_COPY
  size_t parts = copy_parts(count, true);
  if (parts > 1) {
    struct copy_range range = {in, out, count, parts, mask, 0, {0}, na};
    dispatch_apply_f(parts, DISPATCH_APPLY_AUTO, &range, widen_block);
    return;
  }
#endif
  for (size_t i = 0; i < count; ++i) out[i] = in[i];
  restore_range(out, mask, count, na);
}

static void copy_mlx_to_r(double* restrict out, const float* in,
                          int nrow, int ncol, size_t rs, size_t cs, SEXP map) {
  size_t n = (size_t)nrow * ncol;
  if (!n) return;
  SEXP bits = na_positions(map), quiet = quiet_positions(map);
  if (bits != R_NilValue && (TYPEOF(bits) != RAWSXP || (size_t)XLENGTH(bits) != (n + 7) / 8))
    error("invalid MLX missing-value map");
  if (quiet != R_NilValue && (TYPEOF(quiet) != RAWSXP || (size_t)XLENGTH(quiet) != (n + 7) / 8))
    error("invalid MLX quiet NA map");
  unsigned char *mask = bits == R_NilValue ? NULL : RAW(bits);
  double na = quiet != R_NilValue && quiet == bits ? NA_REAL + 0.0 : NA_REAL;
  if (rs == 1 && (cs == (size_t)nrow || ncol == 1)) {
    widen_values(out, in, n, mask, na);
  } else {
    for (size_t base = 0; base < ncol; base += 16) {
      size_t end = base + 16 < ncol ? base + 16 : ncol;
      for (size_t i = 0; i < nrow; ++i)
        for (size_t j = base; j < end; ++j)
          out[i + (size_t)nrow * j] = in[i * rs + j * cs];
    }
    restore_range(out, mask, n, na);
  }
  if (quiet != R_NilValue && quiet != bits) restore_range(out, RAW(quiet), n, NA_REAL + 0.0);
}

static void copy_r_to_row_major_double(double* out, const double* in, int nrow, int ncol) {
  for (int j = 0; j < ncol; ++j) {
    for (int i = 0; i < nrow; ++i) {
      out[i * ncol + j] = in[i + nrow * j];
    }
  }
}

static void copy_row_major_double_to_r(double* out, const double* in, int nrow, int ncol) {
  for (int j = 0; j < ncol; ++j) {
    for (int i = 0; i < nrow; ++i) {
      out[i + nrow * j] = in[i * ncol + j];
    }
  }
}

static inline void amatrix_axpy_row(double* out, const double* x, double alpha, int n) {
  int k = 0;
  for (; k + 3 < n; k += 4) {
    out[k]     += alpha * x[k];
    out[k + 1] += alpha * x[k + 1];
    out[k + 2] += alpha * x[k + 2];
    out[k + 3] += alpha * x[k + 3];
  }
  for (; k < n; ++k) {
    out[k] += alpha * x[k];
  }
}

#ifdef HAVE_MLXC
static int amatrix_mlx_sparse_upload_csr(amatrix_mlx_sparse_entry* entry) {
  int nrow = entry->nrow;
  int ncol = entry->ncol;
  int nnz = entry->nnz;
  int* row_counts = (int*) calloc((size_t)nrow, sizeof(int));
  int* row_ptr = (int*) malloc((size_t)(nrow + 1) * sizeof(int));
  int* next = (int*) malloc((size_t)nrow * sizeof(int));
  int* csr_col_idx = (int*) malloc((size_t)nnz * sizeof(int));
  int* coo_col_idx = (int*) malloc((size_t)nnz * sizeof(int));
  int* coo_row_idx = (int*) malloc((size_t)nnz * sizeof(int));
  float* csr_values = (float*) malloc((size_t)nnz * sizeof(float));
  float* coo_values = (float*) malloc((size_t)nnz * sizeof(float));

  if (!row_counts || !row_ptr || !next || !csr_col_idx || !coo_col_idx ||
      !coo_row_idx || !csr_values || !coo_values) {
    free(row_counts);
    free(row_ptr);
    free(next);
    free(csr_col_idx);
    free(coo_col_idx);
    free(coo_row_idx);
    free(csr_values);
    free(coo_values);
    return -1;
  }

  for (int sp = 0; sp < nnz; ++sp) {
    row_counts[entry->i[sp]]++;
  }

  row_ptr[0] = 0;
  for (int row = 0; row < nrow; ++row) {
    row_ptr[row + 1] = row_ptr[row] + row_counts[row];
  }
  memcpy(next, row_ptr, (size_t)nrow * sizeof(int));

  for (int col = 0; col < ncol; ++col) {
    for (int sp = entry->p[col]; sp < entry->p[col + 1]; ++sp) {
      int row = entry->i[sp];
      int dest = next[row]++;
      csr_col_idx[dest] = col;
      csr_values[dest] = (float) entry->values[sp];
      coo_col_idx[sp] = col;
      coo_row_idx[sp] = row;
      coo_values[sp] = (float) entry->values[sp];
    }
  }

  {
    int row_ptr_shape[1] = {nrow + 1};
    int idx_shape[1] = {nnz};
    int val_shape[1] = {nnz};
    int val_col_shape[2] = {nnz, 1};
    entry->csr_row_ptr = mlx_array_new_data(row_ptr, row_ptr_shape, 1, MLX_INT32);
    entry->csr_col_idx = mlx_array_new_data(csr_col_idx, idx_shape, 1, MLX_INT32);
    entry->csr_values = mlx_array_new_data(csr_values, val_shape, 1, MLX_FLOAT32);
    entry->coo_row_idx = mlx_array_new_data(coo_row_idx, idx_shape, 1, MLX_INT32);
    entry->coo_col_idx = mlx_array_new_data(coo_col_idx, idx_shape, 1, MLX_INT32);
    entry->coo_values_col = mlx_array_new_data(coo_values, val_col_shape, 2, MLX_FLOAT32);
  }

  if (entry->csr_row_ptr.ctx == NULL ||
      entry->csr_col_idx.ctx == NULL ||
      entry->csr_values.ctx == NULL ||
      entry->coo_row_idx.ctx == NULL ||
      entry->coo_col_idx.ctx == NULL ||
      entry->coo_values_col.ctx == NULL ||
      mlx_array_eval(entry->csr_row_ptr) != 0 ||
      mlx_array_eval(entry->csr_col_idx) != 0 ||
      mlx_array_eval(entry->csr_values) != 0 ||
      mlx_array_eval(entry->coo_row_idx) != 0 ||
      mlx_array_eval(entry->coo_col_idx) != 0 ||
      mlx_array_eval(entry->coo_values_col) != 0) {
    free(row_counts);
    free(row_ptr);
    free(next);
    free(csr_col_idx);
    free(coo_col_idx);
    free(coo_row_idx);
    free(csr_values);
    free(coo_values);
    return -1;
  }

  free(row_counts);
  free(row_ptr);
  free(next);
  free(csr_col_idx);
  free(coo_col_idx);
  free(coo_row_idx);
  free(csr_values);
  free(coo_values);

  return (entry->csr_row_ptr.ctx != NULL &&
          entry->csr_col_idx.ctx != NULL &&
          entry->csr_values.ctx != NULL) ? 0 : -1;
}

static int amatrix_mlx_spmm_scalar_kernel_init(void) {
  if (amatrix_mlx_spmm_csr_scalar_kernel.ctx != NULL) {
    return 0;
  }

  {
    const char* input_names_raw[] = {"row_ptr", "col_idx", "values", "B"};
    const char* output_names_raw[] = {"out"};
    const char* source =
      "uint elem = thread_position_in_grid.x;\n"
      "int rows = row_ptr_shape[0] - 1;\n"
      "int cols = B_shape[1];\n"
      "uint total = (uint)(rows * cols);\n"
      "if (elem >= total) return;\n"
      "int row = elem / cols;\n"
      "int col = elem - row * cols;\n"
      "int start = row_ptr[row];\n"
      "int end = row_ptr[row + 1];\n"
      "float acc = 0.0f;\n"
      "for (int idx = start; idx < end; ++idx) {\n"
      "  int k = col_idx[idx];\n"
      "  acc += values[idx] * B[k * cols + col];\n"
      "}\n"
      "out[elem] = acc;\n";
    mlx_vector_string input_names = mlx_vector_string_new_data(input_names_raw, 4);
    mlx_vector_string output_names = mlx_vector_string_new_data(output_names_raw, 1);
    amatrix_mlx_spmm_csr_scalar_kernel = mlx_fast_metal_kernel_new(
      "amatrix_spmm_csr_scalar",
      input_names,
      output_names,
      source,
      NULL,
      true,
      false
    );
    mlx_vector_string_free(input_names);
    mlx_vector_string_free(output_names);
  }

  return amatrix_mlx_spmm_csr_scalar_kernel.ctx != NULL ? 0 : -1;
}

static int amatrix_mlx_spmm_tiled_kernel_init(void) {
  if (amatrix_mlx_spmm_csr_tiled_kernel.ctx != NULL) {
    return 0;
  }

  {
    const char* input_names_raw[] = {"row_ptr", "col_idx", "values", "B"};
    const char* output_names_raw[] = {"out"};
    const char* source =
      "constant int TILE_COLS = 32;\n"
      "constant int CHUNK_NNZ = 32;\n"
      "uint elem = thread_position_in_grid.x;\n"
      "int rows = row_ptr_shape[0] - 1;\n"
      "int cols = B_shape[1];\n"
      "int num_col_tiles = (cols + TILE_COLS - 1) / TILE_COLS;\n"
      "uint total = (uint)(rows * num_col_tiles * TILE_COLS);\n"
      "if (elem >= total) return;\n"
      "int lane = (int)(elem % TILE_COLS);\n"
      "int tile = (int)(elem / TILE_COLS);\n"
      "int row = tile / num_col_tiles;\n"
      "int col_tile = tile - row * num_col_tiles;\n"
      "int col = col_tile * TILE_COLS + lane;\n"
      "bool active = (row < rows && col < cols);\n"
      "int start = row_ptr[row];\n"
      "int end = row_ptr[row + 1];\n"
      "float acc = 0.0f;\n"
      "threadgroup int cached_idx[CHUNK_NNZ];\n"
      "threadgroup float cached_val[CHUNK_NNZ];\n"
      "for (int base = start; base < end; base += CHUNK_NNZ) {\n"
      "  int chunk = end - base;\n"
      "  if (chunk > CHUNK_NNZ) chunk = CHUNK_NNZ;\n"
      "  if (lane < chunk) {\n"
      "    cached_idx[lane] = col_idx[base + lane];\n"
      "    cached_val[lane] = values[base + lane];\n"
      "  }\n"
      "  threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n"
      "  if (active) {\n"
      "    for (int j = 0; j < chunk; ++j) {\n"
      "      int k = cached_idx[j];\n"
      "      acc += cached_val[j] * B[k * cols + col];\n"
      "    }\n"
      "  }\n"
      "  threadgroup_barrier(metal::mem_flags::mem_threadgroup);\n"
      "}\n"
      "if (active) out[row * cols + col] = acc;\n";
    mlx_vector_string input_names = mlx_vector_string_new_data(input_names_raw, 4);
    mlx_vector_string output_names = mlx_vector_string_new_data(output_names_raw, 1);
    amatrix_mlx_spmm_csr_tiled_kernel = mlx_fast_metal_kernel_new(
      "amatrix_spmm_csr_tiled32",
      input_names,
      output_names,
      source,
      NULL,
      true,
      false
    );
    mlx_vector_string_free(input_names);
    mlx_vector_string_free(output_names);
  }

  return amatrix_mlx_spmm_csr_tiled_kernel.ctx != NULL ? 0 : -1;
}

static int amatrix_mlx_spmm_scatter_apply(mlx_array* out,
                                          const amatrix_mlx_sparse_entry* entry,
                                          const mlx_array B,
                                          bool trans,
                                          const mlx_stream stream) {
  mlx_array gather_src;
  mlx_array scatter_src;
  mlx_array current = mlx_array_new();
  mlx_array next = mlx_array_new();
  mlx_array gather_idx = mlx_array_new();
  mlx_array scatter_idx = mlx_array_new();
  mlx_array values_chunk = mlx_array_new();
  mlx_array gathered = mlx_array_new();
  mlx_array scaled = mlx_array_new();
  mlx_array updates = mlx_array_new();
  mlx_array zero_scalar = mlx_array_new_float32(0.0f);
  int out_shape[2];
  int err = 0;
  int rhs_cols;
  int nnz;
  int start = 0;

  if (entry->coo_row_idx.ctx == NULL ||
      entry->coo_col_idx.ctx == NULL ||
      entry->coo_values_col.ctx == NULL) {
    amatrix_mlx_free_array_if_needed(zero_scalar);
    return -1;
  }

  rhs_cols = mlx_array_dim(B, 1);
  nnz = entry->nnz;
  out_shape[0] = trans ? entry->ncol : entry->nrow;
  out_shape[1] = rhs_cols;
  gather_src = trans ? entry->coo_row_idx : entry->coo_col_idx;
  scatter_src = trans ? entry->coo_col_idx : entry->coo_row_idx;

  err = mlx_full(&current, out_shape, 2, zero_scalar, MLX_FLOAT32, stream);
  if (err != 0) {
    amatrix_mlx_free_array_if_needed(zero_scalar);
    amatrix_mlx_free_array_if_needed(current);
    return trans ? -21 : -11;
  }

  while (start < nnz && err == 0) {
    int end = start + AMATRIX_MLX_SPMM_GATHER_CHUNK_NNZ;
    int start1[1] = {start};
    int stop1[1];
    int stride1[1] = {1};
    int start2[2];
    int stop2[2];
    int stride2[2] = {1, 1};

    if (end > nnz) {
      end = nnz;
    }
    stop1[0] = end;
    start2[0] = start;
    start2[1] = 0;
    stop2[0] = end;
    stop2[1] = 1;

    err = mlx_slice(&gather_idx, gather_src, start1, 1, stop1, 1, stride1, 1, stream);
    if (err != 0) { err = trans ? -22 : -12; break; }
    err = mlx_slice(&scatter_idx, scatter_src, start1, 1, stop1, 1, stride1, 1, stream);
    if (err != 0) { err = trans ? -22 : -12; break; }
    err = mlx_slice(&values_chunk, entry->coo_values_col, start2, 2, stop2, 2, stride2, 2, stream);
    if (err != 0) { err = trans ? -22 : -12; break; }
    if (mlx_array_eval(gather_idx) != 0 ||
        mlx_array_eval(scatter_idx) != 0 ||
        mlx_array_eval(values_chunk) != 0) {
      err = trans ? -22 : -12;
      break;
    }
    err = mlx_take_axis(&gathered, B, gather_idx, 0, stream);
    if (err != 0) { err = trans ? -23 : -13; break; }
    err = mlx_multiply(&scaled, gathered, values_chunk, stream);
    if (err != 0) { err = trans ? -24 : -14; break; }
    err = mlx_add(&updates, scaled, zero_scalar, stream);
    if (err != 0) { err = trans ? -24 : -14; break; }
    err = mlx_scatter_add_axis(&next, current, scatter_idx, updates, 0, stream);
    if (err != 0) { err = trans ? -25 : -15; break; }

    amatrix_mlx_free_array_if_needed(current);
    current = next;
    next = mlx_array_new();

    amatrix_mlx_free_array_if_needed(gather_idx);
    amatrix_mlx_free_array_if_needed(scatter_idx);
    amatrix_mlx_free_array_if_needed(values_chunk);
    amatrix_mlx_free_array_if_needed(gathered);
    amatrix_mlx_free_array_if_needed(scaled);
    amatrix_mlx_free_array_if_needed(updates);
    gather_idx = mlx_array_new();
    scatter_idx = mlx_array_new();
    values_chunk = mlx_array_new();
    gathered = mlx_array_new();
    scaled = mlx_array_new();
    updates = mlx_array_new();
    start = end;
  }

  amatrix_mlx_free_array_if_needed(gather_idx);
  amatrix_mlx_free_array_if_needed(scatter_idx);
  amatrix_mlx_free_array_if_needed(values_chunk);
  amatrix_mlx_free_array_if_needed(gathered);
  amatrix_mlx_free_array_if_needed(scaled);
  amatrix_mlx_free_array_if_needed(updates);
  amatrix_mlx_free_array_if_needed(next);
  amatrix_mlx_free_array_if_needed(zero_scalar);

  if (err != 0) {
    amatrix_mlx_free_array_if_needed(current);
    return err;
  }

  *out = current;
  return 0;
}

static int amatrix_mlx_spmm_kernel_apply(mlx_array* out,
                                         const amatrix_mlx_sparse_entry* entry,
                                         const mlx_array B,
                                         const mlx_stream stream) {
  return amatrix_mlx_spmm_scatter_apply(out, entry, B, false, stream);
}

static int amatrix_mlx_spmm_transposed_apply(mlx_array* out,
                                             const amatrix_mlx_sparse_entry* entry,
                                             const mlx_array B,
                                             const mlx_stream stream) {
  return amatrix_mlx_spmm_scatter_apply(out, entry, B, true, stream);
}
#endif

static void amatrix_mlx_spmm_blocked(double* out_cm,
                                     const double* xdata,
                                     const int* xi,
                                     const int* xp,
                                     int X_nrow,
                                     int X_ncol,
                                     const double* b_cm,
                                     int B_nrow,
                                     int B_ncol,
                                     int trans) {
  int out_nrow = trans ? X_ncol : X_nrow;
  size_t b_size = (size_t)B_nrow * (size_t)B_ncol;
  size_t out_size = (size_t)out_nrow * (size_t)B_ncol;
  double* b_rm = (double*) malloc(b_size * sizeof(double));
  double* out_rm = (double*) calloc(out_size, sizeof(double));

  if (b_rm == NULL || out_rm == NULL) {
    free(b_rm);
    free(out_rm);
    error("spmm: blocked workspace allocation failed");
  }

  copy_r_to_row_major_double(b_rm, b_cm, B_nrow, B_ncol);

  if (!trans) {
    for (int j = 0; j < X_ncol; ++j) {
      const double* brow = b_rm + (size_t)j * (size_t)B_ncol;
      for (int sp = xp[j]; sp < xp[j + 1]; ++sp) {
        amatrix_axpy_row(out_rm + (size_t)xi[sp] * (size_t)B_ncol,
                         brow,
                         xdata[sp],
                         B_ncol);
      }
    }
  } else {
    for (int j = 0; j < X_ncol; ++j) {
      double* outrow = out_rm + (size_t)j * (size_t)B_ncol;
      for (int sp = xp[j]; sp < xp[j + 1]; ++sp) {
        amatrix_axpy_row(outrow,
                         b_rm + (size_t)xi[sp] * (size_t)B_ncol,
                         xdata[sp],
                         B_ncol);
      }
    }
  }

  copy_row_major_double_to_r(out_cm, out_rm, out_nrow, B_ncol);
  free(b_rm);
  free(out_rm);
}

static void amatrix_mlx_spmm_cpu_compute(double* res,
                                         const double* xdata,
                                         const int* xi,
                                         const int* xp,
                                         int X_nrow,
                                         int X_ncol,
                                         const double* bdata,
                                         int B_nrow,
                                         int B_ncol,
                                         int trans) {
  int out_nrow = trans ? X_ncol : X_nrow;

  if (B_ncol >= 8) {
    amatrix_mlx_spmm_blocked(res, xdata, xi, xp, X_nrow, X_ncol, bdata, B_nrow, B_ncol, trans);
    return;
  }

  if (!trans) {
    for (int cb = 0; cb < B_ncol; ++cb) {
      const double* bcol = bdata + (size_t)X_ncol * cb;
      double* outcol = res + (size_t)out_nrow * cb;
      for (int j = 0; j < X_ncol; ++j) {
        double bj = bcol[j];
        if (bj == 0.0) {
          continue;
        }
        for (int sp = xp[j]; sp < xp[j + 1]; ++sp) {
          outcol[xi[sp]] += xdata[sp] * bj;
        }
      }
    }
    return;
  }

  for (int cb = 0; cb < B_ncol; ++cb) {
    const double* bcol = bdata + (size_t)B_nrow * cb;
    double* outcol = res + (size_t)out_nrow * cb;
    for (int j = 0; j < X_ncol; ++j) {
      double acc = 0.0;
      for (int sp = xp[j]; sp < xp[j + 1]; ++sp) {
        acc += xdata[sp] * bcol[xi[sp]];
      }
      outcol[j] = acc;
    }
  }
}

static void copy_r_block_to_row_major_float(float* out, const double* in, int nrow, int ncol, int row_start, int block_nrow) {
  for (int j = 0; j < ncol; ++j) {
    for (int i = 0; i < block_nrow; ++i) {
      out[i * ncol + j] = (float)in[(row_start + i) + nrow * j];
    }
  }
}

static SEXP make_r_numeric_vector_from_float(const float* data, int n) {
  SEXP out = PROTECT(allocVector(REALSXP, n));
  for (int i = 0; i < n; ++i) {
    REAL(out)[i] = (double)data[i];
  }
  UNPROTECT(1);
  return out;
}

static SEXP amatrix_named_list2(const char* name1, SEXP value1, const char* name2, SEXP value2) {
  SEXP out = PROTECT(allocVector(VECSXP, 2));
  SEXP names = PROTECT(allocVector(STRSXP, 2));

  SET_VECTOR_ELT(out, 0, value1);
  SET_VECTOR_ELT(out, 1, value2);
  SET_STRING_ELT(names, 0, mkChar(name1));
  SET_STRING_ELT(names, 1, mkChar(name2));
  setAttrib(out, R_NamesSymbol, names);

  UNPROTECT(2);
  return out;
}

static SEXP amatrix_named_list3(
    const char* name1,
    SEXP value1,
    const char* name2,
    SEXP value2,
    const char* name3,
    SEXP value3) {
  SEXP out = PROTECT(allocVector(VECSXP, 3));
  SEXP names = PROTECT(allocVector(STRSXP, 3));

  SET_VECTOR_ELT(out, 0, value1);
  SET_VECTOR_ELT(out, 1, value2);
  SET_VECTOR_ELT(out, 2, value3);
  SET_STRING_ELT(names, 0, mkChar(name1));
  SET_STRING_ELT(names, 1, mkChar(name2));
  SET_STRING_ELT(names, 2, mkChar(name3));
  setAttrib(out, R_NamesSymbol, names);

  UNPROTECT(2);
  return out;
}

static SEXP amatrix_named_list5(
    const char* name1,
    SEXP value1,
    const char* name2,
    SEXP value2,
    const char* name3,
    SEXP value3,
    const char* name4,
    SEXP value4,
    const char* name5,
    SEXP value5) {
  SEXP out = PROTECT(allocVector(VECSXP, 5));
  SEXP names = PROTECT(allocVector(STRSXP, 5));

  SET_VECTOR_ELT(out, 0, value1);
  SET_VECTOR_ELT(out, 1, value2);
  SET_VECTOR_ELT(out, 2, value3);
  SET_VECTOR_ELT(out, 3, value4);
  SET_VECTOR_ELT(out, 4, value5);
  SET_STRING_ELT(names, 0, mkChar(name1));
  SET_STRING_ELT(names, 1, mkChar(name2));
  SET_STRING_ELT(names, 2, mkChar(name3));
  SET_STRING_ELT(names, 3, mkChar(name4));
  SET_STRING_ELT(names, 4, mkChar(name5));
  setAttrib(out, R_NamesSymbol, names);

  UNPROTECT(2);
  return out;
}

static SEXP amatrix_named_list6(
    const char* name1,
    SEXP value1,
    const char* name2,
    SEXP value2,
    const char* name3,
    SEXP value3,
    const char* name4,
    SEXP value4,
    const char* name5,
    SEXP value5,
    const char* name6,
    SEXP value6) {
  SEXP out = PROTECT(allocVector(VECSXP, 6));
  SEXP names = PROTECT(allocVector(STRSXP, 6));

  SET_VECTOR_ELT(out, 0, value1);
  SET_VECTOR_ELT(out, 1, value2);
  SET_VECTOR_ELT(out, 2, value3);
  SET_VECTOR_ELT(out, 3, value4);
  SET_VECTOR_ELT(out, 4, value5);
  SET_VECTOR_ELT(out, 5, value6);
  SET_STRING_ELT(names, 0, mkChar(name1));
  SET_STRING_ELT(names, 1, mkChar(name2));
  SET_STRING_ELT(names, 2, mkChar(name3));
  SET_STRING_ELT(names, 3, mkChar(name4));
  SET_STRING_ELT(names, 4, mkChar(name5));
  SET_STRING_ELT(names, 5, mkChar(name6));
  setAttrib(out, R_NamesSymbol, names);

  UNPROTECT(2);
  return out;
}

#ifdef HAVE_MLXC

static void amatrix_mlx_noop_error_handler(const char* msg, void* data) {
  (void)msg;
  (void)data;
}

static void amatrix_mlx_install_error_handler(void) {
  mlx_set_error_handler(amatrix_mlx_noop_error_handler, NULL, NULL);
}

static bool amatrix_mlx_visible(void) {
  /* Avoid a device enumeration on every operation once MLX is running. */
  static bool visible = false;
  if (!visible) {
    if (!amatrix_mlx_has_device()) return false;
    visible = true;
  }
  return true;
}

/* MLX initializes Metal on the first array allocation too. A direct
 * resident upload may never have gone through the availability probe. */
static void amatrix_mlx_require_device(void) {
  if (!amatrix_mlx_visible()) error("mlx Metal device is unavailable");
}

static mlx_stream amatrix_mlx_cpu_stream(void) {
  amatrix_mlx_require_device();
  return mlx_default_cpu_stream_new();
}

static bool amatrix_mlx_gpu_stream_ok(mlx_stream* stream) {
  if (!amatrix_mlx_visible()) return false;
  *stream = mlx_default_gpu_stream_new();
  return stream->ctx != NULL;
}

static void amatrix_mlx_free_array_if_needed(mlx_array arr) {
  if (arr.ctx != NULL) {
    mlx_array_free(arr);
  }
}

static SEXP result_to_matrix(const mlx_array arr, SEXP bits) {
  if (mlx_array_dtype(arr) != MLX_FLOAT32) {
    error("mlx result must be float32");
  }

  if (mlx_array_eval(arr) != 0) {
    error("mlx_array_eval failed");
  }

  /* A transpose is a view, and axis sums have rank one. */
  size_t ndim = mlx_array_ndim(arr);
  if (ndim > 2) error("mlx result has more than two dimensions");
  const int* shape = mlx_array_shape(arr);
  const size_t* strides = mlx_array_strides(arr);
  int nrow = ndim ? shape[0] : 1;
  int ncol = ndim > 1 ? shape[1] : 1;
  const float* data = mlx_array_data_float32(arr);

  if (data == NULL && nrow && ncol) {
    error("mlx result data is unavailable");
  }

  SEXP out = PROTECT(allocMatrix(REALSXP, nrow, ncol));
  copy_mlx_to_r(REAL(out), data, nrow, ncol,
                ndim ? strides[0] : 1, ndim > 1 ? strides[1] : 0, bits);
  UNPROTECT(1);
  return out;
}

static SEXP amatrix_mlx_result_to_r_matrix(const mlx_array arr) {
  return result_to_matrix(arr, R_NilValue);
}

/* Metal can map a whole number of pages. For a partial final page keep the
 * padding outside the logical array, using a contiguous slice and reshape.
 * The caller has transferred ownership of the allocation to this function. */
static mlx_array amatrix_mlx_upload(float *values, const int shape[2],
                                    size_t size, size_t capacity) {
  if (capacity == size)
    return mlx_array_new_data_managed(values, shape, 2, MLX_FLOAT32, free);

  memset(values + size, 0, (capacity - size) * sizeof(float));
  mlx_stream stream;
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    free(values);
    error("mlx GPU stream is unavailable");
  }
  int len = (int) capacity, start = 0, stop = (int) size, stride = 1;
  mlx_array raw = mlx_array_new_data_managed(values, &len, 1, MLX_FLOAT32, free);
  mlx_array slice = mlx_array_new(), result = mlx_array_new();
  int failed = !raw.ctx ||
    mlx_slice(&slice, raw, &start, 1, &stop, 1, &stride, 1, stream) != 0 ||
    mlx_reshape(&result, slice, shape, 2, stream) != 0;
  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(raw);
  amatrix_mlx_free_array_if_needed(slice);
  if (failed) {
    amatrix_mlx_free_array_if_needed(result);
    error("mlx failed to create a view of the uploaded matrix");
  }
  return result;
}

static mlx_array amatrix_mlx_matrix_from_r_layout(SEXP x, bool column_major, SEXP *na_bits) {
  amatrix_mlx_require_device();
  /* Plain dgeMatrix input is already column-major. Its @x slot can be
   * read directly, without an intermediate as.matrix() allocation. */
  bool dense = Rf_isS4(x) && inherits(x, "dgeMatrix");
  SEXP dim = getAttrib(x, dense ? install("Dim") : R_DimSymbol);
  if (dense) x = getAttrib(x, install("x"));
  if (TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2 || TYPEOF(x) != REALSXP ||
      INTEGER(dim)[0] < 0 || INTEGER(dim)[1] < 0 ||
      (double)INTEGER(dim)[0] * INTEGER(dim)[1] != XLENGTH(x))
    error("mlx requires a double matrix with valid dimensions");
  int nrow = INTEGER(dim)[0];
  int ncol = INTEGER(dim)[1];
  int shape[2] = {column_major ? ncol : nrow, column_major ? nrow : ncol};
  size_t size = (size_t)nrow * (size_t)ncol;
  const double *data = (const double *)DATAPTR_RO(x);

  SEXP bits = PROTECT(na_bits ? allocVector(RAWSXP, (size + 7) / 8) : R_NilValue);
  unsigned char *mask = na_bits ? RAW(bits) : NULL;
  /* Resolve the R pointer before allocating native memory. MLX owns the
   * cast buffer and can call free on any thread. Never lend it R storage. */
  if (column_major && size >= 65536) {
    long page = sysconf(_SC_PAGESIZE);
    if (page > 0) {
      size_t block = (size_t) page / sizeof(float);
      size_t capacity = ((size + block - 1) / block) * block;
      void *aligned = NULL;
      /* A padded slice must fit in a single MLX dimension. */
      if ((capacity == size || capacity <= INT_MAX) &&
          posix_memalign(&aligned, (size_t) page, capacity * sizeof(float)) == 0) {
        float *values = aligned;
        bool missing = narrow_values(values, data, size, mask);
        mlx_array result = amatrix_mlx_upload(values, shape, size, capacity);
        if (missing) *na_bits = uploaded_map(bits, data);
        UNPROTECT(1);
        return result;
      }
    }
  }
  float* buffer = (float*) R_alloc(size, sizeof(float));
  if (column_major) {
    if (narrow_values(buffer, data, size, mask)) *na_bits = uploaded_map(bits, data);
  } else {
    copy_r_to_row_major_float(buffer, data, nrow, ncol);
  }
  UNPROTECT(1);
  return mlx_array_new_data(buffer, shape, 2, MLX_FLOAT32);
}

static mlx_array amatrix_mlx_matrix_from_r(SEXP x) {
  return amatrix_mlx_matrix_from_r_layout(x, false, NULL);
}

static mlx_array amatrix_mlx_array_from_r_value(SEXP x) {
  amatrix_mlx_require_device();
  if (isMatrix(x)) {
    return amatrix_mlx_matrix_from_r(x);
  }

  if (isReal(x) && XLENGTH(x) == 1) {
    return mlx_array_new_float32((float)REAL(x)[0]);
  }

  if (isInteger(x) && XLENGTH(x) == 1) {
    return mlx_array_new_float32((float)INTEGER(x)[0]);
  }

  error("unsupported ewise operand");
}

static amatrix_mlx_resident_entry *resident_entry(SEXP key) {
  const char* key_str = CHAR(asChar(key));
  amatrix_mlx_resident_entry* entry = amatrix_mlx_registry_find(key_str);
  if (entry == NULL || !entry->in_use || entry->array.ctx == NULL) {
    error("unknown resident mlx key");
  }
  return entry;
}

static mlx_array amatrix_mlx_array_from_resident_key(SEXP key) {
  return resident_entry(key)->array;
}

static SEXP amatrix_mlx_matmul_real(SEXP x, SEXP y) {
  mlx_stream stream;
  mlx_array ax = mlx_array_new();
  mlx_array ay = mlx_array_new();
  mlx_array out = mlx_array_new();
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();

  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  ax = amatrix_mlx_matrix_from_r(x);
  ay = amatrix_mlx_matrix_from_r(y);

  if (mlx_matmul(&out, ax, ay, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_matmul failed");
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_synchronize failed");
  }

  result = amatrix_mlx_result_to_r_matrix(out);

  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(ax);
  amatrix_mlx_free_array_if_needed(ay);
  amatrix_mlx_free_array_if_needed(out);
  return result;
}

static SEXP amatrix_mlx_crossprod_real(SEXP x, SEXP y) {
  mlx_stream stream;
  mlx_array ax = mlx_array_new();
  mlx_array ay = mlx_array_new();
  mlx_array at = mlx_array_new();
  mlx_array out = mlx_array_new();
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();

  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  ax = amatrix_mlx_matrix_from_r(x);
  ay = isNull(y) ? ax : amatrix_mlx_matrix_from_r(y);

  if (mlx_transpose(&at, ax, stream) != 0) {
    if (!isNull(y)) {
      amatrix_mlx_free_array_if_needed(ay);
    }
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(at);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_transpose failed");
  }

  if (mlx_matmul(&out, at, ay, stream) != 0) {
    if (!isNull(y)) {
      amatrix_mlx_free_array_if_needed(ay);
    }
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(at);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_matmul failed");
  }

  if (mlx_synchronize(stream) != 0) {
    if (!isNull(y)) {
      amatrix_mlx_free_array_if_needed(ay);
    }
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(at);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_synchronize failed");
  }

  result = amatrix_mlx_result_to_r_matrix(out);

  if (!isNull(y)) {
    amatrix_mlx_free_array_if_needed(ay);
  }
  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(ax);
  amatrix_mlx_free_array_if_needed(at);
  amatrix_mlx_free_array_if_needed(out);
  return result;
}

static SEXP amatrix_mlx_tcrossprod_real(SEXP x, SEXP y) {
  mlx_stream stream;
  mlx_array ax = mlx_array_new();
  mlx_array ay = mlx_array_new();
  mlx_array bt = mlx_array_new();
  mlx_array out = mlx_array_new();
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();

  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  ax = amatrix_mlx_matrix_from_r(x);
  ay = isNull(y) ? ax : amatrix_mlx_matrix_from_r(y);

  if (mlx_transpose(&bt, ay, stream) != 0) {
    if (!isNull(y)) {
      amatrix_mlx_free_array_if_needed(ay);
    }
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(bt);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_transpose failed");
  }

  if (mlx_matmul(&out, ax, bt, stream) != 0) {
    if (!isNull(y)) {
      amatrix_mlx_free_array_if_needed(ay);
    }
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(bt);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_matmul failed");
  }

  if (mlx_synchronize(stream) != 0) {
    if (!isNull(y)) {
      amatrix_mlx_free_array_if_needed(ay);
    }
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(bt);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_synchronize failed");
  }

  result = amatrix_mlx_result_to_r_matrix(out);

  if (!isNull(y)) {
    amatrix_mlx_free_array_if_needed(ay);
  }
  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(ax);
  amatrix_mlx_free_array_if_needed(bt);
  amatrix_mlx_free_array_if_needed(out);
  return result;
}

static SEXP amatrix_mlx_solve_triangular_real(SEXP a, SEXP b, SEXP upper) {
  mlx_stream stream = {0};
  mlx_stream cpu_stream = {0};
  mlx_array aa = mlx_array_new();
  mlx_array bb = mlx_array_new();
  mlx_array out = mlx_array_new();
  SEXP result = R_NilValue;
  bool use_upper = asLogical(upper) == TRUE;
  bool used_gpu = false;

  amatrix_mlx_install_error_handler();

  cpu_stream = amatrix_mlx_cpu_stream();
  if (amatrix_mlx_gpu_stream_ok(&stream)) {
    used_gpu = true;
  } else {
    stream = cpu_stream;
  }

  aa = amatrix_mlx_matrix_from_r(a);
  bb = amatrix_mlx_matrix_from_r(b);

  if (mlx_linalg_solve_triangular(&out, aa, bb, use_upper, stream) != 0) {
    if (used_gpu) {
      mlx_stream_free(stream);
      stream = cpu_stream;
      out = mlx_array_new();
      if (mlx_linalg_solve_triangular(&out, aa, bb, use_upper, stream) != 0) {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(aa);
        amatrix_mlx_free_array_if_needed(bb);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx_linalg_solve_triangular failed");
      }
      used_gpu = false;
    } else {
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(aa);
      amatrix_mlx_free_array_if_needed(bb);
      amatrix_mlx_free_array_if_needed(out);
      error("mlx_linalg_solve_triangular failed");
    }
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(aa);
    amatrix_mlx_free_array_if_needed(bb);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_synchronize failed");
  }

  result = amatrix_mlx_result_to_r_matrix(out);

  mlx_stream_free(stream);
  if (used_gpu && cpu_stream.ctx != NULL) {
    mlx_stream_free(cpu_stream);
  }
  amatrix_mlx_free_array_if_needed(aa);
  amatrix_mlx_free_array_if_needed(bb);
  amatrix_mlx_free_array_if_needed(out);
  return result;
}

static SEXP amatrix_mlx_qr_real(SEXP x, SEXP q_key) {
  /* CPU stream is intentional: mlx_linalg_qr is not yet GPU-accelerated in
   * MLX (as of 0.31.1 — raises "This op is not yet supported on the GPU").
   * Switch to mlx_default_gpu_stream_new() once MLX adds GPU QR support. */
  mlx_stream stream = amatrix_mlx_cpu_stream();
  mlx_array ax = mlx_array_new();
  mlx_array q = mlx_array_new();
  mlx_array r = mlx_array_new();
  SEXP r_r = R_NilValue;
  SEXP q_key_r = R_NilValue;
  SEXP result = R_NilValue;
  amatrix_mlx_resident_entry* entry = NULL;

  amatrix_mlx_install_error_handler();

  if (stream.ctx == NULL) {
    error("mlx CPU stream is unavailable");
  }

  ax = amatrix_mlx_matrix_from_r(x);

  if (mlx_linalg_qr(&q, &r, ax, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(q);
    amatrix_mlx_free_array_if_needed(r);
    error("mlx_linalg_qr failed");
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(q);
    amatrix_mlx_free_array_if_needed(r);
    error("mlx_synchronize failed");
  }

  entry = amatrix_mlx_registry_reserve(CHAR(asChar(q_key)));
  entry->array = q;

  PROTECT(q_key_r = ScalarString(asChar(q_key)));
  PROTECT(r_r = amatrix_mlx_result_to_r_matrix(r));
  result = amatrix_named_list3("q", R_NilValue, "q_key", q_key_r, "r", r_r);
  UNPROTECT(2);

  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(ax);
  amatrix_mlx_free_array_if_needed(r);
  return result;
}

/* ── qr_Q_resident: input key → thin Q stored as new resident key ───────── */
static SEXP amatrix_mlx_qr_Q_resident_real(SEXP x_key, SEXP q_out_key) {
  /* CPU stream is intentional: mlx_linalg_qr is not GPU-accelerated yet.    */
  mlx_stream stream = amatrix_mlx_cpu_stream();
  mlx_array ax = mlx_array_new();
  mlx_array q  = mlx_array_new();
  mlx_array r  = mlx_array_new();
  amatrix_mlx_resident_entry* entry = NULL;

  amatrix_mlx_install_error_handler();

  if (stream.ctx == NULL) {
    error("mlx CPU stream is unavailable");
  }

  ax = amatrix_mlx_array_from_resident_key(x_key);

  if (mlx_linalg_qr(&q, &r, ax, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(q);
    amatrix_mlx_free_array_if_needed(r);
    error("mlx_linalg_qr failed in qr_Q_resident");
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(q);
    amatrix_mlx_free_array_if_needed(r);
    error("mlx_synchronize failed in qr_Q_resident");
  }

  entry = amatrix_mlx_registry_reserve(CHAR(asChar(q_out_key)));
  entry->array = q;          /* Q stays resident; ownership transferred       */

  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(r);  /* R not needed                       */
  return ScalarLogical(1);
}

/* amatrix_mlx_qr_Q_resident_bridge lives OUTSIDE this HAVE_MLXC region (with
 * the other qr bridges) so the mock build defines every registered symbol. */

static SEXP amatrix_mlx_qr_qty_key_real(SEXP q_key, SEXP y) {
  mlx_stream stream;
  mlx_array q = amatrix_mlx_array_from_resident_key(q_key);
  mlx_array qt = mlx_array_new();
  mlx_array ay = mlx_array_new();
  mlx_array out = mlx_array_new();
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  ay = amatrix_mlx_matrix_from_r(y);

  if (mlx_transpose(&qt, q, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(qt);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident qr transpose failed");
  }

  if (mlx_matmul(&out, qt, ay, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(qt);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident qr qty failed");
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(qt);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident qr qty synchronize failed");
  }

  result = amatrix_mlx_result_to_r_matrix(out);

  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(qt);
  amatrix_mlx_free_array_if_needed(ay);
  amatrix_mlx_free_array_if_needed(out);
  return result;
}

static SEXP amatrix_mlx_qr_qy_key_real(SEXP q_key, SEXP y) {
  mlx_stream stream;
  mlx_array q = amatrix_mlx_array_from_resident_key(q_key);
  mlx_array ay = mlx_array_new();
  mlx_array out = mlx_array_new();
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  ay = amatrix_mlx_matrix_from_r(y);

  if (mlx_matmul(&out, q, ay, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident qr qy failed");
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident qr qy synchronize failed");
  }

  result = amatrix_mlx_result_to_r_matrix(out);

  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(ay);
  amatrix_mlx_free_array_if_needed(out);
  return result;
}

static SEXP amatrix_mlx_qr_coef_key_real(SEXP q_key, SEXP r, SEXP y) {
  mlx_stream stream = {0};
  mlx_stream cpu_stream = {0};
  mlx_array q = amatrix_mlx_array_from_resident_key(q_key);
  mlx_array qt = mlx_array_new();
  mlx_array ay = mlx_array_new();
  mlx_array rr = mlx_array_new();
  mlx_array qty = mlx_array_new();
  mlx_array coef = mlx_array_new();
  SEXP result = R_NilValue;
  bool used_gpu = false;

  amatrix_mlx_install_error_handler();
  cpu_stream = amatrix_mlx_cpu_stream();
  if (amatrix_mlx_gpu_stream_ok(&stream)) {
    used_gpu = true;
  } else {
    stream = cpu_stream;
  }

  ay = amatrix_mlx_matrix_from_r(y);
  rr = amatrix_mlx_matrix_from_r(r);

  if (mlx_transpose(&qt, q, stream) != 0) {
    mlx_stream_free(stream);
    if (used_gpu && cpu_stream.ctx != NULL) {
      mlx_stream_free(cpu_stream);
    }
    amatrix_mlx_free_array_if_needed(qt);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(rr);
    amatrix_mlx_free_array_if_needed(qty);
    amatrix_mlx_free_array_if_needed(coef);
    error("mlx resident qr coef transpose failed");
  }

  if (mlx_matmul(&qty, qt, ay, stream) != 0) {
    mlx_stream_free(stream);
    if (used_gpu && cpu_stream.ctx != NULL) {
      mlx_stream_free(cpu_stream);
    }
    amatrix_mlx_free_array_if_needed(qt);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(rr);
    amatrix_mlx_free_array_if_needed(qty);
    amatrix_mlx_free_array_if_needed(coef);
    error("mlx resident qr coef qty failed");
  }

  if (mlx_linalg_solve_triangular(&coef, rr, qty, true, stream) != 0) {
    if (used_gpu) {
      mlx_stream_free(stream);
      stream = cpu_stream;
      coef = mlx_array_new();
      if (mlx_linalg_solve_triangular(&coef, rr, qty, true, stream) != 0) {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(qt);
        amatrix_mlx_free_array_if_needed(ay);
        amatrix_mlx_free_array_if_needed(rr);
        amatrix_mlx_free_array_if_needed(qty);
        amatrix_mlx_free_array_if_needed(coef);
        error("mlx resident qr coef solve failed");
      }
      used_gpu = false;
    } else {
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(qt);
      amatrix_mlx_free_array_if_needed(ay);
      amatrix_mlx_free_array_if_needed(rr);
      amatrix_mlx_free_array_if_needed(qty);
      amatrix_mlx_free_array_if_needed(coef);
      error("mlx resident qr coef solve failed");
    }
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(qt);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(rr);
    amatrix_mlx_free_array_if_needed(qty);
    amatrix_mlx_free_array_if_needed(coef);
    error("mlx resident qr coef synchronize failed");
  }

  result = amatrix_mlx_result_to_r_matrix(coef);

  mlx_stream_free(stream);
  if (used_gpu && cpu_stream.ctx != NULL) {
    mlx_stream_free(cpu_stream);
  }
  amatrix_mlx_free_array_if_needed(qt);
  amatrix_mlx_free_array_if_needed(ay);
  amatrix_mlx_free_array_if_needed(rr);
  amatrix_mlx_free_array_if_needed(qty);
  amatrix_mlx_free_array_if_needed(coef);
  return result;
}

static SEXP amatrix_mlx_tsqr_coef_key_real(SEXP q_keys, SEXP block_rows, SEXP top_q_key, SEXP r, SEXP y) {
  const int nblocks = (int) XLENGTH(q_keys);
  SEXP y_dim = getAttrib(y, R_DimSymbol);
  const double* y_data = REAL(y);
  const int nrow = INTEGER(y_dim)[0];
  const int nrhs = INTEGER(y_dim)[1];
  SEXP r_dim = getAttrib(r, R_DimSymbol);
  const int p = INTEGER(r_dim)[1];
  const int head_nrow = nblocks * p;
  mlx_stream stream = {0};
  mlx_stream cpu_stream = {0};
  bool used_gpu = false;
  float* block_buf = NULL;
  float* head_buf = NULL;
  mlx_array q_top = mlx_array_new();
  mlx_array qt = mlx_array_new();
  mlx_array ay = mlx_array_new();
  mlx_array rr = mlx_array_new();
  mlx_array qty = mlx_array_new();
  mlx_array coef = mlx_array_new();
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();
  cpu_stream = amatrix_mlx_cpu_stream();
  if (amatrix_mlx_gpu_stream_ok(&stream)) {
    used_gpu = true;
  } else {
    stream = cpu_stream;
  }

  block_buf = (float*) R_alloc((size_t)nrow * (size_t)nrhs, sizeof(float));
  head_buf = (float*) R_alloc((size_t)head_nrow * (size_t)nrhs, sizeof(float));

  for (int block_idx = 0, row_start = 0; block_idx < nblocks; ++block_idx) {
    const int block_nrow = INTEGER(block_rows)[block_idx];
    const int block_shape[2] = {block_nrow, nrhs};
    mlx_array q_block = mlx_array_new();
    mlx_array q_block_t = mlx_array_new();
    mlx_array y_block = mlx_array_new();
    mlx_array qty_block = mlx_array_new();
    const float* qty_data = NULL;

    q_block = amatrix_mlx_array_from_resident_key(STRING_ELT(q_keys, block_idx));
    copy_r_block_to_row_major_float(block_buf, y_data, nrow, nrhs, row_start, block_nrow);
    y_block = mlx_array_new_data(block_buf, block_shape, 2, MLX_FLOAT32);

    if (mlx_transpose(&q_block_t, q_block, stream) != 0) {
      mlx_stream_free(stream);
      if (used_gpu && cpu_stream.ctx != NULL) {
        mlx_stream_free(cpu_stream);
      }
      amatrix_mlx_free_array_if_needed(q_block_t);
      amatrix_mlx_free_array_if_needed(y_block);
      amatrix_mlx_free_array_if_needed(qty_block);
      amatrix_mlx_free_array_if_needed(qt);
      amatrix_mlx_free_array_if_needed(ay);
      amatrix_mlx_free_array_if_needed(rr);
      amatrix_mlx_free_array_if_needed(qty);
      amatrix_mlx_free_array_if_needed(coef);
      error("mlx tsqr coef local transpose failed");
    }

    if (mlx_matmul(&qty_block, q_block_t, y_block, stream) != 0) {
      mlx_stream_free(stream);
      if (used_gpu && cpu_stream.ctx != NULL) {
        mlx_stream_free(cpu_stream);
      }
      amatrix_mlx_free_array_if_needed(q_block_t);
      amatrix_mlx_free_array_if_needed(y_block);
      amatrix_mlx_free_array_if_needed(qty_block);
      amatrix_mlx_free_array_if_needed(qt);
      amatrix_mlx_free_array_if_needed(ay);
      amatrix_mlx_free_array_if_needed(rr);
      amatrix_mlx_free_array_if_needed(qty);
      amatrix_mlx_free_array_if_needed(coef);
      error("mlx tsqr coef local qty failed");
    }

    if (mlx_array_eval(qty_block) != 0) {
      mlx_stream_free(stream);
      if (used_gpu && cpu_stream.ctx != NULL) {
        mlx_stream_free(cpu_stream);
      }
      amatrix_mlx_free_array_if_needed(q_block_t);
      amatrix_mlx_free_array_if_needed(y_block);
      amatrix_mlx_free_array_if_needed(qty_block);
      amatrix_mlx_free_array_if_needed(qt);
      amatrix_mlx_free_array_if_needed(ay);
      amatrix_mlx_free_array_if_needed(rr);
      amatrix_mlx_free_array_if_needed(qty);
      amatrix_mlx_free_array_if_needed(coef);
      error("mlx tsqr coef local eval failed");
    }

    qty_data = mlx_array_data_float32(qty_block);
    if (qty_data == NULL) {
      mlx_stream_free(stream);
      if (used_gpu && cpu_stream.ctx != NULL) {
        mlx_stream_free(cpu_stream);
      }
      amatrix_mlx_free_array_if_needed(q_block_t);
      amatrix_mlx_free_array_if_needed(y_block);
      amatrix_mlx_free_array_if_needed(qty_block);
      amatrix_mlx_free_array_if_needed(qt);
      amatrix_mlx_free_array_if_needed(ay);
      amatrix_mlx_free_array_if_needed(rr);
      amatrix_mlx_free_array_if_needed(qty);
      amatrix_mlx_free_array_if_needed(coef);
      error("mlx tsqr coef local data is unavailable");
    }

    memcpy(
      head_buf + ((size_t)block_idx * (size_t)p * (size_t)nrhs),
      qty_data,
      (size_t)p * (size_t)nrhs * sizeof(float)
    );

    amatrix_mlx_free_array_if_needed(q_block_t);
    amatrix_mlx_free_array_if_needed(y_block);
    amatrix_mlx_free_array_if_needed(qty_block);
    row_start += block_nrow;
  }

  q_top = amatrix_mlx_array_from_resident_key(top_q_key);
  {
    const int head_shape[2] = {head_nrow, nrhs};
    ay = mlx_array_new_data(head_buf, head_shape, 2, MLX_FLOAT32);
  }
  rr = amatrix_mlx_matrix_from_r(r);

  if (mlx_transpose(&qt, q_top, stream) != 0) {
    mlx_stream_free(stream);
    if (used_gpu && cpu_stream.ctx != NULL) {
      mlx_stream_free(cpu_stream);
    }
    amatrix_mlx_free_array_if_needed(qt);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(rr);
    amatrix_mlx_free_array_if_needed(qty);
    amatrix_mlx_free_array_if_needed(coef);
    error("mlx tsqr coef top transpose failed");
  }

  if (mlx_matmul(&qty, qt, ay, stream) != 0) {
    mlx_stream_free(stream);
    if (used_gpu && cpu_stream.ctx != NULL) {
      mlx_stream_free(cpu_stream);
    }
    amatrix_mlx_free_array_if_needed(qt);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(rr);
    amatrix_mlx_free_array_if_needed(qty);
    amatrix_mlx_free_array_if_needed(coef);
    error("mlx tsqr coef top qty failed");
  }

  if (mlx_linalg_solve_triangular(&coef, rr, qty, true, stream) != 0) {
    if (used_gpu) {
      mlx_stream_free(stream);
      stream = cpu_stream;
      coef = mlx_array_new();
      if (mlx_linalg_solve_triangular(&coef, rr, qty, true, stream) != 0) {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(qt);
        amatrix_mlx_free_array_if_needed(ay);
        amatrix_mlx_free_array_if_needed(rr);
        amatrix_mlx_free_array_if_needed(qty);
        amatrix_mlx_free_array_if_needed(coef);
        error("mlx tsqr coef solve failed");
      }
      used_gpu = false;
    } else {
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(qt);
      amatrix_mlx_free_array_if_needed(ay);
      amatrix_mlx_free_array_if_needed(rr);
      amatrix_mlx_free_array_if_needed(qty);
      amatrix_mlx_free_array_if_needed(coef);
      error("mlx tsqr coef solve failed");
    }
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(qt);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(rr);
    amatrix_mlx_free_array_if_needed(qty);
    amatrix_mlx_free_array_if_needed(coef);
    error("mlx tsqr coef synchronize failed");
  }

  result = amatrix_mlx_result_to_r_matrix(coef);

  mlx_stream_free(stream);
  if (used_gpu && cpu_stream.ctx != NULL) {
    mlx_stream_free(cpu_stream);
  }
  amatrix_mlx_free_array_if_needed(qt);
  amatrix_mlx_free_array_if_needed(ay);
  amatrix_mlx_free_array_if_needed(rr);
  amatrix_mlx_free_array_if_needed(qty);
  amatrix_mlx_free_array_if_needed(coef);
  return result;
}

static int amatrix_mlx_rank_from_upper_triangular_array(mlx_array r) {
  const int* shape = mlx_array_shape(r);
  const int nrow = shape[0];
  const int ncol = shape[1];
  const int diag_len = nrow < ncol ? nrow : ncol;
  const float* data = mlx_array_data_float32(r);
  float max_diag = 0.0f;
  int rank = 0;

  if (data == NULL || diag_len <= 0) {
    return 0;
  }

  for (int i = 0; i < diag_len; ++i) {
    const float v = data[i * ncol + i];
    const float a = v < 0.0f ? -v : v;
    if (a > max_diag) {
      max_diag = a;
    }
  }

  {
    const double tol = ((double) (nrow > ncol ? nrow : ncol)) * 2.2204460492503131e-16 * (double) max_diag;
    for (int i = 0; i < diag_len; ++i) {
      const float v = data[i * ncol + i];
      const double a = (double) (v < 0.0f ? -v : v);
      if (a > tol) {
        rank += 1;
      }
    }
  }

  return rank;
}

static SEXP amatrix_mlx_tsqr_build_real(SEXP x, SEXP block_rows, SEXP q_keys, SEXP top_q_key, SEXP top_r_key, SEXP r_stack_key) {
  SEXP dim = getAttrib(x, R_DimSymbol);
  const double* x_data = REAL(x);
  const int nrow = INTEGER(dim)[0];
  const int ncol = INTEGER(dim)[1];
  const int block_rows_val = INTEGER(block_rows)[0];
  const int nblocks = (nrow + block_rows_val - 1) / block_rows_val;
  const int top_nrow = nblocks * ncol;
  /* CPU stream intentional: mlx_linalg_qr is not yet GPU-accelerated (MLX ≤0.31.1).
   * See amatrix_mlx_qr_real comment. Switch when MLX adds GPU QR. */
  mlx_stream stream = amatrix_mlx_cpu_stream();
  float* block_buf = NULL;
  float* r_stack_buf = NULL;
  mlx_array* leaf_q = NULL;
  mlx_array* leaf_r = NULL;
  SEXP result = R_NilValue;
  SEXP block_rows_r = R_NilValue;
  SEXP q_keys_r = R_NilValue;
  SEXP top_q_key_r = R_NilValue;
  SEXP top_r_key_r = R_NilValue;
  SEXP r_stack_key_r = R_NilValue;
  SEXP rank_r = R_NilValue;

  amatrix_mlx_install_error_handler();

  if (stream.ctx == NULL) {
    error("mlx CPU stream is unavailable");
  }

  block_buf = (float*) R_alloc((size_t)block_rows_val * (size_t)ncol, sizeof(float));
  r_stack_buf = (float*) R_alloc((size_t)top_nrow * (size_t)ncol, sizeof(float));
  leaf_q = (mlx_array*) R_alloc((size_t)nblocks, sizeof(mlx_array));
  leaf_r = (mlx_array*) R_alloc((size_t)nblocks, sizeof(mlx_array));

  PROTECT(block_rows_r = allocVector(INTSXP, nblocks));
  PROTECT(q_keys_r = duplicate(q_keys));

  /* Phase 1: Schedule all leaf QRs without per-block sync/eval.
   * mlx_array_new_data copies block_buf immediately so reusing it across
   * iterations is safe. Batching all schedules before any eval lets MLX's
   * lazy graph engine pipeline the leaf QRs on the GPU. */
  for (int block_idx = 0; block_idx < nblocks; ++block_idx) {
    const int row_start = block_idx * block_rows_val;
    const int block_nrow = (row_start + block_rows_val <= nrow) ? block_rows_val : (nrow - row_start);
    const int block_shape[2] = {block_nrow, ncol};
    mlx_array ax = mlx_array_new();
    leaf_q[block_idx] = mlx_array_new();
    leaf_r[block_idx] = mlx_array_new();

    INTEGER(block_rows_r)[block_idx] = block_nrow;
    copy_r_block_to_row_major_float(block_buf, x_data, nrow, ncol, row_start, block_nrow);
    ax = mlx_array_new_data(block_buf, block_shape, 2, MLX_FLOAT32);

    if (mlx_linalg_qr(&leaf_q[block_idx], &leaf_r[block_idx], ax, stream) != 0) {
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(ax);
      for (int j = 0; j <= block_idx; ++j) {
        amatrix_mlx_free_array_if_needed(leaf_q[j]);
        amatrix_mlx_free_array_if_needed(leaf_r[j]);
      }
      UNPROTECT(2);
      error("mlx_linalg_qr failed in tsqr leaf %d", block_idx);
    }
    amatrix_mlx_free_array_if_needed(ax);
  }

  /* Phase 2: Batch evaluate all leaf R matrices. Scheduling all QRs first
   * gives the MLX GPU stream the opportunity to execute them concurrently. */
  for (int block_idx = 0; block_idx < nblocks; ++block_idx) {
    if (mlx_array_eval(leaf_r[block_idx]) != 0) {
      mlx_stream_free(stream);
      for (int j = 0; j < nblocks; ++j) {
        amatrix_mlx_free_array_if_needed(leaf_q[j]);
        amatrix_mlx_free_array_if_needed(leaf_r[j]);
      }
      UNPROTECT(2);
      error("mlx_array_eval failed for tsqr leaf R %d", block_idx);
    }
  }

  /* Phase 3: Copy R data into r_stack_buf and store Q arrays in registry. */
  for (int block_idx = 0; block_idx < nblocks; ++block_idx) {
    const float* r_data = mlx_array_data_float32(leaf_r[block_idx]);
    amatrix_mlx_resident_entry* entry = NULL;

    if (r_data == NULL) {
      mlx_stream_free(stream);
      for (int j = 0; j < nblocks; ++j) {
        amatrix_mlx_free_array_if_needed(leaf_q[j]);
        amatrix_mlx_free_array_if_needed(leaf_r[j]);
      }
      UNPROTECT(2);
      error("mlx tsqr leaf R data unavailable for block %d", block_idx);
    }

    memcpy(
      r_stack_buf + ((size_t)block_idx * (size_t)ncol * (size_t)ncol),
      r_data,
      (size_t)ncol * (size_t)ncol * sizeof(float)
    );

    entry = amatrix_mlx_registry_reserve(CHAR(STRING_ELT(q_keys_r, block_idx)));
    entry->array = leaf_q[block_idx];

    amatrix_mlx_free_array_if_needed(leaf_r[block_idx]);
  }

  {
    const int top_shape[2] = {top_nrow, ncol};
    mlx_array ax = mlx_array_new();
    mlx_array q = mlx_array_new();
    mlx_array r = mlx_array_new();
    amatrix_mlx_resident_entry* entry = NULL;

    ax = mlx_array_new_data(r_stack_buf, top_shape, 2, MLX_FLOAT32);

    if (mlx_linalg_qr(&q, &r, ax, stream) != 0) {
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(ax);
      amatrix_mlx_free_array_if_needed(q);
      amatrix_mlx_free_array_if_needed(r);
      UNPROTECT(2);
      error("mlx_linalg_qr failed in tsqr top reduction");
    }

    if (mlx_array_eval(r) != 0) {
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(ax);
      amatrix_mlx_free_array_if_needed(q);
      amatrix_mlx_free_array_if_needed(r);
      UNPROTECT(2);
      error("mlx_array_eval failed in tsqr top reduction");
    }

    entry = amatrix_mlx_registry_reserve(CHAR(asChar(top_q_key)));
    entry->array = q;

    entry = amatrix_mlx_registry_reserve(CHAR(asChar(r_stack_key)));
    entry->array = ax;
    entry = amatrix_mlx_registry_reserve(CHAR(asChar(top_r_key)));
    entry->array = r;

    PROTECT(top_q_key_r = ScalarString(asChar(top_q_key)));
    PROTECT(top_r_key_r = ScalarString(asChar(top_r_key)));
    PROTECT(r_stack_key_r = ScalarString(asChar(r_stack_key)));
    PROTECT(rank_r = ScalarInteger(amatrix_mlx_rank_from_upper_triangular_array(r)));
    result = amatrix_named_list6(
      "block_rows", block_rows_r,
      "block_q_keys", q_keys_r,
      "r_stack_key", r_stack_key_r,
      "top_q_key", top_q_key_r,
      "top_r_key", top_r_key_r,
      "rank", rank_r
    );
    UNPROTECT(4);

    mlx_stream_free(stream);
  }

  UNPROTECT(2);
  return result;
}

/* When both operands are missing, selecting a payload can depend on
 * the operator, operand order and vector length. In that rare case use
 * R's own primitive on the original shapes, including scalar recycling. */
static SEXP arithmetic_input(SEXP x) {
  if (XLENGTH(x) == 1) return ScalarReal(REAL(x)[0]);
  if (!isObject(x)) return x;
  /* This call is for payload selection only. Do not dispatch on classes
   * such as a matrix subclass with its own arithmetic method. */
  SEXP plain = PROTECT(allocVector(REALSXP, XLENGTH(x)));
  memcpy(REAL(plain), REAL(x), XLENGTH(x) * sizeof(double));
  UNPROTECT(1);
  return plain;
}

static SEXP missing_reference(SEXP x, SEXP y, char op) {
  const char *name = op == '+' ? "+" : op == '-' ? "-" : op == '*' ? "*" : "/";
  SEXP a = PROTECT(arithmetic_input(x));
  SEXP b = PROTECT(arithmetic_input(y));
  SEXP call = PROTECT(lang3(install(name), a, b));
  SEXP value = eval(call, R_BaseEnv);
  R_xlen_t n = XLENGTH(x) > XLENGTH(y) ? XLENGTH(x) : XLENGTH(y);
  if (TYPEOF(value) != REALSXP || XLENGTH(value) != n)
    error("unexpected R result for MLX missing values");
  UNPROTECT(3);
  return value;
}

static void restore_ewise(SEXP result, SEXP lhs, SEXP rhs, char op) {
  R_xlen_t n = XLENGTH(result);
  bool unary = rhs == R_NilValue;
  if (TYPEOF(lhs) != REALSXP || (XLENGTH(lhs) != 1 && XLENGTH(lhs) != n) ||
      (!unary && (TYPEOF(rhs) != REALSXP || (XLENGTH(rhs) != 1 && XLENGTH(rhs) != n))))
    return;
  const double *a = REAL(lhs), *b = unary ? NULL : REAL(rhs);
  double *values = REAL(result);
  const double *reference = NULL;
  int sa = XLENGTH(lhs) != 1, sb = !unary && XLENGTH(rhs) != 1;
  for (R_xlen_t i = 0; i < n; ++i) {
    if (!isnan(values[i])) continue;
    double x = a[i * sa];
    if (unary) values[i] = -x;
    else {
      double y = b[i * sb];
      if (isnan(x) && isnan(y) && ISNA(x) != ISNA(y)) {
        if (!reference) {
          SEXP both = PROTECT(missing_reference(lhs, rhs, op));
          reference = REAL(both);
        }
        values[i] = reference[i];
      } else if (ISNA(x) || ISNA(y)) values[i] = NA_REAL + 0.0;
    }
  }
  if (reference) UNPROTECT(1);
}

static SEXP amatrix_mlx_ewise_real(SEXP lhs, SEXP rhs, SEXP op) {
  mlx_stream stream;
  mlx_array a = mlx_array_new();
  mlx_array b = mlx_array_new();
  mlx_array out = mlx_array_new();
  const char* op_name = CHAR(asChar(op));
  SEXP result = R_NilValue;
  bool rhs_was_null = isNull(rhs);

  amatrix_mlx_install_error_handler();

  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  a = amatrix_mlx_array_from_r_value(lhs);

  if (rhs_was_null) {
    if (strcmp(op_name, "-") == 0) {
      if (mlx_negative(&out, a, stream) != 0) {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(a);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx_negative failed");
      }
    } else {
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(a);
      error("unsupported unary op for mlx bridge");
    }
  } else {
    b = amatrix_mlx_array_from_r_value(rhs);
    if (strcmp(op_name, "+") == 0) {
      if (mlx_add(&out, a, b, stream) != 0) {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(a);
        amatrix_mlx_free_array_if_needed(b);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx_add failed");
      }
    } else if (strcmp(op_name, "-") == 0) {
      if (mlx_subtract(&out, a, b, stream) != 0) {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(a);
        amatrix_mlx_free_array_if_needed(b);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx_subtract failed");
      }
    } else if (strcmp(op_name, "*") == 0) {
      if (mlx_multiply(&out, a, b, stream) != 0) {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(a);
        amatrix_mlx_free_array_if_needed(b);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx_multiply failed");
      }
    } else if (strcmp(op_name, "/") == 0) {
      if (mlx_divide(&out, a, b, stream) != 0) {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(a);
        amatrix_mlx_free_array_if_needed(b);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx_divide failed");
      }
    } else {
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(a);
      amatrix_mlx_free_array_if_needed(b);
      error("unsupported binary op for mlx bridge");
    }
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(a);
    amatrix_mlx_free_array_if_needed(b);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_synchronize failed");
  }

  result = PROTECT(amatrix_mlx_result_to_r_matrix(out));
  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(a);
  amatrix_mlx_free_array_if_needed(b);
  amatrix_mlx_free_array_if_needed(out);
  restore_ewise(result, lhs, rhs, op_name[0]);
  UNPROTECT(1);
  return result;
}

/* Replace just NA and NaN. nan_to_num would also replace infinities.
 * MLX retains the graph inputs when building the reduction. */
static int amatrix_mlx_sum_axis(mlx_array *out, mlx_array x, int axis,
                                bool remove, mlx_array *missing, mlx_stream stream) {
  if (!remove) return mlx_sum_axis(out, x, axis, false, stream);
  mlx_array mask = mlx_array_new();
  mlx_array clean = mlx_array_new();
  mlx_array zero = mlx_array_new_float32(0.0f);
  int failed = mlx_isnan(&mask, x, stream) ||
               mlx_where(&clean, mask, zero, x, stream) ||
               mlx_sum_axis(out, clean, axis, false, stream);
  if (missing && !failed)
    failed = mlx_sum_axis(missing, mask, axis, false, stream);
  amatrix_mlx_free_array_if_needed(mask);
  amatrix_mlx_free_array_if_needed(clean);
  amatrix_mlx_free_array_if_needed(zero);
  return failed;
}

/* Matrix releases that map either missing input to NA still retain a
 * computed NaN (Inf - Inf). A later addition or division quiets an
 * assigned NA. Inspect just the ambiguous outputs, working backwards. */
static double matrix_nan_result(double sum, const float *p, int n, size_t stride, bool mean,
                                double na) {
  for (int j = n - 1; j >= 0; --j)
    if (isnan(p[j * stride])) return mean || j < n - 1 ? na + 0.0 : na;
  return sum;
}

struct axis_range {
  const float *data;
  double *out;
  int n, total;
  size_t outer, inner, parts;
  bool remove, mean, matrix_na;
  double empty, na;
};

/* Each worker owns whole outputs. Leave MLX and R calls, including
 * allocation and buffer access, on the main thread. */
static void shared_axis_range(void *context, size_t part) {
  const struct axis_range *work = context;
  const float *restrict data = work->data;
  double *restrict out = work->out;
  size_t outer = work->outer, inner = work->inner;
  bool remove = work->remove, mean = work->mean;
  int total = work->total, stripe = outer == 1 ? 64 : 8;
  size_t blocks = ((size_t)work->n + stripe - 1) / stripe;
  int first = (int)((part * blocks / work->parts) * stripe);
  int end = part + 1 == work->parts ? work->n :
            (int)(((part + 1) * blocks / work->parts) * stripe);
  int block = outer == 1 ? 256 : 8;
  /* Process independent outputs together, preserving the input order
   * within each sum even when very large values cancel. */
  for (int i = first; i < end; ) {
    int len = end - i < block ? end - i : block;
    double sums[256];
    int counts[256];
    memset(sums, 0, (size_t)len * sizeof(double));
    memset(counts, 0, (size_t)len * sizeof(int));
    int j = 0;
    /* When the reduced dimension is contiguous, take four adjacent
     * floats together. Each accumulator still sees its input in order. */
    if (inner == 1 && len == 8 && outer != 1) {
      for (; j <= total - 4; j += 4) {
        for (int k = 0; k < 8; ++k) {
          const float *p = data + (i + k) * outer + j;
          if (remove) {
            for (int h = 0; h < 4; ++h) {
              sums[k] += isnan(p[h]) ? 0 : p[h];
              counts[k] += !isnan(p[h]);
            }
          } else {
            sums[k] += p[0]; sums[k] += p[1]; sums[k] += p[2]; sums[k] += p[3];
          }
        }
      }
    }
    for (; j < total; ++j) {
      const float *src = data + i * outer + j * inner;
      if (outer == 1) {
        if (remove && !mean) {
          for (int k = 0; k < len; ++k) sums[k] += isnan(src[k]) ? 0 : src[k];
        } else if (remove) {
          for (int k = 0; k < len; ++k) {
            float v = src[k];
            counts[k] += !isnan(v);
            sums[k] += isnan(v) ? 0 : v;
          }
        } else {
          for (int k = 0; k < len; ++k) sums[k] += src[k];
        }
      } else {
        for (int k = 0; k < len; ++k) {
          float v = src[k * outer];
          if (!remove || !isnan(v)) { sums[k] += v; ++counts[k]; }
        }
      }
    }
    for (int k = 0; k < len; ++k) {
      int count = remove ? counts[k] : total;
      out[i + k] = !mean ? sums[k] : count ? sums[k] / count : work->empty;
      if (work->matrix_na && !remove && isnan(sums[k]))
        out[i + k] = matrix_nan_result(sums[k], data + (i + k) * outer, total, inner,
                                      mean, work->na);
    }
    i += len;
  }
}

/* On Apple Silicon a synchronized MLX buffer is directly readable.
 * Follow the physical strides of transpose views and allocate just the
 * output. Keep small inputs and constrained sessions on one thread. */
static SEXP amatrix_mlx_shared_axis(mlx_array x, int axis, bool remove, bool mean,
                                     double empty, bool matrix_na, size_t serial_limit) {
  int n = mlx_array_dim(x, 1 - axis), total = mlx_array_dim(x, axis);
  size_t size = (size_t)n * total;
  if (size > 8388608) return R_NilValue;
  mlx_array held = mlx_array_new();
  if (mlx_array_set(&held, x) || mlx_array_eval(held)) {
    amatrix_mlx_free_array_if_needed(held);
    return R_NilValue;
  }
  const float *data = mlx_array_data_float32(held);
  if (!data) {
    amatrix_mlx_free_array_if_needed(held);
    return R_NilValue;
  }
  const size_t *strides = mlx_array_strides(held);
  struct axis_range work = {data, NULL, n, total, strides[1 - axis], strides[axis],
                            1, remove, mean, matrix_na, empty, NA_REAL};
#ifdef MLX_PARALLEL_COPY
  if (size >= (work.outer == 1 ? 262144 : 131072) && n >= 64 && getpid() == mlx_owner &&
      !getenv("_R_CHECK_LIMIT_CORES_") && !getenv("VECLIB_MAXIMUM_THREADS") &&
      !getenv("OMP_NUM_THREADS")) {
    int parts = size < 262144 ? 2 : size < 1048576 ? 4 : size < 4194304 ? 6 : 8;
    int limit = n / (work.outer == 1 ? 64 : 8);
    if (parts > limit) parts = limit;
    SEXP setting = GetOption1(mlx_threads);
    if (isNumeric(setting) && XLENGTH(setting) == 1) {
      int cap = asInteger(setting);
      if (cap < parts) parts = cap;
    }
    if (parts > 1) work.parts = (size_t)parts;
  }
#endif
  /* On the M3 Max, contiguous per-output reads stay competitive for
   * longer. Defer larger inputs and narrow or constrained cases to MLX. */
  if (size > serial_limit && (work.parts < 4 || (work.inner != 1 && size > 4194304))) {
    amatrix_mlx_free_array_if_needed(held);
    return R_NilValue;
  }
  SEXP ans = PROTECT(allocVector(REALSXP, n));
  work.out = REAL(ans);
#ifdef MLX_PARALLEL_COPY
  if (work.parts > 1) dispatch_apply_f(work.parts, DISPATCH_APPLY_AUTO, &work, shared_axis_range);
  else
#endif
    shared_axis_range(&work, 0);
  amatrix_mlx_free_array_if_needed(held);
  UNPROTECT(1);
  return ans;
}

/* Large resident margins use the GPU. Read the short answer and, only
 * for an omitting mean, a count vector from the same mask. A NaN sum
 * can be resolved in unified memory without materializing an R matrix.
 * Return NULL on a driver failure so the planner can handle it. */
static SEXP amatrix_mlx_gpu_axis(mlx_array x, int axis, bool remove, bool mean, double empty) {
  int n = mlx_array_dim(x, 1 - axis), total = mlx_array_dim(x, axis);
  bool counts = remove && mean;
  mlx_stream stream;
  if (!amatrix_mlx_gpu_stream_ok(&stream)) return R_NilValue;
  mlx_array sums = mlx_array_new(), missing = mlx_array_new(), held = mlx_array_new();
  int failed = mlx_array_set(&held, x) ||
               amatrix_mlx_sum_axis(&sums, held, axis, remove, counts ? &missing : NULL, stream);
  if (!failed && counts) {
    mlx_array arrays[] = {sums, missing};
    mlx_vector_array both = mlx_vector_array_new_data(arrays, 2);
    failed = mlx_eval(both);
    mlx_vector_array_free(both);
  } else if (!failed) failed = mlx_array_eval(sums);
  mlx_stream_free(stream);
  const float *values = !failed && mlx_array_dtype(sums) == MLX_FLOAT32 &&
    mlx_array_size(sums) == (size_t)n ? mlx_array_data_float32(sums) : NULL;
  const int32_t *omit = counts && !failed && mlx_array_dtype(missing) == MLX_INT32 &&
    mlx_array_size(missing) == (size_t)n ? mlx_array_data_int32(missing) : NULL;
  SEXP ans = PROTECT(allocVector(REALSXP, n));
  if (!failed && (!n || (values && (!counts || omit)))) {
    const float *data = NULL;
    size_t inner = 0, outer = 0;
    double *out = REAL(ans);
    for (int i = 0; i < n; ++i) {
      int count = counts ? total - omit[i] : total;
      out[i] = !mean ? values[i] : count ? (double)values[i] / count : empty;
      if (!remove && isnan(values[i])) {
        if (!data) {
          if (mlx_array_eval(held) || !(data = mlx_array_data_float32(held))) {
            failed = 1;
            break;
          }
          const size_t *strides = mlx_array_strides(held);
          inner = strides[axis];
          outer = strides[1 - axis];
        }
        out[i] = matrix_nan_result(values[i], data + i * outer, total, inner, mean, NA_REAL);
      }
    }
  } else failed = 1;
  amatrix_mlx_free_array_if_needed(held);
  amatrix_mlx_free_array_if_needed(sums);
  amatrix_mlx_free_array_if_needed(missing);
  UNPROTECT(1);
  return failed ? R_NilValue : ans;
}

typedef struct {
  const float *values;
  size_t rs, cs;
} missing_source;

static missing_source mapped_input(mlx_array x) {
  if (mlx_array_dtype(x) != MLX_FLOAT32 || mlx_array_eval(x))
    error("cannot read MLX missing values");
  const size_t *strides = mlx_array_strides(x);
  missing_source src = {mlx_array_data_float32(x), strides[0], strides[1]};
  if (!src.values && mlx_array_size(x)) error("MLX input data is unavailable");
  return src;
}

static inline bool nan_at(missing_source src, size_t pos, size_t nr) {
  return isnan(src.values[(pos % nr) * src.rs + (pos / nr) * src.cs]);
}

static void store_mapped(SEXP key, mlx_array array, SEXP bits);

/* MLX sums return the same float NaN for NA, NaN and Inf - Inf. Project
 * the original NA positions onto the output axis. No map means no read
 * of the input buffer, including for a keyed reduction with na.rm. */
static SEXP sum_map(mlx_array a, SEXP left, int axis) {
  if (left == R_NilValue) return R_NilValue;
  size_t nr = mlx_array_dim(a, 0), nc = mlx_array_dim(a, 1);
  size_t n = axis ? nr : nc, len = (n + 7) / 8;
  SEXP input = na_positions(left);
  if ((size_t)XLENGTH(input) != (nr * nc + 7) / 8)
    error("invalid MLX sum input map");
  SEXP mask = PROTECT(allocVector(RAWSXP, len));
  const unsigned char *p = RAW(input);
  unsigned char *dst = RAW(mask);
  memset(dst, 0, len);
  for (size_t j = 0; j < (size_t)XLENGTH(input); ++j) {
    for (unsigned byte = p[j]; byte; byte &= byte - 1) {
      size_t pos = 8 * j + __builtin_ctz(byte);
      if (pos >= nr * nc) error("invalid MLX missing-value index");
      size_t index = axis ? pos % nr : pos / nr;
      dst[index >> 3] |= 1u << (index & 7);
    }
  }

  /* An NA can meet an ordinary NaN or opposing infinities in the same
   * sum. In that case R's accumulation order determines the payload. */
  missing_source src = mapped_input(a);
  size_t outer = axis ? src.rs : src.cs, inner = axis ? src.cs : src.rs;
  bool ambiguous = false;
  for (size_t k = 0; k < n && !ambiguous; ++k) {
    if (!(dst[k >> 3] & (1u << (k & 7)))) continue;
    size_t pos = axis ? k : k * nr, step = axis ? nr : 1;
    const float *values = src.values + k * outer;
    for (size_t j = 0; j < (axis ? nc : nr); ++j, pos += step) {
      if (!isfinite(values[j * inner]) && !(p[pos >> 3] & (1u << (pos & 7)))) {
        ambiguous = true;
        break;
      }
    }
  }
  if (ambiguous) {
    SEXP x = PROTECT(result_to_matrix(a, left));
    SEXP call = PROTECT(lang2(install(axis ? "rowSums" : "colSums"), x));
    SEXP ref = PROTECT(eval(call, R_BaseEnv));
    if (TYPEOF(ref) != REALSXP || (size_t)XLENGTH(ref) != n)
      error("invalid R reference for MLX sum");
    const double *values = REAL(ref);
    for (size_t k = 0; k < n; ++k)
      if (!ISNA(values[k])) dst[k >> 3] &= ~(1u << (k & 7));
    UNPROTECT(3);
  }
  bool any = false;
  for (size_t j = 0; j < len && !any; ++j) any = dst[j] != 0;
  SEXP result = any ? quiet_map(mask, R_NilValue) : R_NilValue;
  UNPROTECT(1);
  return result;
}

/* Small reductions may read shared memory on the host. */
static int last_axis_gpu = -1;

static SEXP amatrix_mlx_sum_axis_real(SEXP x, SEXP axis, bool resident,
                                       SEXP remove, SEXP out_key) {
  int axis_val = asInteger(axis);
  if (axis_val != 0 && axis_val != 1) error("invalid mlx reduction axis");
  int rm_na = asLogical(remove);
  if (rm_na == NA_LOGICAL) error("invalid 'na.rm' argument");
  amatrix_mlx_install_error_handler();
  /* A key refers to an owned array. Borrow it across the reduction without
   * downloading the input or releasing the registry's reference. */
  /* The host buffer already holds rows of the transpose. Swap the axis
   * for a linear upload and keep a resident array's logical orientation. */
  amatrix_mlx_resident_entry *source = resident ? resident_entry(x) : NULL;
  mlx_array ax = source ? source->array : amatrix_mlx_matrix_from_r_layout(x, true, NULL);
  if (!resident) axis_val = 1 - axis_val;
  if (mlx_array_ndim(ax) != 2) {
    if (!resident) amatrix_mlx_free_array_if_needed(ax);
    error("mlx reduction requires a matrix");
  }
  SEXP bits = PROTECT(source && !rm_na && source->na_bits ? source->na_bits : R_NilValue);
  SEXP saved = bits != R_NilValue ? source->sum_bits[axis_val] : NULL;
  SEXP map = PROTECT(saved ? saved : sum_map(ax, bits, axis_val));
  /* Reuse only the projected NA bits, at most 16 KiB per axis. Recheck
   * the key after allocation, which can move the table via a finalizer. */
  if (!saved && bits != R_NilValue && mlx_array_dim(ax, 1 - axis_val) <= 131072) {
    if (map != R_NilValue) R_PreserveObject(map);
    amatrix_mlx_resident_entry *current = amatrix_mlx_registry_find(CHAR(asChar(x)));
    if (current && current->array.ctx == ax.ctx && current->na_bits == bits &&
        !current->sum_bits[axis_val]) current->sum_bits[axis_val] = map;
    else if (map != R_NilValue) R_ReleaseObject(map);
  }
  /* A small host answer can be read from synchronized unified memory.
   * A device key always goes through the GPU and stays resident. */
  if (resident && out_key == R_NilValue && mlx_array_dtype(ax) == MLX_FLOAT32 &&
      mlx_array_size(ax)) {
    SEXP result = amatrix_mlx_shared_axis(ax, axis_val, rm_na, false, 0, false, 262144);
    if (result != R_NilValue) {
      if (map != R_NilValue)
        restore_range(REAL(result), RAW(na_positions(map)), XLENGTH(result), NA_REAL + 0.0);
      last_axis_gpu = 0;
      UNPROTECT(2);
      return result;
    }
  }
  mlx_stream stream;
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    if (!resident) amatrix_mlx_free_array_if_needed(ax);
    error("mlx GPU stream is unavailable");
  }
  mlx_array out = mlx_array_new();
  int failed = amatrix_mlx_sum_axis(&out, ax, axis_val, rm_na, NULL, stream) ||
               mlx_array_dtype(out) != MLX_FLOAT32 || mlx_array_eval(out);
  mlx_stream_free(stream);
  if (!resident) amatrix_mlx_free_array_if_needed(ax);
  if (failed) {
    amatrix_mlx_free_array_if_needed(out);
    error("mlx_sum_axis failed");
  }
  /* Publish only a complete result. The input and output key can coincide. */
  if (out_key != R_NilValue) {
    store_mapped(out_key, out, map);
    last_axis_gpu = 1;
    UNPROTECT(2);
    return R_NilValue;
  }
  SEXP result = make_r_numeric_vector_from_float(mlx_array_data_float32(out), (int) mlx_array_size(out));
  if (map != R_NilValue)
    restore_range(REAL(result), RAW(na_positions(map)), XLENGTH(result), NA_REAL + 0.0);
  amatrix_mlx_free_array_if_needed(out);
  last_axis_gpu = 1;
  UNPROTECT(2);
  return result;
}

static R_altrep_class_t mlx_result_class;

/* Test ownership and shape without requesting a pointer to R data. The
 * only valid view here is this driver's still-unread, immutable array. */
static mlx_array *amatrix_mlx_reusable_view(SEXP data, SEXP dim) {
  if (!ALTREP(data) || !R_altrep_inherits(data, mlx_result_class) ||
      R_altrep_data2(data) != R_NilValue || TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2)
    return NULL;
  int nr = INTEGER(dim)[0], nc = INTEGER(dim)[1];
  mlx_array *held = R_ExternalPtrAddr(R_altrep_data1(data));
  return held && mlx_array_ndim(*held) == 2 && mlx_array_dim(*held, 0) == nr &&
         mlx_array_dim(*held, 1) == nc ? held : NULL;
}

static SEXP transpose_na_bits(SEXP bits, size_t nr, size_t nc) {
  if (TYPEOF(bits) == VECSXP) {
    SEXP mask = PROTECT(transpose_na_bits(VECTOR_ELT(bits, 0), nr, nc));
    SEXP subset = VECTOR_ELT(bits, 1);
    SEXP quiet = PROTECT(subset == R_NilValue ? subset : transpose_na_bits(subset, nr, nc));
    SEXP map = quiet_map(mask, quiet);
    UNPROTECT(2);
    return map;
  }
  SEXP out = PROTECT(allocVector(RAWSXP, XLENGTH(bits)));
  const unsigned char *mask = RAW(bits);
  unsigned char *dst = RAW(out);
  memset(dst, 0, XLENGTH(out));
  for (size_t j = 0; j < nc; ++j) {
    for (size_t i = 0; i < nr; ++i) {
      size_t k = i + nr * j, l = j + nc * i;
      if (mask[k / 8] & (1u << (k % 8))) dst[l / 8] |= 1u << (l % 8);
    }
  }
  UNPROTECT(1);
  return out;
}

/* A view or scalar result can share an immutable map with an input.
 * Preserve it before reserve, even for an in-place replacement. */
static void store_mapped(SEXP key, mlx_array array, SEXP bits) {
  PROTECT(bits);
  if (bits != R_NilValue) R_PreserveObject(bits);
  amatrix_mlx_resident_entry *entry = amatrix_mlx_registry_reserve(CHAR(asChar(key)));
  entry->array = array;
  entry->na_bits = bits == R_NilValue ? NULL : bits;
  UNPROTECT(1);
}

static SEXP amatrix_mlx_resident_store_real(SEXP key, SEXP x) {
  /* A plain Matrix returned by a previous product can still own its
   * immutable MLX array. A read, edit or reshape invalidates this path. */
  if (Rf_isS4(x) && inherits(x, "dgeMatrix")) {
    SEXP data = getAttrib(x, install("x"));
    SEXP dim = getAttrib(x, install("Dim"));
    mlx_array *held = amatrix_mlx_reusable_view(data, dim);
    if (held) {
      amatrix_mlx_require_device();
      mlx_array copy = mlx_array_new();
      if (mlx_array_set(&copy, *held) != 0) {
        amatrix_mlx_free_array_if_needed(copy);
        error("resident_store: failed to retain MLX array");
      }
      store_mapped(key, copy, R_ExternalPtrTag(R_altrep_data1(data)));
      return ScalarLogical(1);
    }
  }
  /* R already stores rows of the transpose contiguously. Cast the linear
   * buffer once, then represent the original orientation as an MLX view. */
  SEXP bits = R_NilValue;
  mlx_array storage = amatrix_mlx_matrix_from_r_layout(x, true, &bits);
  PROTECT(bits);
  mlx_array arr = mlx_array_new();
  mlx_stream stream;
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    amatrix_mlx_free_array_if_needed(storage);
    error("mlx GPU stream is unavailable");
  }
  /* MLX owns the converted buffer. Keep the transpose in the graph so
   * both operands can be evaluated with the first operation that uses
   * them. No live R pointer is needed after this call. */
  int failed = storage.ctx == NULL || mlx_transpose(&arr, storage, stream) != 0;
  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(storage);
  if (failed) {
    amatrix_mlx_free_array_if_needed(arr);
    error("resident_store: cannot build the MLX input");
  }
  store_mapped(key, arr, bits);
  UNPROTECT(1);
  return ScalarLogical(1);
}

/* Both paths evaluate the output synchronously. A stream barrier before
 * this point would wait on earlier work without scheduling the product.
 * Only eager callers need the cast and copy into a host double matrix. */
static SEXP amatrix_mlx_resident_result(mlx_array arr, SEXP defer) {
  if (asLogical(defer) != TRUE) return amatrix_mlx_result_to_r_matrix(arr);
  if (mlx_array_eval(arr) != 0) error("mlx deferred evaluation failed");
  return R_NilValue;
}

static SEXP amatrix_mlx_resident_materialize_real(SEXP key) {
  amatrix_mlx_resident_entry *entry = resident_entry(key);
  SEXP bits = PROTECT(entry->na_bits ? entry->na_bits : R_NilValue);
  SEXP result = result_to_matrix(entry->array, bits);
  UNPROTECT(1);
  return result;
}

/* An ordinary Matrix slot can outlive the wrapper and its registry entry.
 * Retain a separate MLX array handle until first access or garbage collection.
 * No R callbacks, pointers into the registry or serialized keys are needed. */
static void mlx_view_release(SEXP ref) {
  mlx_array* held = R_ExternalPtrAddr(ref);
  if (held) {
    R_ClearExternalPtr(ref);
    amatrix_mlx_free_array_if_needed(*held);
    free(held);
  }
}

static R_xlen_t mlx_view_length(SEXP x) {
  return (R_xlen_t) REAL_ELT(R_ExternalPtrProtected(R_altrep_data1(x)), 0);
}

static SEXP mlx_view_data(SEXP x) {
  SEXP data = R_altrep_data2(x);
  if (data != R_NilValue) return data;
  SEXP ref = R_altrep_data1(x);
  mlx_array* held = R_ExternalPtrAddr(ref);
  if (!held) error("MLX result is no longer available");
  const int* shape = mlx_array_shape(*held);
  const size_t* strides = mlx_array_strides(*held);
  const float* in = mlx_array_data_float32(*held);
  if (in == NULL && mlx_view_length(x)) error("MLX result data is unavailable");
  data = PROTECT(allocVector(REALSXP, mlx_view_length(x)));
  copy_mlx_to_r(REAL(data), in, shape[0], shape[1], strides[0], strides[1],
                R_ExternalPtrTag(ref));
  R_SetExternalPtrTag(ref, R_NilValue);
  R_set_altrep_data2(x, data);
  mlx_view_release(ref);
  UNPROTECT(1);
  return data;
}

static double mlx_view_element(SEXP x, R_xlen_t i) {
  return REAL_ELT(mlx_view_data(x), i);
}

static R_xlen_t mlx_view_region(SEXP x, R_xlen_t i, R_xlen_t n, double* buf) {
  R_xlen_t len = mlx_view_length(x);
  if (i < 0 || i >= len || n <= 0) return 0;
  if (n > len - i) n = len - i;
  memcpy(buf, REAL(mlx_view_data(x)) + i, (size_t)n * sizeof(double));
  return n;
}

static void* mlx_view_pointer(SEXP x, Rboolean writable) {
  return REAL(mlx_view_data(x));
}

static const void* mlx_view_pointer_or_null(SEXP x) {
  SEXP data = R_altrep_data2(x);
  return data == R_NilValue ? NULL : REAL(data);
}

static SEXP amatrix_mlx_transpose_resident_real(SEXP x_key, SEXP out_key) {
  mlx_stream stream;
  amatrix_mlx_resident_entry *source = resident_entry(x_key);
  mlx_array ax = source->array;
  mlx_array at = mlx_array_new();

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  if (mlx_transpose(&at, ax, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(at);
    error("mlx resident transpose failed");
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(at);
    error("mlx resident transpose synchronize failed");
  }

  mlx_stream_free(stream);
  SEXP bits = PROTECT(source->na_bits ? source->na_bits : R_NilValue);
  if (bits != R_NilValue)
    bits = transpose_na_bits(bits, mlx_array_dim(ax, 0), mlx_array_dim(ax, 1));
  store_mapped(out_key, at, bits);
  UNPROTECT(1);
  return ScalarLogical(1);
}

/* Compute (B' A')' so the result can be downloaded linearly into R's
 * column-major storage. Transposes are stride changes, not host copies.
 * The ordinary API also accepts vectors, where order must be preserved. */
static int amatrix_mlx_column_product(mlx_array* out, mlx_array a, mlx_array b, mlx_stream stream) {
  if (mlx_array_ndim(a) != 2 || mlx_array_ndim(b) != 2)
    return mlx_matmul(out, a, b, stream);
  mlx_array at = mlx_array_new(), bt = mlx_array_new(), ct = mlx_array_new();
  int failed = mlx_transpose(&bt, b, stream) != 0 ||
               mlx_transpose(&at, a, stream) != 0 ||
               mlx_matmul(&ct, bt, at, stream) != 0 ||
               mlx_transpose(out, ct, stream) != 0;
  amatrix_mlx_free_array_if_needed(ct);
  amatrix_mlx_free_array_if_needed(at);
  amatrix_mlx_free_array_if_needed(bt);
  return failed;
}

static SEXP amatrix_mlx_matmul_resident_real(SEXP x_key, SEXP y_key, SEXP out_key, SEXP defer) {
  mlx_stream stream;
  mlx_array ax = amatrix_mlx_array_from_resident_key(x_key);
  mlx_array ay = amatrix_mlx_array_from_resident_key(y_key);
  mlx_array out = mlx_array_new();
  amatrix_mlx_resident_entry* entry = NULL;

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  if (amatrix_mlx_column_product(&out, ax, ay, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident matmul failed");
  }

  mlx_stream_free(stream);
  entry = amatrix_mlx_registry_reserve(CHAR(asChar(out_key)));
  entry->array = out;
  return amatrix_mlx_resident_result(entry->array, defer);
}

static SEXP amatrix_mlx_matmul_resident_host_real(SEXP x_key, SEXP y) {
  mlx_stream stream;
  mlx_array ax = amatrix_mlx_array_from_resident_key(x_key);
  mlx_array ay = mlx_array_new();
  mlx_array out = mlx_array_new();
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  ay = amatrix_mlx_matrix_from_r(y);

  if (mlx_matmul(&out, ax, ay, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident-host matmul failed");
  }

  result = amatrix_mlx_result_to_r_matrix(out);

  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(ay);
  amatrix_mlx_free_array_if_needed(out);
  return result;
}

static SEXP amatrix_mlx_crossprod_resident_real(SEXP x_key, SEXP y_key, SEXP out_key, SEXP defer) {
  mlx_stream stream;
  mlx_array ax = amatrix_mlx_array_from_resident_key(x_key);
  mlx_array ay = isNull(y_key) ? ax : amatrix_mlx_array_from_resident_key(y_key);
  mlx_array at = mlx_array_new();
  mlx_array out = mlx_array_new();
  amatrix_mlx_resident_entry* entry = NULL;

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  if (mlx_transpose(&at, ax, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(at);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident crossprod transpose failed");
  }

  if (amatrix_mlx_column_product(&out, at, ay, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(at);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident crossprod matmul failed");
  }

  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(at);
  entry = amatrix_mlx_registry_reserve(CHAR(asChar(out_key)));
  entry->array = out;
  return amatrix_mlx_resident_result(entry->array, defer);
}

static SEXP amatrix_mlx_tcrossprod_resident_real(SEXP x_key, SEXP y_key, SEXP out_key, SEXP defer) {
  mlx_stream stream;
  mlx_array ax = amatrix_mlx_array_from_resident_key(x_key);
  mlx_array ay = isNull(y_key) ? ax : amatrix_mlx_array_from_resident_key(y_key);
  mlx_array bt = mlx_array_new();
  mlx_array out = mlx_array_new();
  amatrix_mlx_resident_entry* entry = NULL;

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  if (mlx_transpose(&bt, ay, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(bt);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident tcrossprod transpose failed");
  }

  if (amatrix_mlx_column_product(&out, ax, bt, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(bt);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx resident tcrossprod matmul failed");
  }

  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(bt);
  entry = amatrix_mlx_registry_reserve(CHAR(asChar(out_key)));
  entry->array = out;
  return amatrix_mlx_resident_result(entry->array, defer);
}

static SEXP quiet_result(SEXP map) {
  if (quiet_positions(map) == na_positions(map)) return map;
  return quiet_map(na_positions(map), R_NilValue);
}

/* Check only positions where one operand is NA. Neither the clean path
 * nor an operation with an ordinary scalar reads a device buffer here.
 * An NA/NaN collision needs R's vector operation to disambiguate it. */
static SEXP ewise_map(mlx_array a, SEXP left, mlx_array b, SEXP right,
                      SEXP rhs, const char *op) {
  if (rhs == R_NilValue) return left;
  bool pair = isString(rhs) && XLENGTH(rhs) == 1;
  if (!pair && (TYPEOF(rhs) != REALSXP || XLENGTH(rhs) != 1)) return R_NilValue;
  double scalar = pair ? 0 : REAL_ELT(rhs, 0);
  bool all = isnan(scalar) && ISNA(scalar);
  if (left == R_NilValue && right == R_NilValue && !all) return R_NilValue;
  if (!pair && !isnan(scalar)) return quiet_result(left);
  if (mlx_array_ndim(a) != 2 || (pair && (mlx_array_ndim(b) != 2 ||
      mlx_array_dim(a, 0) != mlx_array_dim(b, 0) ||
      mlx_array_dim(a, 1) != mlx_array_dim(b, 1))))
    error("MLX missing-value maps require identical matrix dimensions");
  size_t nr = mlx_array_dim(a, 0), n = mlx_array_size(a), len = (n + 7) / 8;
  if ((left != R_NilValue && (size_t)XLENGTH(na_positions(left)) != len) ||
      (right != R_NilValue && (size_t)XLENGTH(na_positions(right)) != len))
    error("invalid MLX operand map");
  const unsigned char *p = left == R_NilValue ? NULL : RAW(na_positions(left));
  const unsigned char *q = right == R_NilValue ? NULL : RAW(na_positions(right));
  missing_source x = {0}, y = {0};
  if (q || all) x = mapped_input(a);
  if (p && pair) y = mapped_input(b);
  SEXP positions = PROTECT(allocVector(RAWSXP, len));
  unsigned char *dst = RAW(positions);
  const double *reference = NULL;
  bool any = false;
  for (size_t j = 0; j < len; ++j) {
    unsigned lhs_na = p ? p[j] : 0, rhs_na = q ? q[j] : 0;
    if (all) rhs_na = n - 8 * j < 8 ? (1u << (n - 8 * j)) - 1u : 255u;
    unsigned byte = lhs_na | rhs_na;
    for (unsigned candidates = lhs_na ^ rhs_na; candidates; candidates &= candidates - 1) {
      unsigned bit = (unsigned)__builtin_ctz(candidates);
      size_t pos = j * 8 + bit;
      if (pos >= n) error("invalid MLX missing-value index");
      if (!reference) {
        bool collision = (rhs_na & (1u << bit)) ? nan_at(x, pos, nr)
                                                : (!pair || nan_at(y, pos, nr));
        if (!collision) continue;
        SEXP l = PROTECT(result_to_matrix(a, left));
        SEXP r = PROTECT(pair ? result_to_matrix(b, right) : rhs);
        SEXP value = PROTECT(op[0] == 'r' ? missing_reference(r, l, op[1]) :
                                             missing_reference(l, r, op[0]));
        reference = REAL(value);
      }
      if (!ISNA(reference[pos])) byte &= ~(1u << bit);
    }
    dst[j] = (unsigned char)byte;
    any |= byte != 0;
  }
  SEXP map = any ? quiet_map(positions, R_NilValue) : R_NilValue;
  UNPROTECT(reference ? 4 : 1);
  return map;
}

static SEXP amatrix_mlx_ewise_resident_real(SEXP lhs_key, SEXP rhs, SEXP op, SEXP out_key, SEXP defer) {
  mlx_stream stream;
  amatrix_mlx_resident_entry *source = resident_entry(lhs_key);
  mlx_array a = source->array;
  SEXP left = PROTECT(source->na_bits ? source->na_bits : R_NilValue);
  amatrix_mlx_resident_entry *other = isString(rhs) && XLENGTH(rhs) == 1
    ? resident_entry(rhs) : NULL;
  mlx_array b = other ? other->array : mlx_array_new();
  SEXP right = PROTECT(other && other->na_bits ? other->na_bits : R_NilValue);
  mlx_array out = mlx_array_new();
  const char* op_name = CHAR(asChar(op));
  SEXP result = R_NilValue;
  bool rhs_was_null = isNull(rhs);
  bool owns_rhs = false;

  amatrix_mlx_install_error_handler();
  SEXP bits = PROTECT(ewise_map(a, left, b, right, rhs, op_name));
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  if (rhs_was_null) {
    if (strcmp(op_name, "-") == 0) {
      if (mlx_negative(&out, a, stream) != 0) {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx resident negative failed");
      }
    } else {
      mlx_stream_free(stream);
      error("unsupported unary op for resident mlx bridge");
    }
  } else {
    if (!other) {
      b = amatrix_mlx_array_from_r_value(rhs);
      owns_rhs = true;
    }

    /* The registry key is always first in this interface. Keep its
     * ownership separate from the order of the mathematical operands. */
    bool reverse = strcmp(op_name, "r-") == 0 || strcmp(op_name, "r/") == 0;
    if (reverse) ++op_name;
    if (strcmp(op_name, "+") == 0) {
      if (mlx_add(&out, a, b, stream) != 0) {
        mlx_stream_free(stream);
        if (owns_rhs) amatrix_mlx_free_array_if_needed(b);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx resident add failed");
      }
    } else if (strcmp(op_name, "-") == 0) {
      if (mlx_subtract(&out, reverse ? b : a, reverse ? a : b, stream) != 0) {
        mlx_stream_free(stream);
        if (owns_rhs) amatrix_mlx_free_array_if_needed(b);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx resident subtract failed");
      }
    } else if (strcmp(op_name, "*") == 0) {
      if (mlx_multiply(&out, a, b, stream) != 0) {
        mlx_stream_free(stream);
        if (owns_rhs) amatrix_mlx_free_array_if_needed(b);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx resident multiply failed");
      }
    } else if (strcmp(op_name, "/") == 0) {
      if (mlx_divide(&out, reverse ? b : a, reverse ? a : b, stream) != 0) {
        mlx_stream_free(stream);
        if (owns_rhs) amatrix_mlx_free_array_if_needed(b);
        amatrix_mlx_free_array_if_needed(out);
        error("mlx resident divide failed");
      }
    } else {
      mlx_stream_free(stream);
      if (owns_rhs) amatrix_mlx_free_array_if_needed(b);
      error("unsupported binary op for resident mlx bridge");
    }
  }

  /* The output is evaluated synchronously by amatrix_mlx_resident_result.
   * A stream barrier here would run before scheduling that expression. */
  store_mapped(out_key, out, bits);
  result = bits != R_NilValue && asLogical(defer) != TRUE
    ? result_to_matrix(out, bits) : amatrix_mlx_resident_result(out, defer);
  UNPROTECT(3);

  if (owns_rhs) {
    amatrix_mlx_free_array_if_needed(b);
  }
  mlx_stream_free(stream);
  return result;
}

#endif

static SEXP amatrix_mlx_probe_available(const char *probe) {
#ifdef HAVE_MLXC
  /* Probing is default-ON: set AMATRIX_MLX_PROBE_GPU=0 to opt out.
     Historical note: on MLX <= 0.29.x mlx_default_gpu_stream_new()
     threw NSRangeException under direct `Rscript file.R` launch
     (https://github.com/ml-explore/mlx/issues/2691), so this gate
     used to require an explicit opt-in.  The crash no longer
     reproduces on mlx >= 0.31 (26/26 certified file-entry runs,
     2026-07-01; see tools/certify-mlx-file-entry.R in the core repo),
     and the core registry now runs the first probe of a session in a
     disposable child process, so a regression degrades to CPU instead
     of aborting the session. */
  if (probe != NULL && strcmp(probe, "0") == 0) {
    return ScalarLogical(0);
  }
  mlx_stream stream;
  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    return ScalarLogical(0);
  }
  mlx_stream_free(stream);
  return ScalarLogical(1);
#else
  (void)probe;
  return ScalarLogical(0);
#endif
}

SEXP amatrix_mlx_native_available_bridge(void) {
  return amatrix_mlx_probe_available(getenv("AMATRIX_MLX_PROBE_GPU"));
}

/* An unset or empty flag needs the isolated first probe in R. Check
 * the live environment on every call: a disabled session must never
 * enter the driver, and clearing the flag must re-enable isolation. */
SEXP amatrix_mlx_configured_available_bridge(void) {
  const char *probe = getenv("AMATRIX_MLX_PROBE_GPU");
  if (!probe || !*probe) return ScalarLogical(NA_LOGICAL);
  return amatrix_mlx_probe_available(probe);
}

SEXP amatrix_mlx_bridge_info_bridge(void) {
  SEXP out = PROTECT(allocVector(VECSXP, 3));
  SEXP names = PROTECT(allocVector(STRSXP, 3));

  SET_STRING_ELT(names, 0, mkChar("compiled"));
  SET_STRING_ELT(names, 1, mkChar("native"));
  SET_STRING_ELT(names, 2, mkChar("engine"));

  SET_VECTOR_ELT(out, 0, ScalarLogical(1));
#ifdef HAVE_MLXC
  SET_VECTOR_ELT(out, 1, ScalarLogical(1));
  SET_VECTOR_ELT(out, 2, mkString("mlx-c"));
#else
  SET_VECTOR_ELT(out, 1, ScalarLogical(0));
  SET_VECTOR_ELT(out, 2, mkString("mock-c-bridge"));
#endif

  setAttrib(out, R_NamesSymbol, names);
  UNPROTECT(2);
  return out;
}

SEXP amatrix_mlx_resident_has_bridge(SEXP key) {
#ifdef HAVE_MLXC
  return ScalarLogical(amatrix_mlx_registry_find(CHAR(asChar(key))) != NULL);
#else
  return ScalarLogical(0);
#endif
}

SEXP amatrix_mlx_resident_store_bridge(SEXP key, SEXP x) {
#ifdef HAVE_MLXC
  return amatrix_mlx_resident_store_real(key, x);
#else
  error("mlx residency requires mlx-c");
#endif
}

SEXP amatrix_mlx_resident_drop_bridge(SEXP key) {
#ifdef HAVE_MLXC
  amatrix_mlx_registry_drop(CHAR(asChar(key)));
  return ScalarLogical(1);
#else
  return ScalarLogical(0);
#endif
}

/* Inspect RHS width without paying for a round trip through R memory. */
SEXP amatrix_mlx_resident_dim_bridge(SEXP key) {
#ifdef HAVE_MLXC
  mlx_array a = amatrix_mlx_array_from_resident_key(key);
  if (mlx_array_ndim(a) != 2) error("expected a resident matrix");
  const int *shape = mlx_array_shape(a);
  SEXP dim = PROTECT(allocVector(INTSXP, 2));
  INTEGER(dim)[0] = shape[0];
  INTEGER(dim)[1] = shape[1];
  UNPROTECT(1);
  return dim;
#else
  error("resident matrix dimensions require mlx-c");
  return R_NilValue;
#endif
}

SEXP amatrix_mlx_resident_materialize_bridge(SEXP key) {
#ifdef HAVE_MLXC
  return amatrix_mlx_resident_materialize_real(key);
#else
  error("mlx residency requires mlx-c");
#endif
}

void amatrix_mlx_init_views(DllInfo* dll) {
#ifdef MLX_PARALLEL_COPY
  mlx_owner = getpid();
  mlx_threads = install("amatrix.cpu_threads");
#endif
#ifdef HAVE_MLXC
  mlx_result_class = R_make_altreal_class("resident_result", "amatrix.mlx", dll);
  R_set_altrep_Length_method(mlx_result_class, mlx_view_length);
  R_set_altreal_Elt_method(mlx_result_class, mlx_view_element);
  R_set_altreal_Get_region_method(mlx_result_class, mlx_view_region);
  R_set_altvec_Dataptr_method(mlx_result_class, mlx_view_pointer);
  R_set_altvec_Dataptr_or_null_method(mlx_result_class, mlx_view_pointer_or_null);
  /* Default serialization writes an ordinary, self-contained double vector. */
#endif
}

SEXP amatrix_mlx_reusable_view_bridge(SEXP data, SEXP dim) {
#ifdef HAVE_MLXC
  return ScalarLogical(amatrix_mlx_reusable_view(data, dim) != NULL);
#else
  return ScalarLogical(0);
#endif
}

SEXP amatrix_mlx_resident_view_bridge(SEXP key, SEXP dim) {
#ifdef HAVE_MLXC
  if (TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2 ||
      INTEGER(dim)[0] < 0 || INTEGER(dim)[1] < 0 ||
      (double) INTEGER(dim)[0] * INTEGER(dim)[1] > R_XLEN_T_MAX)
    error("invalid MLX view dimensions");
  SEXP len = PROTECT(ScalarReal((double) INTEGER(dim)[0] * INTEGER(dim)[1]));
  SEXP ref = PROTECT(R_MakeExternalPtr(NULL, R_NilValue, len));
  R_RegisterCFinalizerEx(ref, mlx_view_release, TRUE);
  amatrix_mlx_resident_entry *entry = resident_entry(key);
  if (entry->na_bits) R_SetExternalPtrTag(ref, entry->na_bits);
  mlx_array arr = entry->array;
  if (mlx_array_dtype(arr) != MLX_FLOAT32 || mlx_array_ndim(arr) != 2 ||
      mlx_array_dim(arr, 0) != INTEGER(dim)[0] ||
      mlx_array_dim(arr, 1) != INTEGER(dim)[1])
    error("unexpected MLX result shape or type");
  mlx_array* held = malloc(sizeof(*held));
  if (!held) error("failed to allocate MLX result handle");
  *held = mlx_array_new();
  R_SetExternalPtrAddr(ref, held);
  if (mlx_array_set(held, arr) != 0 || mlx_array_eval(*held) != 0) {
    mlx_view_release(ref);
    error("failed to retain MLX result");
  }
  SEXP view = R_new_altrep(mlx_result_class, ref, R_NilValue);
  UNPROTECT(2);
  return view;
#else
  error("mlx residency requires mlx-c");
#endif
}

SEXP amatrix_mlx_transpose_resident_bridge(SEXP x_key, SEXP out_key) {
#ifdef HAVE_MLXC
  return amatrix_mlx_transpose_resident_real(x_key, out_key);
#else
  error("mlx residency requires mlx-c");
#endif
}

SEXP amatrix_mlx_matmul_resident_bridge(SEXP x_key, SEXP y_key, SEXP out_key, SEXP defer) {
#ifdef HAVE_MLXC
  return amatrix_mlx_matmul_resident_real(x_key, y_key, out_key, defer);
#else
  error("mlx residency requires mlx-c");
#endif
}

SEXP amatrix_mlx_matmul_resident_host_bridge(SEXP x_key, SEXP y) {
#ifdef HAVE_MLXC
  return amatrix_mlx_matmul_resident_host_real(x_key, y);
#else
  error("mlx residency requires mlx-c");
#endif
}

SEXP amatrix_mlx_crossprod_resident_bridge(SEXP x_key, SEXP y_key, SEXP out_key, SEXP defer) {
#ifdef HAVE_MLXC
  return amatrix_mlx_crossprod_resident_real(x_key, y_key, out_key, defer);
#else
  error("mlx residency requires mlx-c");
#endif
}

SEXP amatrix_mlx_tcrossprod_resident_bridge(SEXP x_key, SEXP y_key, SEXP out_key, SEXP defer) {
#ifdef HAVE_MLXC
  return amatrix_mlx_tcrossprod_resident_real(x_key, y_key, out_key, defer);
#else
  error("mlx residency requires mlx-c");
#endif
}

SEXP amatrix_mlx_ewise_resident_bridge(SEXP lhs_key, SEXP rhs, SEXP op, SEXP out_key, SEXP defer) {
#ifdef HAVE_MLXC
  return amatrix_mlx_ewise_resident_real(lhs_key, rhs, op, out_key, defer);
#else
  error("mlx residency requires mlx-c");
#endif
}

#ifdef HAVE_MLXC
/* Only ambiguous NA/NaN pairs need R to select a payload. Match sweep's
 * expanded, column-major RHS so R uses the same vector operation. */
static SEXP sweep_reference(mlx_array a, SEXP left, SEXP v, int margin, char op) {
  int nr = mlx_array_dim(a, 0), nc = mlx_array_dim(a, 1);
  SEXP x = PROTECT(result_to_matrix(a, left));
  SEXP y = PROTECT(allocMatrix(REALSXP, nr, nc));
  const double *stats = REAL(v);
  double *p = REAL(y);
  bool scalar = XLENGTH(v) == 1;
  for (int j = 0; j < nc; ++j)
    for (int i = 0; i < nr; ++i)
      *p++ = stats[scalar ? 0 : margin == 1 ? i : j];
  SEXP result = missing_reference(x, y, op);
  UNPROTECT(2);
  return result;
}

/* A finite statistic shares the input map. A missing statistic affects
 * only the rows or columns on which it is broadcast. */
static SEXP sweep_map(mlx_array a, SEXP left, SEXP v, int margin, char op) {
  if (v == R_NilValue) return R_NilValue;
  const double *stats = REAL(v);
  size_t len = XLENGTH(v);
  bool any_na = false, any_nan = false;
  for (size_t i = 0; i < len; ++i) {
    if (!isnan(stats[i])) continue;
    if (ISNA(stats[i])) any_na = true;
    else any_nan = true;
  }
  if (!any_na && (!any_nan || left == R_NilValue)) return quiet_result(left);

  size_t nr = mlx_array_dim(a, 0), nc = mlx_array_dim(a, 1);
  size_t bytes = (mlx_array_size(a) + 7) / 8;
  if (left != R_NilValue && (size_t)XLENGTH(na_positions(left)) != bytes)
    error("invalid MLX sweep map");
  SEXP positions = PROTECT(allocVector(RAWSXP, bytes));
  unsigned char *dst = RAW(positions);
  if (left != R_NilValue) memcpy(dst, RAW(na_positions(left)), bytes);
  else memset(dst, 0, bytes);
  missing_source x = {0};
  if (any_na) x = mapped_input(a);
  const double *reference = NULL;
  for (size_t k = 0; k < (margin == 1 ? nr : nc); ++k) {
    double value = stats[len == 1 ? 0 : k];
    if (!isnan(value)) continue;
    bool rhs_na = ISNA(value);
    size_t start = margin == 1 ? k : k * nr;
    size_t step = margin == 1 ? nr : 1;
    size_t count = margin == 1 ? nc : nr;
    for (size_t j = 0; j < count; ++j) {
      size_t pos = start + step * j;
      unsigned char bit = 1u << (pos & 7);
      unsigned char *byte = dst + (pos >> 3);
      if (rhs_na == ((*byte & bit) != 0)) continue;
      if (rhs_na && !nan_at(x, pos, nr)) {
        *byte |= bit;
        continue;
      }
      if (!reference) {
        SEXP r = PROTECT(sweep_reference(a, left, v, margin, op));
        reference = REAL(r);
      }
      if (ISNA(reference[pos])) *byte |= bit;
      else *byte &= ~bit;
    }
  }
  bool any = false;
  for (size_t j = 0; j < bytes && !any; ++j) any = dst[j] != 0;
  SEXP map = any ? quiet_map(positions, R_NilValue) : R_NilValue;
  UNPROTECT(reference ? 2 : 1);
  return map;
}

static SEXP amatrix_mlx_broadcast_ewise_resident_real(
    SEXP lhs_key, SEXP v, SEXP margin_r, SEXP op, SEXP out_key, bool defer) {
  amatrix_mlx_resident_entry *source = resident_entry(lhs_key);
  mlx_array a = source->array;
  SEXP left = PROTECT(source->na_bits ? source->na_bits : R_NilValue);
  amatrix_mlx_resident_entry *other = isString(v) && XLENGTH(v) == 1 ? resident_entry(v) : NULL;
  mlx_array raw = other ? other->array : mlx_array_new();
  SEXP right = PROTECT(other && other->na_bits ? other->na_bits : R_NilValue);
  if (mlx_array_ndim(a) != 2 || XLENGTH(margin_r) != 1 ||
      (asInteger(margin_r) != 1 && asInteger(margin_r) != 2))
    error("mlx sweep requires a matrix and margin 1 or 2");
  int margin = asInteger(margin_r);
  if (!other && TYPEOF(v) != REALSXP) error("invalid mlx sweep vector");
  size_t len = other ? mlx_array_size(raw) : (size_t)XLENGTH(v);
  if (len != 1 && len != (size_t)mlx_array_dim(a, margin - 1))
    error("mlx sweep vector length must match the margin");
  if (other && mlx_array_ndim(raw) == 2 &&
      mlx_array_dim(raw, 0) != 1 && mlx_array_dim(raw, 1) != 1)
    error("mlx sweep statistics must be a vector");
  const char *name = CHAR(asChar(op));
  if (XLENGTH(op) != 1 || !name[0] || name[1] || !strchr("+-*/", name[0]))
    error("unsupported broadcast ewise op: %s", name);

  amatrix_mlx_install_error_handler();
  /* Unmasked keyed vectors, including device reductions, stay on device. */
  SEXP stats = PROTECT(!other ? v : left == R_NilValue && right == R_NilValue
                       ? R_NilValue : result_to_matrix(raw, right));
  SEXP map = PROTECT(sweep_map(a, left, stats, margin, name[0]));
  int shape[2] = {1, 1};
  shape[margin - 1] = (int)len;
  float *buf = NULL;
  if (!other) {
    buf = (float *)R_alloc(len, sizeof(float));
    const double *dbl = REAL(v);
    for (size_t i = 0; i < len; ++i) buf[i] = (float)dbl[i];
  }

  mlx_stream stream;
  if (!amatrix_mlx_gpu_stream_ok(&stream)) error("mlx GPU stream is unavailable");
  mlx_array vector = mlx_array_new(), out = mlx_array_new();
  int err = 0;
  if (other) err = mlx_reshape(&vector, raw, shape, 2, stream);
  else vector = mlx_array_new_data(buf, shape, 2, MLX_FLOAT32);
  if (!err && vector.ctx) {
    switch (name[0]) {
      case '+': err = mlx_add(&out, a, vector, stream); break;
      case '-': err = mlx_subtract(&out, a, vector, stream); break;
      case '*': err = mlx_multiply(&out, a, vector, stream); break;
      case '/': err = mlx_divide(&out, a, vector, stream); break;
    }
  } else err = 1;
  amatrix_mlx_free_array_if_needed(vector);
  /* Evaluate before replacing an input key. A failed write leaves both
   * original operands and their maps alive. */
  if (!err) err = mlx_array_eval(out);
  mlx_stream_free(stream);
  if (err) {
    amatrix_mlx_free_array_if_needed(out);
    error("mlx broadcast ewise failed for op '%s'", name);
  }
  store_mapped(out_key, out, map);
  SEXP result = defer ? R_NilValue : result_to_matrix(out, map);
  UNPROTECT(4);
  return result;
}
#endif

SEXP amatrix_mlx_broadcast_ewise_resident_bridge(SEXP lhs_key, SEXP v, SEXP margin, SEXP op, SEXP out_key, SEXP defer) {
#ifdef HAVE_MLXC
  return amatrix_mlx_broadcast_ewise_resident_real(lhs_key, v, margin, op, out_key, asLogical(defer) == TRUE);
#else
  error("mlx broadcast_ewise_resident requires mlx-c");
  return R_NilValue;
#endif
}

/* The caller owns a private input key. Queue both normalizations, preserving
 * reduced dimensions for broadcasting, and synchronize once per batch. */
SEXP amatrix_mlx_sinkhorn_steps_bridge(SEXP key, SEXP count, SEXP floor_r) {
#ifdef HAVE_MLXC
  int steps = asInteger(count);
  double eps = asReal(floor_r);
  if (steps < 1 || steps > 32 || !R_FINITE(eps) || eps < FLT_MIN || eps > FLT_MAX)
    error("invalid mlx sinkhorn controls");
  mlx_array src = amatrix_mlx_array_from_resident_key(key);
  if (mlx_array_ndim(src) != 2 || mlx_array_dim(src, 0) < 1 ||
      mlx_array_dim(src, 0) != mlx_array_dim(src, 1))
    error("mlx sinkhorn requires a non-empty square matrix");

  amatrix_mlx_install_error_handler();
  mlx_stream stream;
  if (!amatrix_mlx_gpu_stream_ok(&stream))
    error("mlx GPU stream is unavailable");

  mlx_array floor_val = mlx_array_new_float32((float)eps);
  mlx_array work = mlx_array_new();
  int failed = mlx_array_set(&work, src);
  for (int phase = 0; !failed && phase < 2 * steps; ++phase) {
    mlx_array sum = mlx_array_new(), denom = mlx_array_new(), next = mlx_array_new();
    failed = mlx_sum_axis(&sum, work, 1 - phase % 2, true, stream) ||
             mlx_maximum(&denom, sum, floor_val, stream) ||
             mlx_divide(&next, work, denom, stream);
    amatrix_mlx_free_array_if_needed(sum);
    amatrix_mlx_free_array_if_needed(denom);
    amatrix_mlx_free_array_if_needed(work);
    work = next;
  }
  if (!failed) failed = mlx_array_eval(work);
  amatrix_mlx_free_array_if_needed(floor_val);
  mlx_stream_free(stream);
  if (failed) {
    amatrix_mlx_free_array_if_needed(work);
    error("mlx sinkhorn normalization failed");
  }
  amatrix_mlx_registry_reserve(CHAR(asChar(key)))->array = work;
  return ScalarLogical(TRUE);
#else
  error("mlx sinkhorn requires mlx-c");
  return R_NilValue;
#endif
}

/* ── Key-chain helpers for sinkhorn (stay on device) ──────────────────── */

SEXP amatrix_mlx_last_axis_gpu_bridge(void) {
#ifdef HAVE_MLXC
  return ScalarLogical(last_axis_gpu < 0 ? NA_LOGICAL : last_axis_gpu);
#else
  return ScalarLogical(NA_LOGICAL);
#endif
}

SEXP amatrix_mlx_sum_axis_resident_bridge(SEXP key, SEXP axis, SEXP remove) {
#ifdef HAVE_MLXC
  return amatrix_mlx_sum_axis_real(key, axis, true, remove, R_NilValue);
#else
  error("mlx resident reduction requires mlx-c");
  return R_NilValue;
#endif
}

/* Return NULL when the regular driver should handle the request. A
 * concurrent release must never turn an old key into a host read. */
SEXP amatrix_mlx_shared_margin_bridge(SEXP key, SEXP kind, SEXP remove, SEXP empty,
                                       SEXP matrix_na) {
#ifdef HAVE_MLXC
  int k = asInteger(kind), omit = asLogical(remove);
  double none = asReal(empty);
  if (k < 0 || k > 3 || omit == NA_LOGICAL || TYPEOF(key) != STRSXP ||
      XLENGTH(key) != 1 || STRING_ELT(key, 0) == NA_STRING) return R_NilValue;
  amatrix_mlx_resident_entry *entry = amatrix_mlx_registry_find(CHAR(STRING_ELT(key, 0)));
  if (!entry || !entry->in_use || !entry->array.ctx) return R_NilValue;
  mlx_array x = entry->array;
  if (mlx_array_ndim(x) != 2 || mlx_array_dtype(x) != MLX_FLOAT32 ||
      !mlx_array_size(x)) return R_NilValue;
  amatrix_mlx_install_error_handler();
  bool installed = asLogical(matrix_na) == TRUE;
  if (!installed && mlx_array_size(x) > 1048576) return R_NilValue;
  int axis = 1 - (k & 1);
  SEXP result = amatrix_mlx_shared_axis(x, axis, omit, k >= 2, none, installed, 1048576);
  if (result != R_NilValue || !installed || mlx_array_size(x) <= 1048576) return result;
  return amatrix_mlx_gpu_axis(x, axis, omit, k >= 2, none);
#else
  return R_NilValue;
#endif
}

/* Share the mask between the sum and count. Only the two short vectors
 * are read on the host. Divide in double precision, using the installed
 * Matrix convention for a mean with no observations. */
SEXP amatrix_mlx_mean_omit_resident_bridge(SEXP key, SEXP axis, SEXP empty) {
#ifdef HAVE_MLXC
  int dim = asInteger(axis);
  if (dim != 0 && dim != 1) error("invalid mlx reduction axis");
  double none = asReal(empty);
  amatrix_mlx_install_error_handler();
  mlx_array x = amatrix_mlx_array_from_resident_key(key);
  if (mlx_array_ndim(x) != 2) error("mlx reduction requires a matrix");
  SEXP ans = amatrix_mlx_gpu_axis(x, dim, true, true, none);
  if (ans == R_NilValue) error("mlx missing-value mean failed");
  return ans;
#else
  error("mlx resident reduction requires mlx-c");
  return R_NilValue;
#endif
}

SEXP amatrix_mlx_sum_axis_resident_key_bridge(SEXP x_key, SEXP axis,
                                              SEXP out_key, SEXP remove) {
#ifdef HAVE_MLXC
  if (TYPEOF(out_key) != STRSXP || XLENGTH(out_key) != 1 ||
      STRING_ELT(out_key, 0) == NA_STRING || !CHAR(STRING_ELT(out_key, 0))[0])
    error("invalid mlx reduction output key");
  return amatrix_mlx_sum_axis_real(x_key, axis, true, remove, out_key);
#else
  error("mlx sum_axis_resident_key requires mlx-c");
  return R_NilValue;
#endif
}

SEXP amatrix_mlx_broadcast_ewise_resident_inplace_key_bridge(
    SEXP lhs_key, SEXP v_key, SEXP margin_r, SEXP op) {
#ifdef HAVE_MLXC
  return amatrix_mlx_broadcast_ewise_resident_real(lhs_key, v_key, margin_r, op, lhs_key, true);
#else
  error("mlx broadcast_ewise_resident_inplace_key requires mlx-c");
  return R_NilValue;
#endif
}

#ifdef HAVE_MLXC
static SEXP amatrix_mlx_argreduce_real(SEXP lhs_key, SEXP axis_r, SEXP is_max_r) {
  mlx_stream stream;
  mlx_array a = amatrix_mlx_array_from_resident_key(lhs_key);
  mlx_array out = mlx_array_new();
  int axis   = INTEGER(axis_r)[0];
  int is_max = LOGICAL(is_max_r)[0];

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  int err = is_max
    ? mlx_argmax_axis(&out, a, axis, false, stream)
    : mlx_argmin_axis(&out, a, axis, false, stream);

  if (err != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx argreduce failed (axis=%d, is_max=%d)", axis, is_max);
  }

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx argreduce synchronize failed");
  }

  if (mlx_array_eval(out) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx argreduce eval failed");
  }

  int len = mlx_array_dim(out, 0);
  const uint32_t* data = mlx_array_data_uint32(out);
  if (data == NULL) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(out);
    error("mlx argreduce: null data pointer (unexpected dtype?)");
  }

  SEXP result = PROTECT(allocVector(INTSXP, len));
  int* ires = INTEGER(result);
  for (int i = 0; i < len; i++) ires[i] = (int)data[i] + 1; /* 0-indexed → 1-indexed */

  amatrix_mlx_free_array_if_needed(out);
  mlx_stream_free(stream);
  UNPROTECT(1);
  return result;
}
#endif

SEXP amatrix_mlx_argreduce_bridge(SEXP lhs_key, SEXP axis, SEXP is_max) {
#ifdef HAVE_MLXC
  return amatrix_mlx_argreduce_real(lhs_key, axis, is_max);
#else
  error("mlx argreduce requires mlx-c");
  return R_NilValue;
#endif
}

#ifdef HAVE_MLXC
static SEXP amatrix_mlx_scatter_mean_real(SEXP lhs_key, SEXP labels_r, SEXP K_r) {
  /* Returns K×p group-sum matrix (R divides by counts to get means) */
  mlx_stream stream;
  mlx_array X = amatrix_mlx_array_from_resident_key(lhs_key);
  int n = mlx_array_dim(X, 0);
  int p = mlx_array_dim(X, 1);
  int K = INTEGER(K_r)[0];
  const int* labels = INTEGER(labels_r); /* 1-indexed, length n */

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  /* Build W_T (K×n) in row-major: W_T[k][i] = 1.0 if labels[i]-1 == k */
  size_t wt_size = (size_t)K * (size_t)n;
  float* wt_buf = (float*)R_alloc(wt_size, sizeof(float));
  memset(wt_buf, 0, wt_size * sizeof(float));
  for (int i = 0; i < n; i++) {
    int k = labels[i] - 1; /* 0-indexed */
    if (k >= 0 && k < K) wt_buf[(size_t)k * n + i] = 1.0f;
  }

  int wt_shape[2] = {K, n};
  mlx_array W_T = mlx_array_new_data(wt_buf, wt_shape, 2, MLX_FLOAT32);

  mlx_array result = mlx_array_new();
  if (mlx_matmul(&result, W_T, X, stream) != 0) {
    mlx_array_free(W_T);
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(result);
    error("mlx scatter_mean: matmul failed");
  }
  mlx_array_free(W_T);

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(result);
    error("mlx scatter_mean: synchronize failed");
  }

  SEXP out = amatrix_mlx_result_to_r_matrix(result);
  amatrix_mlx_free_array_if_needed(result);
  mlx_stream_free(stream);
  return out;
}
#endif

SEXP amatrix_mlx_scatter_mean_bridge(SEXP lhs_key, SEXP labels, SEXP K) {
#ifdef HAVE_MLXC
  return amatrix_mlx_scatter_mean_real(lhs_key, labels, K);
#else
  error("mlx scatter_mean requires mlx-c");
  return R_NilValue;
#endif
}

/* ── segment_sum / segment_mean (amatrix-ylo) ─────────────────────────────
 * These are first-class primitives.  They use the same K×n one-hot matmul
 * approach as scatter_mean (W_T @ X), but store the result as a
 * GPU-resident adgeMatrix under out_key and return ScalarLogical(1); the R
 * wrapper constructs a placeholder adgeMatrix from the known (K,p) dims.
 */

#ifdef HAVE_MLXC
/* shared inner op: one-hot matmul W_T (K×n) @ X (n×p) → result (K×p).
 * W_T[k,i] = 1.0 if labels[i]-1 == k, else 0.0.
 * Returns 0 on success, non-zero on failure. */
static int amatrix_mlx_do_segment_sum(
    mlx_array X, int n, int p, int K, const int* labels,
    mlx_array* result_out, mlx_stream stream) {
  size_t wt_size = (size_t)K * (size_t)n;
  float* wt_buf = (float*)R_alloc(wt_size, sizeof(float));
  memset(wt_buf, 0, wt_size * sizeof(float));
  for (int i = 0; i < n; i++) {
    int k = labels[i] - 1;
    if (k >= 0 && k < K) wt_buf[(size_t)k * n + i] = 1.0f;
  }
  int wt_shape[2] = {K, n};
  mlx_array W_T = mlx_array_new_data(wt_buf, wt_shape, 2, MLX_FLOAT32);
  int err = mlx_matmul(result_out, W_T, X, stream);
  mlx_array_free(W_T);
  return err;
}

static SEXP amatrix_mlx_segment_sum_real(SEXP x_key, SEXP labels_r, SEXP K_r, SEXP out_key) {
  mlx_stream stream;
  mlx_array X = amatrix_mlx_array_from_resident_key(x_key);
  int n = mlx_array_dim(X, 0);
  int p = mlx_array_dim(X, 1);
  int K = INTEGER(K_r)[0];
  const int* labels = INTEGER(labels_r);

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) error("mlx segment_sum: GPU stream unavailable");

  mlx_array result = mlx_array_new();
  if (amatrix_mlx_do_segment_sum(X, n, p, K, labels, &result, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(result);
    error("mlx segment_sum: scatter_add_axis failed");
  }
  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(result);
    error("mlx segment_sum: synchronize failed");
  }
  amatrix_mlx_resident_entry* entry = amatrix_mlx_registry_reserve(CHAR(asChar(out_key)));
  entry->array = result;
  SEXP r_out = amatrix_mlx_result_to_r_matrix(entry->array);
  mlx_stream_free(stream);
  return r_out;
}
#endif

SEXP amatrix_mlx_segment_sum_bridge(SEXP x_key, SEXP labels, SEXP K, SEXP out_key) {
#ifdef HAVE_MLXC
  return amatrix_mlx_segment_sum_real(x_key, labels, K, out_key);
#else
  error("mlx segment_sum requires mlx-c");
  return R_NilValue;
#endif
}

#ifdef HAVE_MLXC
static SEXP amatrix_mlx_segment_mean_real(SEXP x_key, SEXP labels_r, SEXP K_r, SEXP out_key) {
  mlx_stream stream;
  mlx_array X = amatrix_mlx_array_from_resident_key(x_key);
  int n = mlx_array_dim(X, 0);
  int p = mlx_array_dim(X, 1);
  int K = INTEGER(K_r)[0];
  const int* labels = INTEGER(labels_r);

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) error("mlx segment_mean: GPU stream unavailable");

  /* sums via one-hot matmul (lazy graph, no sync yet) */
  mlx_array sums = mlx_array_new();
  if (amatrix_mlx_do_segment_sum(X, n, p, K, labels, &sums, stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(sums);
    error("mlx segment_mean: segment sum (matmul) failed");
  }

  /* counts as float K×1, built CPU-side and uploaded (mlx_array_new_data copies) */
  float* cnt_buf = (float*)R_alloc(K, sizeof(float));
  memset(cnt_buf, 0, (size_t)K * sizeof(float));
  for (int i = 0; i < n; i++) {
    int k = labels[i] - 1;
    if (k >= 0 && k < K) cnt_buf[k] += 1.0f;
  }
  int cnt_shape[2] = {K, 1};
  mlx_array counts = mlx_array_new_data(cnt_buf, cnt_shape, 2, MLX_FLOAT32);

  /* divide sums by counts (K×p / K×1 broadcast); empty clusters → NaN (0/0) */
  mlx_array result = mlx_array_new();
  int err = mlx_divide(&result, sums, counts, stream);
  mlx_array_free(sums);
  mlx_array_free(counts);
  if (err != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(result);
    error("mlx segment_mean: divide failed");
  }

  /* single sync covers scatter_add + divide */
  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(result);
    error("mlx segment_mean: synchronize failed");
  }
  amatrix_mlx_resident_entry* entry = amatrix_mlx_registry_reserve(CHAR(asChar(out_key)));
  entry->array = result;
  SEXP r_out = amatrix_mlx_result_to_r_matrix(entry->array);
  mlx_stream_free(stream);
  return r_out;
}
#endif

SEXP amatrix_mlx_segment_mean_bridge(SEXP x_key, SEXP labels, SEXP K, SEXP out_key) {
#ifdef HAVE_MLXC
  return amatrix_mlx_segment_mean_real(x_key, labels, K, out_key);
#else
  error("mlx segment_mean requires mlx-c");
  return R_NilValue;
#endif
}

/* ── am_addmm (amatrix-uaj) ───────────────────────────────────────────────
 * alpha*(A@B) + beta*C  where A is resident, B and C are R matrices.
 * C = NULL is treated as a zeros matrix of shape {nrow(A), ncol(B)}.
 * Returns the materialized R matrix and stores result under out_key.
 */
#ifdef HAVE_MLXC
static SEXP amatrix_mlx_addmm_real(SEXP a_key, SEXP b_r, SEXP c_r,
                                    SEXP alpha_r, SEXP beta_r, SEXP out_key) {
  mlx_stream stream;
  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream))
    error("mlx addmm: GPU stream unavailable");

  mlx_array a = amatrix_mlx_array_from_resident_key(a_key);
  int m = mlx_array_dim(a, 0);

  mlx_array b = amatrix_mlx_matrix_from_r(b_r);
  int k = mlx_array_dim(b, 1);

  float alpha = (float)REAL(alpha_r)[0];
  float beta  = (float)REAL(beta_r)[0];

  /* c: zeros({m,k}) when C=NULL, else upload from R */
  mlx_array c;
  if (isNull(c_r)) {
    int c_shape[2] = {m, k};
    c = mlx_array_new();
    if (mlx_zeros(&c, c_shape, 2, MLX_FLOAT32, stream) != 0) {
      mlx_array_free(b);
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(c);
      error("mlx addmm: zeros failed");
    }
  } else {
    c = amatrix_mlx_matrix_from_r(c_r);
  }

  /* result = alpha*(a@b) + beta*c */
  mlx_array result = mlx_array_new();
  if (mlx_addmm(&result, c, a, b, alpha, beta, stream) != 0) {
    mlx_array_free(b);
    mlx_array_free(c);
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(result);
    error("mlx addmm failed");
  }
  mlx_array_free(b);
  mlx_array_free(c);

  if (mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(result);
    error("mlx addmm: synchronize failed");
  }

  amatrix_mlx_resident_entry* entry = amatrix_mlx_registry_reserve(CHAR(asChar(out_key)));
  entry->array = result;
  SEXP r_out = amatrix_mlx_result_to_r_matrix(entry->array);
  mlx_stream_free(stream);
  return r_out;
}
#endif

SEXP amatrix_mlx_addmm_bridge(SEXP a_key, SEXP b_r, SEXP c_r,
                               SEXP alpha_r, SEXP beta_r, SEXP out_key) {
#ifdef HAVE_MLXC
  return amatrix_mlx_addmm_real(a_key, b_r, c_r, alpha_r, beta_r, out_key);
#else
  error("mlx addmm requires mlx-c");
  return R_NilValue;
#endif
}

SEXP amatrix_mlx_matmul_bridge(SEXP x, SEXP y) {
  if (!isReal(x) || !isMatrix(x)) {
    error("x must be a numeric matrix");
  }

  if (!isReal(y) || !isMatrix(y)) {
    error("y must be a numeric matrix");
  }

#ifdef HAVE_MLXC
  return amatrix_mlx_matmul_real(x, y);
#else

  SEXP x_dim = getAttrib(x, R_DimSymbol);
  SEXP y_dim = getAttrib(y, R_DimSymbol);

  int x_nrow = INTEGER(x_dim)[0];
  int x_ncol = INTEGER(x_dim)[1];
  int y_nrow = INTEGER(y_dim)[0];
  int y_ncol = INTEGER(y_dim)[1];

  if (x_ncol != y_nrow) {
    error("non-conformable arguments");
  }

  SEXP out = PROTECT(allocMatrix(REALSXP, x_nrow, y_ncol));
  double *x_ptr = REAL(x);
  double *y_ptr = REAL(y);
  double *out_ptr = REAL(out);

  for (int j = 0; j < y_ncol; ++j) {
    for (int i = 0; i < x_nrow; ++i) {
      double acc = 0.0;
      for (int k = 0; k < x_ncol; ++k) {
        acc += x_ptr[i + x_nrow * k] * y_ptr[k + y_nrow * j];
      }
      out_ptr[i + x_nrow * j] = acc;
    }
  }

  UNPROTECT(1);
  return out;
#endif
}

SEXP amatrix_mlx_crossprod_bridge(SEXP x, SEXP y) {
  if (!isReal(x) || !isMatrix(x)) {
    error("x must be a numeric matrix");
  }

  int has_y = !isNull(y);
  if (has_y && (!isReal(y) || !isMatrix(y))) {
    error("y must be NULL or a numeric matrix");
  }

#ifdef HAVE_MLXC
  return amatrix_mlx_crossprod_real(x, y);
#else

  SEXP x_dim = getAttrib(x, R_DimSymbol);
  int x_nrow = INTEGER(x_dim)[0];
  int x_ncol = INTEGER(x_dim)[1];

  int y_nrow = x_nrow;
  int y_ncol = x_ncol;
  SEXP y_dim = R_NilValue;

  if (has_y) {
    y_dim = getAttrib(y, R_DimSymbol);
    y_nrow = INTEGER(y_dim)[0];
    y_ncol = INTEGER(y_dim)[1];

    if (x_nrow != y_nrow) {
      error("non-conformable arguments");
    }
  }

  SEXP out = PROTECT(allocMatrix(REALSXP, x_ncol, y_ncol));
  double *x_ptr = REAL(x);
  double *y_ptr = has_y ? REAL(y) : REAL(x);
  double *out_ptr = REAL(out);

  for (int j = 0; j < y_ncol; ++j) {
    for (int i = 0; i < x_ncol; ++i) {
      double acc = 0.0;
      for (int k = 0; k < x_nrow; ++k) {
        acc += x_ptr[k + x_nrow * i] * y_ptr[k + y_nrow * j];
      }
      out_ptr[i + x_ncol * j] = acc;
    }
  }

  UNPROTECT(1);
  return out;
#endif
}

SEXP amatrix_mlx_tcrossprod_bridge(SEXP x, SEXP y) {
  if (!isReal(x) || !isMatrix(x)) {
    error("x must be a numeric matrix");
  }

  int has_y = !isNull(y);
  if (has_y && (!isReal(y) || !isMatrix(y))) {
    error("y must be NULL or a numeric matrix");
  }

#ifdef HAVE_MLXC
  return amatrix_mlx_tcrossprod_real(x, y);
#else

  SEXP x_dim = getAttrib(x, R_DimSymbol);
  int x_nrow = INTEGER(x_dim)[0];
  int x_ncol = INTEGER(x_dim)[1];

  int y_nrow = x_nrow;
  int y_ncol = x_ncol;
  SEXP y_dim = R_NilValue;

  if (has_y) {
    y_dim = getAttrib(y, R_DimSymbol);
    y_nrow = INTEGER(y_dim)[0];
    y_ncol = INTEGER(y_dim)[1];

    if (x_ncol != y_ncol) {
      error("non-conformable arguments");
    }
  }

  SEXP out = PROTECT(allocMatrix(REALSXP, x_nrow, y_nrow));
  double *x_ptr = REAL(x);
  double *y_ptr = has_y ? REAL(y) : REAL(x);
  double *out_ptr = REAL(out);

  for (int j = 0; j < y_nrow; ++j) {
    for (int i = 0; i < x_nrow; ++i) {
      double acc = 0.0;
      for (int k = 0; k < x_ncol; ++k) {
        acc += x_ptr[i + x_nrow * k] * y_ptr[j + y_nrow * k];
      }
      out_ptr[i + x_nrow * j] = acc;
    }
  }

  UNPROTECT(1);
  return out;
#endif
}

SEXP amatrix_mlx_solve_triangular_bridge(SEXP a, SEXP b, SEXP upper) {
  if (!isReal(a) || !isMatrix(a)) {
    error("a must be a numeric matrix");
  }

  if (!isReal(b) || !isMatrix(b)) {
    error("b must be a numeric matrix");
  }

#ifdef HAVE_MLXC
  int n = nrows(a);
  if (n < 1 || ncols(a) != n || nrows(b) != n || ncols(b) < 1)
    error("non-conformable triangular system");
  /* MLX can throw asynchronously on singular inversion. Reject diagonals
   * that would overflow, underflow or flush to zero in device precision. */
  const double *data = (const double *)DATAPTR_RO(a);
  for (int i = 0; i < n; ++i) {
    double d = fabs(data[((size_t)n + 1) * i]);
    if (!(d >= FLT_MIN && d <= FLT_MAX))
      error("unsafe diagonal in MLX triangular solve");
  }
  return amatrix_mlx_solve_triangular_real(a, b, upper);
#else
  error("mlx solve_triangular bridge requires mlx-c");
#endif
}

SEXP amatrix_mlx_ewise_bridge(SEXP lhs, SEXP rhs, SEXP op) {
  if ((!isReal(lhs) && !isInteger(lhs)) || (!isMatrix(lhs) && XLENGTH(lhs) != 1)) {
    error("lhs must be a numeric matrix or scalar");
  }

  if (!isNull(rhs) && ((!isReal(rhs) && !isInteger(rhs)) || (!isMatrix(rhs) && XLENGTH(rhs) != 1))) {
    error("rhs must be NULL, a numeric matrix, or a scalar");
  }

  if (!isString(op) || XLENGTH(op) != 1) {
    error("op must be a single string");
  }

#ifdef HAVE_MLXC
  return amatrix_mlx_ewise_real(lhs, rhs, op);
#else
  error("mlx ewise bridge requires mlx-c");
#endif
}

SEXP amatrix_mlx_sum_axis_bridge(SEXP x, SEXP axis, SEXP remove) {
  if (!isReal(x) || !isMatrix(x)) {
    error("x must be a numeric matrix");
  }

  if (!isInteger(axis) || XLENGTH(axis) != 1) {
    error("axis must be a single integer");
  }

#ifdef HAVE_MLXC
  return amatrix_mlx_sum_axis_real(x, axis, false, remove, R_NilValue);
#else
  error("mlx sum bridge requires mlx-c");
#endif
}

SEXP amatrix_mlx_qr_bridge(SEXP x, SEXP q_key) {
  if (!isReal(x) || !isMatrix(x)) {
    error("x must be a numeric matrix");
  }

  if (!isString(q_key) || XLENGTH(q_key) != 1) {
    error("q_key must be a single string");
  }

#ifdef HAVE_MLXC
  return amatrix_mlx_qr_real(x, q_key);
#else
  error("mlx qr bridge requires mlx-c");
#endif
}

SEXP amatrix_mlx_qr_Q_resident_bridge(SEXP x_key, SEXP q_out_key) {
  if (!isString(x_key) || XLENGTH(x_key) != 1) {
    error("x_key must be a single string");
  }
  if (!isString(q_out_key) || XLENGTH(q_out_key) != 1) {
    error("q_out_key must be a single string");
  }
#ifdef HAVE_MLXC
  return amatrix_mlx_qr_Q_resident_real(x_key, q_out_key);
#else
  error("mlx qr Q resident bridge requires mlx-c");
#endif
}

SEXP amatrix_mlx_qr_qty_key_bridge(SEXP q_key, SEXP y) {
  if (!isString(q_key) || XLENGTH(q_key) != 1) {
    error("q_key must be a single string");
  }
  if (!isReal(y) || !isMatrix(y)) {
    error("y must be a numeric matrix");
  }
#ifdef HAVE_MLXC
  return amatrix_mlx_qr_qty_key_real(q_key, y);
#else
  error("mlx qr qty key bridge requires mlx-c");
#endif
}

SEXP amatrix_mlx_qr_qy_key_bridge(SEXP q_key, SEXP y) {
  if (!isString(q_key) || XLENGTH(q_key) != 1) {
    error("q_key must be a single string");
  }
  if (!isReal(y) || !isMatrix(y)) {
    error("y must be a numeric matrix");
  }
#ifdef HAVE_MLXC
  return amatrix_mlx_qr_qy_key_real(q_key, y);
#else
  error("mlx qr qy key bridge requires mlx-c");
#endif
}

SEXP amatrix_mlx_qr_coef_key_bridge(SEXP q_key, SEXP r, SEXP y) {
  if (!isString(q_key) || XLENGTH(q_key) != 1) {
    error("q_key must be a single string");
  }
  if (!isReal(r) || !isMatrix(r)) {
    error("r must be a numeric matrix");
  }
  if (!isReal(y) || !isMatrix(y)) {
    error("y must be a numeric matrix");
  }
#ifdef HAVE_MLXC
  return amatrix_mlx_qr_coef_key_real(q_key, r, y);
#else
  error("mlx qr coef key bridge requires mlx-c");
#endif
}

SEXP amatrix_mlx_tsqr_coef_key_bridge(SEXP q_keys, SEXP block_rows, SEXP top_q_key, SEXP r, SEXP y) {
  if (!isString(q_keys)) {
    error("q_keys must be a character vector");
  }
  if (!isInteger(block_rows) || XLENGTH(block_rows) != XLENGTH(q_keys)) {
    error("block_rows must be an integer vector matching q_keys");
  }
  if (!isString(top_q_key) || XLENGTH(top_q_key) != 1) {
    error("top_q_key must be a single string");
  }
  if (!isReal(r) || !isMatrix(r)) {
    error("r must be a numeric matrix");
  }
  if (!isReal(y) || !isMatrix(y)) {
    error("y must be a numeric matrix");
  }

#ifdef HAVE_MLXC
  return amatrix_mlx_tsqr_coef_key_real(q_keys, block_rows, top_q_key, r, y);
#else
  error("mlx tsqr coef key bridge requires mlx-c");
#endif
}

SEXP amatrix_mlx_tsqr_coef_resident_bridge(SEXP q_keys, SEXP block_rows, SEXP top_q_key, SEXP top_r_key, SEXP y) {
  if (!isString(q_keys)) {
    error("q_keys must be a character vector");
  }
  if (!isInteger(block_rows) || XLENGTH(block_rows) != XLENGTH(q_keys)) {
    error("block_rows must be an integer vector matching q_keys");
  }
  if (!isString(top_q_key) || XLENGTH(top_q_key) != 1) {
    error("top_q_key must be a single string");
  }
  if (!isString(top_r_key) || XLENGTH(top_r_key) != 1) {
    error("top_r_key must be a single string");
  }
  if (!isReal(y) || !isMatrix(y)) {
    error("y must be a numeric matrix");
  }

#ifdef HAVE_MLXC
  {
    const int nblocks = (int) XLENGTH(q_keys);
    SEXP y_dim = getAttrib(y, R_DimSymbol);
    const double* y_data = REAL(y);
    const int nrow = INTEGER(y_dim)[0];
    const int nrhs = INTEGER(y_dim)[1];
    mlx_array rr_ref = amatrix_mlx_array_from_resident_key(top_r_key);
    const int* r_shape = mlx_array_shape(rr_ref);
    const int p = r_shape[1];
    const int head_nrow = nblocks * p;
    mlx_stream stream = {0};
    mlx_stream cpu_stream = {0};
    bool used_gpu = false;
    float* block_buf = NULL;
    float* head_buf = NULL;
    mlx_array q_top = mlx_array_new();
    mlx_array qt = mlx_array_new();
    mlx_array ay = mlx_array_new();
    mlx_array qty = mlx_array_new();
    mlx_array coef = mlx_array_new();
    SEXP result = R_NilValue;

    amatrix_mlx_install_error_handler();
    cpu_stream = amatrix_mlx_cpu_stream();
    if (amatrix_mlx_gpu_stream_ok(&stream)) {
      used_gpu = true;
    } else {
      stream = cpu_stream;
    }

    block_buf = (float*) R_alloc((size_t)nrow * (size_t)nrhs, sizeof(float));
    head_buf = (float*) R_alloc((size_t)head_nrow * (size_t)nrhs, sizeof(float));

    for (int block_idx = 0, row_start = 0; block_idx < nblocks; ++block_idx) {
      const int block_nrow = INTEGER(block_rows)[block_idx];
      const int block_shape[2] = {block_nrow, nrhs};
      mlx_array q_block = mlx_array_new();
      mlx_array q_block_t = mlx_array_new();
      mlx_array y_block = mlx_array_new();
      mlx_array qty_block = mlx_array_new();
      const float* qty_data = NULL;

      q_block = amatrix_mlx_array_from_resident_key(STRING_ELT(q_keys, block_idx));
      copy_r_block_to_row_major_float(block_buf, y_data, nrow, nrhs, row_start, block_nrow);
      y_block = mlx_array_new_data(block_buf, block_shape, 2, MLX_FLOAT32);

      if (mlx_transpose(&q_block_t, q_block, stream) != 0) {
        mlx_stream_free(stream);
        if (used_gpu && cpu_stream.ctx != NULL) {
          mlx_stream_free(cpu_stream);
        }
        amatrix_mlx_free_array_if_needed(q_block_t);
        amatrix_mlx_free_array_if_needed(y_block);
        amatrix_mlx_free_array_if_needed(qty_block);
        amatrix_mlx_free_array_if_needed(qt);
        amatrix_mlx_free_array_if_needed(ay);
        amatrix_mlx_free_array_if_needed(qty);
        amatrix_mlx_free_array_if_needed(coef);
        error("mlx tsqr coef local transpose failed");
      }

      if (mlx_matmul(&qty_block, q_block_t, y_block, stream) != 0) {
        mlx_stream_free(stream);
        if (used_gpu && cpu_stream.ctx != NULL) {
          mlx_stream_free(cpu_stream);
        }
        amatrix_mlx_free_array_if_needed(q_block_t);
        amatrix_mlx_free_array_if_needed(y_block);
        amatrix_mlx_free_array_if_needed(qty_block);
        amatrix_mlx_free_array_if_needed(qt);
        amatrix_mlx_free_array_if_needed(ay);
        amatrix_mlx_free_array_if_needed(qty);
        amatrix_mlx_free_array_if_needed(coef);
        error("mlx tsqr coef local qty failed");
      }

      if (mlx_array_eval(qty_block) != 0) {
        mlx_stream_free(stream);
        if (used_gpu && cpu_stream.ctx != NULL) {
          mlx_stream_free(cpu_stream);
        }
        amatrix_mlx_free_array_if_needed(q_block_t);
        amatrix_mlx_free_array_if_needed(y_block);
        amatrix_mlx_free_array_if_needed(qty_block);
        amatrix_mlx_free_array_if_needed(qt);
        amatrix_mlx_free_array_if_needed(ay);
        amatrix_mlx_free_array_if_needed(qty);
        amatrix_mlx_free_array_if_needed(coef);
        error("mlx tsqr coef local eval failed");
      }

      qty_data = mlx_array_data_float32(qty_block);
      if (qty_data == NULL) {
        mlx_stream_free(stream);
        if (used_gpu && cpu_stream.ctx != NULL) {
          mlx_stream_free(cpu_stream);
        }
        amatrix_mlx_free_array_if_needed(q_block_t);
        amatrix_mlx_free_array_if_needed(y_block);
        amatrix_mlx_free_array_if_needed(qty_block);
        amatrix_mlx_free_array_if_needed(qt);
        amatrix_mlx_free_array_if_needed(ay);
        amatrix_mlx_free_array_if_needed(qty);
        amatrix_mlx_free_array_if_needed(coef);
        error("mlx tsqr coef local data is unavailable");
      }

      memcpy(
        head_buf + ((size_t)block_idx * (size_t)p * (size_t)nrhs),
        qty_data,
        (size_t)p * (size_t)nrhs * sizeof(float)
      );

      amatrix_mlx_free_array_if_needed(q_block_t);
      amatrix_mlx_free_array_if_needed(y_block);
      amatrix_mlx_free_array_if_needed(qty_block);
      row_start += block_nrow;
    }

    q_top = amatrix_mlx_array_from_resident_key(top_q_key);
    {
      const int head_shape[2] = {head_nrow, nrhs};
      ay = mlx_array_new_data(head_buf, head_shape, 2, MLX_FLOAT32);
    }

    if (mlx_transpose(&qt, q_top, stream) != 0) {
      mlx_stream_free(stream);
      if (used_gpu && cpu_stream.ctx != NULL) {
        mlx_stream_free(cpu_stream);
      }
      amatrix_mlx_free_array_if_needed(qt);
      amatrix_mlx_free_array_if_needed(ay);
      amatrix_mlx_free_array_if_needed(qty);
      amatrix_mlx_free_array_if_needed(coef);
      error("mlx tsqr coef top transpose failed");
    }

    if (mlx_matmul(&qty, qt, ay, stream) != 0) {
      mlx_stream_free(stream);
      if (used_gpu && cpu_stream.ctx != NULL) {
        mlx_stream_free(cpu_stream);
      }
      amatrix_mlx_free_array_if_needed(qt);
      amatrix_mlx_free_array_if_needed(ay);
      amatrix_mlx_free_array_if_needed(qty);
      amatrix_mlx_free_array_if_needed(coef);
      error("mlx tsqr coef top qty failed");
    }

    if (mlx_linalg_solve_triangular(&coef, rr_ref, qty, true, stream) != 0) {
      if (used_gpu) {
        mlx_stream_free(stream);
        stream = cpu_stream;
        coef = mlx_array_new();
        if (mlx_linalg_solve_triangular(&coef, rr_ref, qty, true, stream) != 0) {
          mlx_stream_free(stream);
          amatrix_mlx_free_array_if_needed(qt);
          amatrix_mlx_free_array_if_needed(ay);
          amatrix_mlx_free_array_if_needed(qty);
          amatrix_mlx_free_array_if_needed(coef);
          error("mlx tsqr coef solve failed");
        }
        used_gpu = false;
      } else {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(qt);
        amatrix_mlx_free_array_if_needed(ay);
        amatrix_mlx_free_array_if_needed(qty);
        amatrix_mlx_free_array_if_needed(coef);
        error("mlx tsqr coef solve failed");
      }
    }

    if (mlx_synchronize(stream) != 0) {
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(qt);
      amatrix_mlx_free_array_if_needed(ay);
      amatrix_mlx_free_array_if_needed(qty);
      amatrix_mlx_free_array_if_needed(coef);
      error("mlx tsqr coef synchronize failed");
    }

    result = amatrix_mlx_result_to_r_matrix(coef);

    mlx_stream_free(stream);
    if (used_gpu && cpu_stream.ctx != NULL) {
      mlx_stream_free(cpu_stream);
    }
    amatrix_mlx_free_array_if_needed(qt);
    amatrix_mlx_free_array_if_needed(ay);
    amatrix_mlx_free_array_if_needed(qty);
    amatrix_mlx_free_array_if_needed(coef);
    return result;
  }
#else
  error("mlx tsqr coef resident bridge requires mlx-c");
#endif
}

SEXP amatrix_mlx_tsqr_build_bridge(SEXP x, SEXP block_rows, SEXP q_keys, SEXP top_q_key, SEXP top_r_key, SEXP r_stack_key) {
  if (!isReal(x) || !isMatrix(x)) {
    error("x must be a numeric matrix");
  }
  if (!isInteger(block_rows) || XLENGTH(block_rows) != 1) {
    error("block_rows must be a single integer");
  }
  if (INTEGER(block_rows)[0] < 1) {
    error("block_rows must be positive");
  }
  if (!isString(q_keys)) {
    error("q_keys must be a character vector");
  }
  if (!isString(top_q_key) || XLENGTH(top_q_key) != 1) {
    error("top_q_key must be a single string");
  }
  if (!isString(top_r_key) || XLENGTH(top_r_key) != 1) {
    error("top_r_key must be a single string");
  }
  if (!isString(r_stack_key) || XLENGTH(r_stack_key) != 1) {
    error("r_stack_key must be a single string");
  }

  {
    SEXP dim = getAttrib(x, R_DimSymbol);
    const int nrow = INTEGER(dim)[0];
    const int ncol = INTEGER(dim)[1];
    const int block_rows_val = INTEGER(block_rows)[0];
    const int nblocks = (nrow + block_rows_val - 1) / block_rows_val;
    if ((int) XLENGTH(q_keys) != nblocks) {
      error("q_keys length must match the TSQR block count");
    }
    if (ncol < 1) {
      error("x must have at least one column");
    }
  }

#ifdef HAVE_MLXC
  return amatrix_mlx_tsqr_build_real(x, block_rows, q_keys, top_q_key, top_r_key, r_stack_key);
#else
  error("mlx tsqr build bridge requires mlx-c");
#endif
}

/* -----------------------------------------------------------------------
 * GPU-native randomized SVD (Halko, Martinsson, Tropp 2011)
 *
 * All QR, matmul, and SVD ops stay on device. Single mlx_eval at the end.
 * Signature: am_rsvd_bridge(A, k, n_oversamples, n_iter)
 * Returns:   list(u = m×k, d = k, v = n×k)
 * ----------------------------------------------------------------------- */

#ifdef HAVE_MLXC

/* cholesky_qr: orthonormalize columns of Y [rows × p] with minimal CPU.
 *
 * Algorithm:
 *   GPU: C = Y^T @ Y  [p,p]        — GPU GEMM, tiny output
 *   CPU: L = chol(C)  [p,p]        — O(p³), p≤60 → ~50 µs vs 10+ ms for HH-QR
 *   CPU: compute inv(L^T)          — back-substitution, O(p³)
 *   GPU: Q = Y @ inv(L^T) [rows,p] — GPU GEMM
 *
 * Falls back to Householder QR if Cholesky fails (near-rank-deficient Y).
 * Returns an array with null ctx on error. Caller owns Y; returned Q is a
 * fresh array the caller must free.
 */
static mlx_array amatrix_mlx_cholesky_qr(
    mlx_array Y, int rows, int p,
    mlx_stream gpu_stream, mlx_stream cpu_stream)
{
  mlx_array Yt  = mlx_array_new();
  mlx_array YtY = mlx_array_new();
  mlx_array L   = mlx_array_new();
  mlx_array Q   = mlx_array_new();
  mlx_array Rf  = mlx_array_new();  /* fallback QR R */
  (void)rows;  /* used by caller for clarity; not needed inside */

  /* 1. Yt = Y^T  [p, rows] — lazy transpose */
  if (mlx_transpose(&Yt, Y, gpu_stream) != 0) goto fallback;

  /* 2. YtY = Yt @ Y  [p,p] — GPU GEMM, tiny output */
  if (mlx_matmul(&YtY, Yt, Y, gpu_stream) != 0) {
    amatrix_mlx_free_array_if_needed(Yt);
    goto fallback;
  }
  amatrix_mlx_free_array_if_needed(Yt);

  /* 3. Force YtY to host (p×p, tiny) */
  if (mlx_array_eval(YtY) != 0) {
    amatrix_mlx_free_array_if_needed(YtY);
    goto fallback;
  }

  /* 4. L = chol(YtY, lower) on CPU — O(p³), trivial for p≤60 */
  if (mlx_linalg_cholesky(&L, YtY, /*upper=*/false, cpu_stream) != 0) {
    amatrix_mlx_free_array_if_needed(YtY);
    amatrix_mlx_free_array_if_needed(L);
    goto fallback;
  }
  amatrix_mlx_free_array_if_needed(YtY);
  if (mlx_synchronize(cpu_stream) != 0) {
    amatrix_mlx_free_array_if_needed(L);
    goto fallback;
  }
  if (mlx_array_eval(L) != 0) {
    amatrix_mlx_free_array_if_needed(L);
    goto fallback;
  }

  /* 5. Build inv(L^T) on CPU via forward substitution.
   *    L is lower triangular, row-major: L[i,j] = l[i*p+j], j<=i.
   *    We want inv_LT = (L^{-1})^T so that Y @ inv_LT = Q where Y = Q @ L^T.
   *    Compute inv_L column-by-column (solving L @ x = e_j), then store
   *    the transpose as a [p,p] MLX array. */
  {
    const float *l = mlx_array_data_float32(L);
    int chol_ok = 1;

    float *inv_l  = (float *)R_alloc(p * p, sizeof(float));
    memset(inv_l, 0, p * p * sizeof(float));
    for (int j = 0; j < p && chol_ok; j++) {
      float diag = l[j * p + j];
      if (diag == 0.0f) { chol_ok = 0; break; }
      inv_l[j * p + j] = 1.0f / diag;
      for (int i = j + 1; i < p; i++) {
        float s = 0.0f;
        for (int kk = j; kk < i; kk++)
          s += l[i * p + kk] * inv_l[kk * p + j];
        inv_l[i * p + j] = -s / l[i * p + i];
      }
    }
    amatrix_mlx_free_array_if_needed(L);  /* done reading l */

    if (!chol_ok) goto fallback;

    /* Transpose inv_L → inv_L_T (upper triangular) */
    float *inv_lt = (float *)R_alloc(p * p, sizeof(float));
    for (int i = 0; i < p; i++)
      for (int j = 0; j < p; j++)
        inv_lt[i * p + j] = inv_l[j * p + i];

    /* 6. Create [p,p] device array and compute Q = Y @ inv_LT — GPU GEMM.
     *    Force eval immediately so the inv_lt stack buffer is no longer
     *    referenced after we return (R_alloc memory is recycled across calls). */
    int shape[2] = {p, p};
    mlx_array inv_LT = mlx_array_new_data(inv_lt, shape, 2, MLX_FLOAT32);
    if (mlx_matmul(&Q, Y, inv_LT, gpu_stream) != 0) {
      amatrix_mlx_free_array_if_needed(inv_LT);
      return mlx_array_new();
    }
    amatrix_mlx_free_array_if_needed(inv_LT);
    if (mlx_array_eval(Q) != 0) {
      amatrix_mlx_free_array_if_needed(Q);
      return mlx_array_new();
    }
    return Q;
  }

fallback:
  /* Near-rank-deficient Y: fall back to Householder QR on CPU stream */
  if (mlx_linalg_qr(&Q, &Rf, Y, cpu_stream) != 0)
    return mlx_array_new();
  amatrix_mlx_free_array_if_needed(Rf);
  if (mlx_synchronize(cpu_stream) != 0) {
    amatrix_mlx_free_array_if_needed(Q);
    return mlx_array_new();
  }
  return Q;
}
static SEXP amatrix_mlx_rsvd_real(SEXP x_r, SEXP k_r, SEXP n_oversamples_r, SEXP n_iter_r) {
  SEXP dim = getAttrib(x_r, R_DimSymbol);
  int m = INTEGER(dim)[0];
  int n = INTEGER(dim)[1];
  int k = asInteger(k_r);
  int n_oversamples = asInteger(n_oversamples_r);
  int n_iter = asInteger(n_iter_r);
  int p = k + n_oversamples;

  /* clamp p so we don't exceed matrix dimensions */
  if (p > m) p = m;
  if (p > n) p = n;
  if (k > p) k = p;

  /* all intermediate device arrays */
  mlx_array A       = mlx_array_new();
  mlx_array Omega   = mlx_array_new();
  mlx_array Y       = mlx_array_new();
  mlx_array Q       = mlx_array_new();
  mlx_array At      = mlx_array_new();
  mlx_array Z       = mlx_array_new();
  mlx_array Qt      = mlx_array_new();
  mlx_array B       = mlx_array_new();
  mlx_array U_B_k    = mlx_array_new();
  mlx_array S_k      = mlx_array_new();
  mlx_array U_out    = mlx_array_new();
  mlx_array V_out    = mlx_array_new();
  mlx_stream gpu_stream;
  mlx_stream cpu_stream;
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();

  if (!amatrix_mlx_gpu_stream_ok(&gpu_stream)) {
    error("rsvd: mlx GPU stream unavailable");
  }
  cpu_stream = amatrix_mlx_cpu_stream();
  if (cpu_stream.ctx == NULL) {
    mlx_stream_free(gpu_stream);
    error("rsvd: mlx CPU stream unavailable");
  }

  /* --- Step 1: upload A to device --- */
  A = amatrix_mlx_matrix_from_r(x_r);
  /* amatrix_mlx_matrix_from_r uses an R_alloc-backed staging buffer. Force the
   * upload now so later R_alloc calls in this routine cannot invalidate A. */
  if (mlx_array_eval(A) != 0) {
    mlx_stream_free(gpu_stream);
    mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(A);
    error("rsvd: eval A failed");
  }
  /* --- Step 2: Omega = randn(n, p) --- */
  {
    int shape[2] = {n, p};
    mlx_array no_key = mlx_array_new();  /* null ctx → default RNG key */
    if (mlx_random_normal(&Omega, shape, 2, MLX_FLOAT32, 0.0f, 1.0f, no_key, gpu_stream) != 0) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A);
      error("rsvd: mlx_random_normal failed");
    }
    /* no_key has null ctx — nothing to free */
  }

  /* --- Step 3: Y = A @ Omega  [m,n] @ [n,p] = [m,p] --- */
  if (mlx_matmul(&Y, A, Omega, gpu_stream) != 0) {
    mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Omega);
    error("rsvd: A @ Omega failed");
  }
  amatrix_mlx_free_array_if_needed(Omega);
  if (mlx_synchronize(gpu_stream) != 0) {
    mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Y);
    error("rsvd: sync after A @ Omega failed");
  }

  /* --- Step 4: Q = chol_qr(Y)  [m,p]
   *   Cholesky QR keeps heavy work on GPU: only a p×p chol runs on CPU.
   *   Fallback to Householder QR on near-rank-deficient Y. */
  Q = amatrix_mlx_cholesky_qr(Y, m, p, gpu_stream, cpu_stream);
  amatrix_mlx_free_array_if_needed(Y);
  if (Q.ctx == NULL) {
    mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(A);
    error("rsvd: initial cholesky_qr(Y) failed");
  }

  /* --- Precompute At = A^T [n,m] once — lazy view, reused across power
   *     iterations and in the final V = A^T @ U / sigma step. --- */
  if (mlx_transpose(&At, A, gpu_stream) != 0) {
    mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
    error("rsvd: precompute A^T failed");
  }

  /* --- Power iteration (subspace refinement) ---
   *   Each iteration: orth(A^T @ Q) → orth(A @ Q)
   *   QR replaced by Cholesky QR: GPU Y^T@Y + CPU p×p chol + GPU Y@inv(L^T).
   *   No explicit GPU sync between steps — mlx_array_eval inside cholesky_qr
   *   drives the dependency chain. */
  for (int iter = 0; iter < n_iter; ++iter) {

    /* Z = A^T @ Q  [n,m] @ [m,p] = [n,p] */
    if (mlx_matmul(&Z, At, Q, gpu_stream) != 0) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(At);
      amatrix_mlx_free_array_if_needed(Q);
      error("rsvd: A^T @ Q failed in power iter %d", iter);
    }

    amatrix_mlx_free_array_if_needed(Q);

    /* Q = chol_qr(Z)  [n,p] */

    Q = amatrix_mlx_cholesky_qr(Z, n, p, gpu_stream, cpu_stream);

    amatrix_mlx_free_array_if_needed(Z); Z = mlx_array_new();
    if (Q.ctx == NULL) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(At);
      error("rsvd: cholesky_qr(A^T Q) failed in iter %d", iter);
    }


    /* Z = A @ Q  [m,n] @ [n,p] = [m,p] */
    if (mlx_matmul(&Z, A, Q, gpu_stream) != 0) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(At);
      amatrix_mlx_free_array_if_needed(Q);
      error("rsvd: A @ Q failed in power iter %d", iter);
    }
    amatrix_mlx_free_array_if_needed(Q);

    /* Q = chol_qr(Z)  [m,p] */
    Q = amatrix_mlx_cholesky_qr(Z, m, p, gpu_stream, cpu_stream);
    amatrix_mlx_free_array_if_needed(Z); Z = mlx_array_new();
    if (Q.ctx == NULL) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(At);
      error("rsvd: cholesky_qr(A Q) failed in iter %d", iter);
    }
  }

  /* --- Step 5: B = Q^T @ A  [p,m] @ [m,n] = [p,n] --- */
  if (mlx_transpose(&Qt, Q, gpu_stream) != 0) {
    mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
    error("rsvd: transpose Q failed");
  }
  if (mlx_matmul(&B, Qt, A, gpu_stream) != 0) {
    mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
    amatrix_mlx_free_array_if_needed(Qt);
    error("rsvd: Q^T @ A failed");
  }
  amatrix_mlx_free_array_if_needed(Qt);
  if (mlx_synchronize(gpu_stream) != 0) {
    mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
    amatrix_mlx_free_array_if_needed(B);
    error("rsvd: sync after Q^T @ A failed");
  }

  /* --- Steps 6-7: eigh(B @ B^T) replaces SVD(B) ---
   * B=[p,n]; B@B^T=[p,p] tiny GEMM; eigh gives eigenvalues (ascending) +
   * eigenvectors as columns.  eigenvalue[j] = sigma[j]^2, eigenvec[:,j] = u_j.
   * Avoids computing the unused n×n Vt that mlx_linalg_svd always returns.
   *
   * V is computed as V = B^T @ U_B_k / S_k (NOT A^T @ U_out / S_k).
   * Using B^T directly guarantees V^T@V = I in float32 because both sides
   * of the identity V^T@V = inv(S)@U_B^T@BBt@U_B@inv(S) = I use the SAME
   * evaluated B matrix.  The alternative (A^T @ Q @ U_B / S) introduces
   * a second float32 matmul path that diverges from B due to rounding.
   */
  {
    mlx_array Bt_loc       = mlx_array_new();
    mlx_array BBt_loc      = mlx_array_new();
    mlx_array eig_vals     = mlx_array_new();
    mlx_array eig_vecs     = mlx_array_new();
    mlx_array V_unnorm_loc = mlx_array_new();

    /* Force eval of B — materialise before forming BBt. */
    if (mlx_array_eval(B) != 0) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
      amatrix_mlx_free_array_if_needed(B);
      error("rsvd: eval B failed");
    }

    /* Bt = B^T  [n,p] */
    if (mlx_transpose(&Bt_loc, B, gpu_stream) != 0) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
      amatrix_mlx_free_array_if_needed(B);
      error("rsvd: transpose B for BBt failed");
    }
    /* BBt = B @ Bt  [p,p] — tiny GEMM */
    if (mlx_matmul(&BBt_loc, B, Bt_loc, gpu_stream) != 0) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
      amatrix_mlx_free_array_if_needed(B); amatrix_mlx_free_array_if_needed(Bt_loc);
      error("rsvd: B @ B^T failed");
    }

    /* Force eval of BBt before calling eigh */
    if (mlx_array_eval(BBt_loc) != 0) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
      amatrix_mlx_free_array_if_needed(B); amatrix_mlx_free_array_if_needed(Bt_loc);
      amatrix_mlx_free_array_if_needed(BBt_loc);
      error("rsvd: eval BBt failed");
    }

    /* eigh(BBt) → eigenvalues [p] ascending, eigenvectors [p,p] */
    if (mlx_linalg_eigh(&eig_vals, &eig_vecs, BBt_loc, "L", cpu_stream) != 0) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
      amatrix_mlx_free_array_if_needed(B); amatrix_mlx_free_array_if_needed(Bt_loc);
      amatrix_mlx_free_array_if_needed(BBt_loc);
      error("rsvd: eigh(B @ B^T) failed");
    }
    amatrix_mlx_free_array_if_needed(BBt_loc); BBt_loc = mlx_array_new();

    if (mlx_array_eval(eig_vals) != 0 || mlx_array_eval(eig_vecs) != 0) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
      amatrix_mlx_free_array_if_needed(B); amatrix_mlx_free_array_if_needed(Bt_loc);
      amatrix_mlx_free_array_if_needed(eig_vals); amatrix_mlx_free_array_if_needed(eig_vecs);
      error("rsvd: eval eigh(B @ B^T) failed");
    }

    /* Read CPU data: eigenvalues [p] ascending, eigenvectors [p,p] col=eigvec */
    const float *ev   = mlx_array_data_float32(eig_vals);
    const float *evec = mlx_array_data_float32(eig_vecs);

    /* Build S_k [k] and U_B_k [p,k] from top-k eigens (reversed, descending) */
    {
      float *s_arr   = (float *)R_alloc(k, sizeof(float));
      float *ubk_arr = (float *)R_alloc(p * k, sizeof(float));
      for (int j = 0; j < k; j++) {
        /* Eigenvalues ascending; top-k at [p-k..p-1]. Reverse to descending. */
        float lambda = ev[p - 1 - j];
        float sigma  = (lambda > 0.0f) ? sqrtf(lambda) : 0.0f;
        s_arr[j] = sigma;
        /* U_B_k[:,j] = eig_vecs[:, p-1-j]  (row-major: evec[i*p + col]) */
        for (int i = 0; i < p; i++)
          ubk_arr[i * k + j] = evec[i * p + (p - 1 - j)];
      }
      int s_shape[1]   = {k};
      int ubk_shape[2] = {p, k};
      S_k   = mlx_array_new_data(s_arr,   s_shape,   1, MLX_FLOAT32);
      U_B_k = mlx_array_new_data(ubk_arr, ubk_shape, 2, MLX_FLOAT32);
      /* These arrays also wrap R_alloc-backed memory. Materialize them before
       * we leave this block so downstream lazy matmuls do not dereference a
       * recycled host buffer. */
      if (mlx_array_eval(S_k) != 0 || mlx_array_eval(U_B_k) != 0) {
        mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
        amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
        amatrix_mlx_free_array_if_needed(B); amatrix_mlx_free_array_if_needed(Bt_loc);
        amatrix_mlx_free_array_if_needed(eig_vals); amatrix_mlx_free_array_if_needed(eig_vecs);
        amatrix_mlx_free_array_if_needed(S_k); amatrix_mlx_free_array_if_needed(U_B_k);
        error("rsvd: eval eigensystem slices failed");
      }
    }
    amatrix_mlx_free_array_if_needed(eig_vals);
    amatrix_mlx_free_array_if_needed(eig_vecs);

    /* V_unnorm = B^T @ U_B_k  [n,k] — unscaled right singular vectors */
    if (mlx_matmul(&V_unnorm_loc, Bt_loc, U_B_k, gpu_stream) != 0) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
      amatrix_mlx_free_array_if_needed(B); amatrix_mlx_free_array_if_needed(Bt_loc);
      amatrix_mlx_free_array_if_needed(S_k); amatrix_mlx_free_array_if_needed(U_B_k);
      error("rsvd: B^T @ U_B_k (for V) failed");
    }
    amatrix_mlx_free_array_if_needed(Bt_loc); Bt_loc = mlx_array_new();
    amatrix_mlx_free_array_if_needed(B); B = mlx_array_new();

    /* V_out = chol_qr(V_unnorm)  [n,k] — orthogonalize stably.
     * Dividing by S_k would amplify eigh eigenvector errors by sigma_max/sigma_min
     * (up to ~45x for structured matrices).  chol_qr avoids any division by
     * small singular values: Gram = V_unnorm^T @ V_unnorm ≈ diag(S_k^2),
     * chol(Gram) = diag(S_k), Q = V_unnorm @ inv(diag(S_k)) = V_B  exactly. */
    V_out = amatrix_mlx_cholesky_qr(V_unnorm_loc, n, k, gpu_stream, cpu_stream);
    amatrix_mlx_free_array_if_needed(V_unnorm_loc);
    if (V_out.ctx == NULL) {
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
      amatrix_mlx_free_array_if_needed(S_k); amatrix_mlx_free_array_if_needed(U_B_k);
      error("rsvd: chol_qr(V_unnorm) failed");
    }
    /* V_out is already evaluated inside chol_qr */
  }

  /* --- Step 8: U_out = Q @ U_B_k  [m,p] @ [p,k] = [m,k] --- */
  if (mlx_matmul(&U_out, Q, U_B_k, gpu_stream) != 0) {
    mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(A); amatrix_mlx_free_array_if_needed(Q);
    amatrix_mlx_free_array_if_needed(U_B_k); amatrix_mlx_free_array_if_needed(S_k);
    error("rsvd: Q @ U_B_k failed");
  }
  /* Evaluate U_out before freeing Q and U_B_k — lazy graph holds refs to both */
  if (mlx_array_eval(U_out) != 0) {
    mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(Q); amatrix_mlx_free_array_if_needed(U_B_k);
    amatrix_mlx_free_array_if_needed(At); amatrix_mlx_free_array_if_needed(A);
    amatrix_mlx_free_array_if_needed(U_out);
    amatrix_mlx_free_array_if_needed(S_k); amatrix_mlx_free_array_if_needed(V_out);
    error("rsvd: eval U_out failed");
  }
  amatrix_mlx_free_array_if_needed(Q);
  amatrix_mlx_free_array_if_needed(U_B_k);
  /* V_out was evaluated inside the eigh block (B^T @ U_B_k / S_k); free remaining inputs */
  amatrix_mlx_free_array_if_needed(At);
  amatrix_mlx_free_array_if_needed(A);

  /* --- Materialize to R: U [m×k], d [k], V [n×k] --- */
  {
    /* U_out and V_out are already evaluated; result_to_r_matrix re-evals (no-op) */
    SEXP u_r = PROTECT(amatrix_mlx_result_to_r_matrix(U_out));

    /* S_k is 1-D [k]: already evaluated in step 9a; eval is a no-op */
    if (mlx_array_eval(S_k) != 0) {
      UNPROTECT(1);
      mlx_stream_free(gpu_stream); mlx_stream_free(cpu_stream);
      amatrix_mlx_free_array_if_needed(U_out);
      amatrix_mlx_free_array_if_needed(S_k); amatrix_mlx_free_array_if_needed(V_out);
      error("rsvd: eval S_k failed");
    }
    SEXP d_r = PROTECT(make_r_numeric_vector_from_float(
        mlx_array_data_float32(S_k), (int)mlx_array_size(S_k)));

    SEXP v_r = PROTECT(amatrix_mlx_result_to_r_matrix(V_out));

    result = amatrix_named_list3("u", u_r, "d", d_r, "v", v_r);
    UNPROTECT(3);
  }

  mlx_stream_free(gpu_stream);
  mlx_stream_free(cpu_stream);
  /* A freed in step 9c; At freed in step 9d */
  amatrix_mlx_free_array_if_needed(U_out);
  amatrix_mlx_free_array_if_needed(S_k);
  amatrix_mlx_free_array_if_needed(V_out);
  return result;
}
#endif /* HAVE_MLXC (rsvd_real) */

SEXP amatrix_mlx_rsvd_bridge(SEXP x_r, SEXP k_r, SEXP n_oversamples_r, SEXP n_iter_r) {
  if (!isReal(x_r) || !isMatrix(x_r)) {
    error("am_rsvd: x must be a numeric matrix");
  }
  SEXP dim = getAttrib(x_r, R_DimSymbol);
  int m = INTEGER(dim)[0];
  int n = INTEGER(dim)[1];
  if (!isInteger(k_r) || XLENGTH(k_r) != 1 || asInteger(k_r) < 1) {
    error("am_rsvd: k must be a positive integer");
  }
  if (asInteger(k_r) > m || asInteger(k_r) > n) {
    error("am_rsvd: k (%d) exceeds matrix dimension (%d x %d)", asInteger(k_r), m, n);
  }
  if (!isInteger(n_oversamples_r) || XLENGTH(n_oversamples_r) != 1 || asInteger(n_oversamples_r) < 0) {
    error("am_rsvd: n_oversamples must be a non-negative integer");
  }
  if (!isInteger(n_iter_r) || XLENGTH(n_iter_r) != 1 || asInteger(n_iter_r) < 0) {
    error("am_rsvd: n_iter must be a non-negative integer");
  }
#ifdef HAVE_MLXC
  return amatrix_mlx_rsvd_real(x_r, k_r, n_oversamples_r, n_iter_r);
#else
  error("am_rsvd requires mlx-c (HAVE_MLXC not defined)");
  return R_NilValue;
#endif
}

/* For wide AX = B, apply a checked, double-precision inverse with a single
 * device GEMM. B can be much larger than A and never leaves the device.
 * Never use this to solve a single vector or an ill-conditioned system. */
SEXP amatrix_mlx_wide_solve_bridge(SEXP a, SEXP b_key, SEXP out_key) {
#ifdef HAVE_MLXC
  bool dense = Rf_isS4(a) && inherits(a, "dgeMatrix");
  SEXP dim = getAttrib(a, dense ? install("Dim") : R_DimSymbol);
  SEXP data = dense ? getAttrib(a, install("x")) : a;
  if (TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2 || TYPEOF(data) != REALSXP)
    error("expected a double coefficient matrix");
  int n = INTEGER(dim)[0];
  if (n < 1 || INTEGER(dim)[1] != n || (double)n * n != XLENGTH(data))
    error("expected a non-empty square coefficient matrix");
  mlx_array b = amatrix_mlx_array_from_resident_key(b_key);
  if (mlx_array_ndim(b) != 2 || mlx_array_shape(b)[0] != n ||
      mlx_array_shape(b)[1] < 1 || !strcmp(CHAR(asChar(b_key)), CHAR(asChar(out_key))))
    error("invalid right hand side or result key for MLX solve");

  const double *src = (const double *)DATAPTR_RO(data);
  SEXP inv = PROTECT(allocMatrix(REALSXP, n, n));
  double *dst = REAL(inv);
  memcpy(dst, src, (size_t)n * n * sizeof(double));
  int *ipiv = (int *)R_alloc(n, sizeof(int));
  int info, lwork = -1;
  double query;
  F77_CALL(dgetrf)(&n, &n, dst, &n, ipiv, &info);
  if (info) error("singular coefficient matrix in MLX solve");
  F77_CALL(dgetri)(&n, dst, &n, ipiv, &query, &lwork, &info);
  if (info || !(query >= n && query <= INT_MAX))
    error("invalid inverse workspace in MLX solve");
  lwork = (int)query;
  double *work = (double *)R_alloc(lwork, sizeof(double));
  F77_CALL(dgetri)(&n, dst, &n, ipiv, work, &lwork, &info);
  if (info) error("MLX solve could not invert coefficient matrix");

  /* Check the actual 1-norm condition number, not a diagonal heuristic.
   * A small cap bounds the amplification of the subsequent float cast. */
  double anorm = F77_CALL(dlange)("1", &n, &n, src, &n, work FCONE);
  double inorm = F77_CALL(dlange)("1", &n, &n, dst, &n, work FCONE);
  if (!(anorm > 0 && anorm * inorm <= 64.0 &&
        inorm >= (double)FLT_MIN * n && inorm <= (double)FLT_MAX / n))
    error("unsafe float32 inverse for MLX solve");

  /* The resident product synchronizes before replacing its left handle.
   * The caller releases the temporary key on any failure. */
  amatrix_mlx_resident_store_real(out_key, inv);
  SEXP eager = PROTECT(ScalarLogical(0));
  SEXP value = PROTECT(amatrix_mlx_matmul_resident_real(out_key, b_key, out_key, eager));
  const double *result = REAL(value);
  int finite = 1;
  R_xlen_t len = XLENGTH(value);
  for (R_xlen_t i = 0; i < len; ++i) finite &= isfinite(result[i]);
  if (!finite) error("non-finite result in MLX solve");
  UNPROTECT(3);
  return value;
#else
  error("MLX wide solve requires mlx-c");
  return R_NilValue;
#endif
}

/* A failed MLX factorization can return a partial triangle with a positive
 * diagonal. Passing that to solve_triangular can abort the R process. Use
 * R's double LAPACK factorization and inspect INFO before publishing R. */
SEXP amatrix_mlx_chol_factor_bridge(SEXP x) {
#ifdef HAVE_MLXC
  if (!isReal(x) || !isMatrix(x) || nrows(x) != ncols(x) || nrows(x) < 1)
    error("Cholesky requires a non-empty square double matrix");
  int n = nrows(x), info;
  SEXP out = PROTECT(allocMatrix(REALSXP, n, n));
  const double *src = (const double *)DATAPTR_RO(x);
  double *dst = REAL(out);
  for (int j = 0; j < n; ++j) {
    size_t offset = (size_t)n * j;
    memcpy(dst + offset, src + offset, (j + 1) * sizeof(double));
    memset(dst + offset + j + 1, 0, (n - j - 1) * sizeof(double));
  }
  F77_CALL(dpotrf)("U", &n, dst, &n, &info FCONE);
  if (info < 0) error("invalid argument %d to dpotrf", -info);
  if (info > 0) error("the leading minor of order %d is not positive definite", info);
  UNPROTECT(1);
  return out;
#else
  error("amatrix_mlx_chol_factor requires mlx-c (HAVE_MLXC not defined)");
  return R_NilValue;
#endif
}

/* =========================================================================
 * MLX symmetric eigendecomposition bridge (mlx_linalg_eigh)
 * Input:  symmetric real n×n R matrix
 * Output: list(values = numeric(n), vectors = matrix(n,n))
 *         eigenvalues in DESCENDING order (matching base::eigen convention)
 *         eigenvectors as columns
 * ========================================================================= */
#ifdef HAVE_MLXC
static SEXP amatrix_mlx_eigh_real(SEXP A_r) {
  int n = INTEGER(getAttrib(A_r, R_DimSymbol))[0];
  mlx_stream gpu_stream;
  mlx_stream cpu_stream = amatrix_mlx_cpu_stream();
  bool has_gpu = false;
  mlx_array A    = mlx_array_new();
  mlx_array vals = mlx_array_new();
  mlx_array vecs = mlx_array_new();
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();
  has_gpu = amatrix_mlx_gpu_stream_ok(&gpu_stream);

  /* Convert input: use GPU stream if available (async upload) */
  A = amatrix_mlx_matrix_from_r(A_r);

  /* Force evaluation of A before eigh — mlx_array_eval makes the array concrete */
  if (mlx_array_eval(A) != 0) {
    amatrix_mlx_free_array_if_needed(A);
    amatrix_mlx_free_array_if_needed(vals);
    amatrix_mlx_free_array_if_needed(vecs);
    if (has_gpu) mlx_stream_free(gpu_stream);
    mlx_stream_free(cpu_stream);
    error("amatrix_mlx_eigh: eval of input matrix failed");
  }

  /* eigh on cpu_stream: eigenvalues ascending, eigenvectors as columns */
  if (mlx_linalg_eigh(&vals, &vecs, A, "L", cpu_stream) != 0) {
    amatrix_mlx_free_array_if_needed(A);
    amatrix_mlx_free_array_if_needed(vals);
    amatrix_mlx_free_array_if_needed(vecs);
    if (has_gpu) mlx_stream_free(gpu_stream);
    mlx_stream_free(cpu_stream);
    error("amatrix_mlx_eigh: mlx_linalg_eigh failed");
  }

  /* Materialize output arrays before reading data.
   * Use two separate evals (matching rsvd pattern) — do NOT call synchronize
   * on cpu_stream (undefined behaviour on this platform). */
  if (mlx_array_eval(vals) != 0 || mlx_array_eval(vecs) != 0) {
    amatrix_mlx_free_array_if_needed(A);
    amatrix_mlx_free_array_if_needed(vals);
    amatrix_mlx_free_array_if_needed(vecs);
    if (has_gpu) mlx_stream_free(gpu_stream);
    mlx_stream_free(cpu_stream);
    error("amatrix_mlx_eigh: eval of eigh outputs failed");
  }

  /* Read eigenvalue buffer (1-D, ascending order) */
  const float *val_ptr = mlx_array_data_float32(vals);
  if (!val_ptr) {
    amatrix_mlx_free_array_if_needed(A);
    amatrix_mlx_free_array_if_needed(vals);
    amatrix_mlx_free_array_if_needed(vecs);
    if (has_gpu) mlx_stream_free(gpu_stream);
    mlx_stream_free(cpu_stream);
    error("amatrix_mlx_eigh: eigenvalue data pointer is NULL");
  }

  /* Read eigenvector buffer directly — avoid extra mlx_array_eval that
   * amatrix_mlx_result_to_r_matrix would trigger, which can re-run eigh.
   * MLX row-major layout: vec_ptr[i*n + j] = element (row=i, col=j).
   * Eigenvectors are stored as columns: col j = j-th eigenvector (ascending). */
  const float *vec_ptr = mlx_array_data_float32(vecs);
  if (!vec_ptr) {
    amatrix_mlx_free_array_if_needed(A);
    amatrix_mlx_free_array_if_needed(vals);
    amatrix_mlx_free_array_if_needed(vecs);
    if (has_gpu) mlx_stream_free(gpu_stream);
    mlx_stream_free(cpu_stream);
    error("amatrix_mlx_eigh: eigenvector data pointer is NULL");
  }

  /* Build descending eigenvalues and eigenvectors in a single pass.
   * R col j (descending) = MLX col (n-1-j) (ascending): vm[i + n*j] = vec_ptr[i*n + (n-1-j)] */
  SEXP vals_r = PROTECT(allocVector(REALSXP, n));
  SEXP vecs_r = PROTECT(allocMatrix(REALSXP, n, n));
  double *vp = REAL(vals_r);
  double *vm = REAL(vecs_r);
  for (int j = 0; j < n; j++) {
    int j_asc = n - 1 - j;           /* ascending index for j-th descending eigenpair */
    vp[j] = (double)val_ptr[j_asc];
    /* MLX stores eigenvectors as ROWS: row j_asc = j_asc-th eigenvector (ascending).
     * R convention: column j = j-th eigenvector (descending).
     * vm[i + n*j] = component i of eigvec j_asc = vec_ptr[j_asc*n + i] */
    for (int i = 0; i < n; i++) {
      vm[i + n * j] = (double)vec_ptr[j_asc * n + i];
    }
  }

  /* Assemble list(values = vals_r, vectors = vecs_r) */
  SEXP names = PROTECT(allocVector(STRSXP, 2));
  SET_STRING_ELT(names, 0, mkChar("values"));
  SET_STRING_ELT(names, 1, mkChar("vectors"));
  result = PROTECT(allocVector(VECSXP, 2));
  SET_VECTOR_ELT(result, 0, vals_r);
  SET_VECTOR_ELT(result, 1, vecs_r);
  setAttrib(result, R_NamesSymbol, names);

  amatrix_mlx_free_array_if_needed(A);
  amatrix_mlx_free_array_if_needed(vals);
  amatrix_mlx_free_array_if_needed(vecs);
  if (has_gpu) mlx_stream_free(gpu_stream);
  mlx_stream_free(cpu_stream);

  UNPROTECT(4);
  return result;
}
#endif /* HAVE_MLXC (eigh) */

SEXP amatrix_mlx_eigh_bridge(SEXP A_r) {
  if (!isReal(A_r) || !isMatrix(A_r)) {
    error("A must be a real square matrix");
  }
#ifdef HAVE_MLXC
  return amatrix_mlx_eigh_real(A_r);
#else
  error("amatrix_mlx_eigh requires mlx-c (HAVE_MLXC not defined)");
  return R_NilValue;
#endif
}

/* Fused covariance: center X on GPU, compute X_c^T X_c / denom in one lazy graph.
 * Eliminates two CPU materializations compared to the three-step R-side path.
 * Arguments:
 *   x_r      - real matrix (n x p), column-major R layout
 *   center_r - logical scalar: whether to subtract column means
 *   denom_r  - numeric scalar: divisor (n-1 for sample cov, n for population)
 * Returns a p x p real matrix (column-major R layout).
 */
#ifdef HAVE_MLXC
static SEXP amatrix_mlx_covariance_real(SEXP x_r, SEXP center_r, SEXP denom_r) {
  mlx_stream stream;
  mlx_array ax      = mlx_array_new();
  mlx_array xc      = mlx_array_new();
  mlx_array xct     = mlx_array_new();
  mlx_array col_s   = mlx_array_new();
  mlx_array col_m   = mlx_array_new();
  mlx_array gram    = mlx_array_new();
  mlx_array cov     = mlx_array_new();
  mlx_array sc      = mlx_array_new();
  const int do_center = LOGICAL(center_r)[0];
  const double denom_val = isReal(denom_r) ? REAL(denom_r)[0] : (double)INTEGER(denom_r)[0];
  const int nrow = INTEGER(getAttrib(x_r, R_DimSymbol))[0];
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();

  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("mlx GPU stream is unavailable");
  }

  ax = amatrix_mlx_matrix_from_r(x_r);

  if (do_center) {
    /* col_s[j] = sum_i X[i,j]  →  shape [p] */
    if (mlx_sum_axis(&col_s, ax, 0, false, stream) != 0) {
      mlx_stream_free(stream); amatrix_mlx_free_array_if_needed(ax);
      error("mlx_sum_axis failed in covariance centering");
    }

    /* col_m = col_s / n  →  shape [p] */
    sc = mlx_array_new_float32(1.0f / (float)nrow);
    if (mlx_multiply(&col_m, col_s, sc, stream) != 0) {
      mlx_stream_free(stream); amatrix_mlx_free_array_if_needed(ax);
      amatrix_mlx_free_array_if_needed(col_s); amatrix_mlx_free_array_if_needed(sc);
      error("mlx_multiply failed computing column means");
    }
    amatrix_mlx_free_array_if_needed(col_s);
    amatrix_mlx_free_array_if_needed(sc);

    /* xc = ax - col_m  (broadcast [n,p] - [p])  →  [n,p] */
    if (mlx_subtract(&xc, ax, col_m, stream) != 0) {
      mlx_stream_free(stream); amatrix_mlx_free_array_if_needed(ax);
      amatrix_mlx_free_array_if_needed(col_m);
      error("mlx_subtract failed in covariance centering");
    }
    amatrix_mlx_free_array_if_needed(ax);
    amatrix_mlx_free_array_if_needed(col_m);
  } else {
    /* No centering: use ax directly; null ax to avoid double-free */
    xc = ax;
    ax.ctx = NULL;
  }

  /* gram = xc^T @ xc  →  [p,p] */
  if (mlx_transpose(&xct, xc, stream) != 0) {
    mlx_stream_free(stream); amatrix_mlx_free_array_if_needed(xc);
    error("mlx_transpose failed in covariance");
  }
  if (mlx_matmul(&gram, xct, xc, stream) != 0) {
    mlx_stream_free(stream); amatrix_mlx_free_array_if_needed(xc);
    amatrix_mlx_free_array_if_needed(xct);
    error("mlx_matmul failed in covariance");
  }
  amatrix_mlx_free_array_if_needed(xc);
  amatrix_mlx_free_array_if_needed(xct);

  /* cov = gram / denom  →  [p,p] */
  sc = mlx_array_new_float32((float)(1.0 / denom_val));
  if (mlx_multiply(&cov, gram, sc, stream) != 0) {
    mlx_stream_free(stream); amatrix_mlx_free_array_if_needed(gram);
    amatrix_mlx_free_array_if_needed(sc);
    error("mlx_multiply failed scaling covariance by 1/denom");
  }
  amatrix_mlx_free_array_if_needed(gram);
  amatrix_mlx_free_array_if_needed(sc);

  result = amatrix_mlx_result_to_r_matrix(cov);
  mlx_stream_free(stream);
  amatrix_mlx_free_array_if_needed(cov);
  return result;
}
#endif /* HAVE_MLXC (covariance) */

SEXP amatrix_mlx_covariance_bridge(SEXP x_r, SEXP center_r, SEXP denom_r) {
  if (!isReal(x_r) || !isMatrix(x_r)) {
    error("x must be a real numeric matrix");
  }
  if (!isLogical(center_r) || LENGTH(center_r) != 1) {
    error("center must be a single logical scalar");
  }
  if (LENGTH(denom_r) != 1) {
    error("denom must be a single numeric scalar");
  }
#ifdef HAVE_MLXC
  return amatrix_mlx_covariance_real(x_r, center_r, denom_r);
#else
  error("amatrix_mlx_covariance requires mlx-c (HAVE_MLXC not defined)");
  return R_NilValue;
#endif
}

/* =========================================================================
 * MLX full SVD bridge  (mlx_linalg_svd)
 *
 * Input  : x_r  — real m×n R matrix (column-major, double)
 *          nu_r — integer scalar: number of left  singular vectors to return
 *          nv_r — integer scalar: number of right singular vectors to return
 * Output : list(d = numeric(k), u = matrix(m,nu), v = matrix(n,nv))
 *          k = min(m,n), singular values in DESCENDING order.
 *          Matches base::svd() return convention.
 *
 * Note: mlx_linalg_svd is CPU-stream only (not yet GPU-accelerated in MLX).
 * We still get a large speedup vs R's reference BLAS because MLX uses
 * optimised LAPACK (Accelerate) internally on Apple Silicon.
 * ========================================================================= */
#ifdef HAVE_MLXC
static SEXP amatrix_mlx_svd_real(SEXP x_r, int nu, int nv) {
  SEXP dim  = getAttrib(x_r, R_DimSymbol);
  int  m    = INTEGER(dim)[0];
  int  n    = INTEGER(dim)[1];
  int  k    = m < n ? m : n;               /* min(m, n) */
  int  compute_uv = (nu > 0 || nv > 0);

  mlx_stream        cpu_stream = amatrix_mlx_cpu_stream();
  mlx_array         ax  = mlx_array_new();
  mlx_vector_array  res = mlx_vector_array_new();
  mlx_array         U_a = mlx_array_new();
  mlx_array         S_a = mlx_array_new();
  mlx_array         Vt_a= mlx_array_new();
  SEXP result = R_NilValue;

  amatrix_mlx_install_error_handler();

  if (cpu_stream.ctx == NULL) {
    error("amatrix_mlx_svd: CPU stream unavailable");
  }

  ax = amatrix_mlx_matrix_from_r(x_r);
  if (mlx_array_eval(ax) != 0) {
    mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(ax);
    mlx_vector_array_free(res);
    error("amatrix_mlx_svd: eval of input failed");
  }

  if (mlx_linalg_svd(&res, ax, (bool)compute_uv, cpu_stream) != 0) {
    mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(ax);
    mlx_vector_array_free(res);
    error("amatrix_mlx_svd: mlx_linalg_svd failed");
  }

  /* Extract arrays: [U, S, Vt] when compute_uv, else [S] */
  if (compute_uv) {
    mlx_vector_array_get(&U_a,  res, 0);
    mlx_vector_array_get(&S_a,  res, 1);
    mlx_vector_array_get(&Vt_a, res, 2);
  } else {
    mlx_vector_array_get(&S_a, res, 0);
  }

  /* Evaluate output arrays */
  if (mlx_array_eval(S_a) != 0 ||
      (compute_uv && (mlx_array_eval(U_a) != 0 || mlx_array_eval(Vt_a) != 0))) {
    mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(ax);
    mlx_vector_array_free(res);
    amatrix_mlx_free_array_if_needed(U_a);
    amatrix_mlx_free_array_if_needed(S_a);
    amatrix_mlx_free_array_if_needed(Vt_a);
    error("amatrix_mlx_svd: eval of SVD outputs failed");
  }

  /* --- Singular values (d) --- */
  const float *s_ptr = mlx_array_data_float32(S_a);
  if (!s_ptr) {
    mlx_stream_free(cpu_stream);
    amatrix_mlx_free_array_if_needed(ax);
    mlx_vector_array_free(res);
    amatrix_mlx_free_array_if_needed(U_a);
    amatrix_mlx_free_array_if_needed(S_a);
    amatrix_mlx_free_array_if_needed(Vt_a);
    error("amatrix_mlx_svd: singular value data pointer is NULL");
  }
  SEXP d_r = PROTECT(allocVector(REALSXP, k));
  for (int i = 0; i < k; i++) REAL(d_r)[i] = (double)s_ptr[i];

  /* --- Left singular vectors U (m × nu) --- */
  /* MLX svd returns full U with shape [m, m] row-major.
   * U_data[i*m + j] = U[row=i, col=j].
   * R col-major m×nu: REAL(u_r)[i + m*j] = U[row=i, col=j].           */
  SEXP u_r = PROTECT(allocMatrix(REALSXP, m, nu));
  if (compute_uv && nu > 0) {
    const float *u_ptr = mlx_array_data_float32(U_a);
    if (!u_ptr) {
      mlx_stream_free(cpu_stream); mlx_vector_array_free(res);
      amatrix_mlx_free_array_if_needed(ax);
      amatrix_mlx_free_array_if_needed(U_a);
      amatrix_mlx_free_array_if_needed(S_a);
      amatrix_mlx_free_array_if_needed(Vt_a);
      UNPROTECT(2); error("amatrix_mlx_svd: U data pointer is NULL");
    }
    double *up = REAL(u_r);
    for (int j = 0; j < nu; j++)
      for (int i = 0; i < m; i++)
        up[i + m * j] = (double)u_ptr[i * m + j];
  }

  /* --- Right singular vectors V (n × nv) --- */
  /* MLX Vt is row-major k×n: Vt_data[j*n + i] = Vt[row=j, col=i].
   * V = Vt^T.  R col-major n×nv: REAL(v_r)[i + n*j] = V[i,j] = Vt[j,i]
   *            = Vt_data[j*n + i].                                       */
  SEXP v_r = PROTECT(allocMatrix(REALSXP, n, nv));
  if (compute_uv && nv > 0) {
    const float *vt_ptr = mlx_array_data_float32(Vt_a);
    if (!vt_ptr) {
      mlx_stream_free(cpu_stream); mlx_vector_array_free(res);
      amatrix_mlx_free_array_if_needed(ax);
      amatrix_mlx_free_array_if_needed(U_a);
      amatrix_mlx_free_array_if_needed(S_a);
      amatrix_mlx_free_array_if_needed(Vt_a);
      UNPROTECT(3); error("amatrix_mlx_svd: Vt data pointer is NULL");
    }
    double *vp = REAL(v_r);
    for (int j = 0; j < nv; j++)
      for (int i = 0; i < n; i++)
        vp[i + n * j] = (double)vt_ptr[j * n + i];
  }

  /* --- Assemble list(d, u, v) --- */
  SEXP names = PROTECT(allocVector(STRSXP, 3));
  SET_STRING_ELT(names, 0, mkChar("d"));
  SET_STRING_ELT(names, 1, mkChar("u"));
  SET_STRING_ELT(names, 2, mkChar("v"));
  result = PROTECT(allocVector(VECSXP, 3));
  SET_VECTOR_ELT(result, 0, d_r);
  SET_VECTOR_ELT(result, 1, u_r);
  SET_VECTOR_ELT(result, 2, v_r);
  setAttrib(result, R_NamesSymbol, names);

  mlx_stream_free(cpu_stream);
  amatrix_mlx_free_array_if_needed(ax);
  mlx_vector_array_free(res);
  amatrix_mlx_free_array_if_needed(U_a);
  amatrix_mlx_free_array_if_needed(S_a);
  amatrix_mlx_free_array_if_needed(Vt_a);

  UNPROTECT(5);
  return result;
}
#endif /* HAVE_MLXC */

SEXP amatrix_mlx_svd_bridge(SEXP x_r, SEXP nu_r, SEXP nv_r) {
  if (!isReal(x_r) || !isMatrix(x_r))
    error("x must be a real numeric matrix");
  int nu = asInteger(nu_r);
  int nv = asInteger(nv_r);
  if (nu < 0 || nv < 0)
    error("nu and nv must be non-negative integers");
#ifdef HAVE_MLXC
  return amatrix_mlx_svd_real(x_r, nu, nv);
#else
  error("amatrix_mlx_svd requires mlx-c (HAVE_MLXC not defined)");
  return R_NilValue;
#endif
}

/* Both paths consume CSC offsets as native addresses. Check the slots
 * before touching an existing key or handing the indices to a kernel. */
static void check_csc(SEXP values, SEXP p, SEXP i, SEXP dim, const char *op) {
  if (!isReal(values) || TYPEOF(i) != INTSXP || TYPEOF(p) != INTSXP ||
      TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2)
    error("%s: invalid CSC slot types", op);
  int nr = INTEGER(dim)[0], nc = INTEGER(dim)[1];
  R_xlen_t nnz = XLENGTH(values);
  if (nr < 0 || nc < 0 || nnz > INT_MAX || XLENGTH(i) != nnz ||
      XLENGTH(p) != (R_xlen_t)nc + 1)
    error("%s: invalid CSC dimensions or slot lengths", op);
  const int *cols = INTEGER(p), *rows = INTEGER(i);
  if (cols[0] != 0 || cols[nc] != nnz)
    error("%s: invalid CSC column endpoints", op);
  for (int j = 0; j < nc; ++j) {
    int end = cols[j + 1];
    if (end < cols[j] || end > nnz) error("%s: invalid CSC column offset", op);
    int prev = -1;
    for (int k = cols[j]; k < end; ++k) {
      if (rows[k] <= prev || rows[k] >= nr) error("%s: invalid CSC row index", op);
      prev = rows[k];
    }
  }
}


/* ── Sparse×Dense matrix multiply (SpMM) ────────────────────────────────────
 *
 * CPU-based CSC SpMM: avoids densifying the sparse matrix.
 * Accepts dgCMatrix CSC slots + dense RHS, computes X %*% B or t(X) %*% B.
 *
 * Arguments:
 *   values_r    REALSXP  — NNZ values      (dgCMatrix @x)
 *   p_r         INTSXP   — col pointers    (dgCMatrix @p, length ncol+1)
 *   i_r         INTSXP   — row indices     (dgCMatrix @i, 0-based, length NNZ)
 *   dim_r       INTSXP   — c(nrow, ncol)   (dgCMatrix @Dim)
 *   B_r         REALSXP  — dense RHS matrix
 *   trans_lhs_r LGLSXP   — TRUE → compute t(X) %*% B
 */
SEXP amatrix_mlx_spmm_bridge(SEXP values_r, SEXP p_r, SEXP i_r,
                               SEXP dim_r, SEXP B_r, SEXP trans_lhs_r) {
  check_csc(values_r, p_r, i_r, dim_r, "spmm");
  if (!isReal(B_r) || !isMatrix(B_r))
    error("spmm: B must be a real matrix");

  SEXP B_dim  = getAttrib(B_r, R_DimSymbol);
  int  B_nrow = INTEGER(B_dim)[0];
  int  B_ncol = INTEGER(B_dim)[1];
  int  X_nrow = INTEGER(dim_r)[0];
  int  X_ncol = INTEGER(dim_r)[1];
  int  trans  = asLogical(trans_lhs_r);
  int  out_nrow = trans ? X_ncol : X_nrow;
  int  expected_rows = trans ? X_nrow : X_ncol;
  if (B_nrow != expected_rows)
    error("spmm: dimension mismatch: B has %d rows but %s(X) has %d cols",
          B_nrow, trans ? "t" : "", expected_rows);

  SEXP out_r = PROTECT(allocMatrix(REALSXP, out_nrow, B_ncol));
  double *res = REAL(out_r);
  memset(res, 0, (size_t)out_nrow * (size_t)B_ncol * sizeof(double));

  const double *xdata = REAL(values_r);
  const double *bdata = REAL(B_r);
  const int    *xi    = INTEGER(i_r);
  const int    *xp    = INTEGER(p_r);

  if (B_ncol >= 8) {
    amatrix_mlx_spmm_blocked(res, xdata, xi, xp, X_nrow, X_ncol, bdata, B_nrow, B_ncol, trans);
  } else if (!trans) {
    for (int cb = 0; cb < B_ncol; cb++) {
      const double *bcol = bdata + (size_t)X_ncol * cb;
      double *outcol = res + (size_t)out_nrow * cb;
      for (int j = 0; j < X_ncol; j++) {
        double bj = bcol[j];
        if (bj == 0.0) continue;
        for (int sp = xp[j]; sp < xp[j + 1]; sp++) {
          outcol[xi[sp]] += xdata[sp] * bj;
        }
      }
    }
  } else {
    for (int cb = 0; cb < B_ncol; cb++) {
      const double *bcol = bdata + (size_t)X_nrow * cb;
      double *outcol = res + (size_t)out_nrow * cb;
      for (int j = 0; j < X_ncol; j++) {
        double acc = 0.0;
        for (int sp = xp[j]; sp < xp[j + 1]; sp++) {
          acc += xdata[sp] * bcol[xi[sp]];
        }
        outcol[j] = acc;
      }
    }
  }

  UNPROTECT(1);
  return out_r;
}

/* ── Sparse residency bridge functions ────────────────────────────────────
 * These cache CSC arrays in C memory so repeated SpMM calls (irlba etc.)
 * avoid re-extracting R slots on every iteration.
 */

SEXP amatrix_mlx_sparse_store_bridge(SEXP key_r, SEXP values_r, SEXP p_r,
                                      SEXP i_r, SEXP dim_r) {
  check_csc(values_r, p_r, i_r, dim_r, "sparse_store");
  const char* key = CHAR(asChar(key_r));
  int nrow = INTEGER(dim_r)[0];
  int ncol = INTEGER(dim_r)[1];
  int nnz  = length(values_r);
  size_t np = (size_t)ncol + 1;

#ifdef HAVE_MLXC
  if (nrow == INT_MAX) error("sparse_store: CSC row count exceeds MLX CSR limit");
  amatrix_mlx_require_device();
#endif
  amatrix_mlx_sparse_entry* entry = amatrix_mlx_sparse_registry_reserve(key);
  entry->nrow = nrow;
  entry->ncol = ncol;
  entry->nnz  = nnz;

  size_t slots = nnz ? (size_t)nnz : 1;
  entry->values = (double*) malloc(slots * sizeof(double));
  entry->p      = (int*)    malloc((size_t)np  * sizeof(int));
  entry->i      = (int*)    malloc(slots * sizeof(int));
  if (!entry->values || !entry->p || !entry->i) {
    amatrix_mlx_sparse_entry_free_data(entry);
    error("sparse_store: memory allocation failed");
  }

  memcpy(entry->values, REAL(values_r),    (size_t)nnz * sizeof(double));
  memcpy(entry->p,      INTEGER(p_r),      (size_t)np  * sizeof(int));
  memcpy(entry->i,      INTEGER(i_r),      (size_t)nnz * sizeof(int));

#ifdef HAVE_MLXC
  if (amatrix_mlx_sparse_upload_csr(entry) != 0) {
    amatrix_mlx_sparse_entry_free_data(entry);
    error("sparse_store: failed to build MLX CSR sparse buffers");
  }
#endif

  return ScalarLogical(1);
}

SEXP amatrix_mlx_sparse_has_bridge(SEXP key_r) {
  const char* key = CHAR(asChar(key_r));
  return ScalarLogical(amatrix_mlx_sparse_registry_find(key) != NULL);
}

SEXP amatrix_mlx_sparse_drop_bridge(SEXP key_r) {
  const char* key = CHAR(asChar(key_r));
  amatrix_mlx_sparse_registry_drop(key);
  return ScalarLogical(1);
}

/* spmm_resident: retrieve cached CSC arrays and compute SpMM without
 * any R object extraction overhead.
 *
 *   sp_key_r     STRSXP  — key into the sparse resident store
 *   B_r          REALSXP — dense RHS matrix (column-major from R)
 *   trans_lhs_r  LGLSXP  — TRUE → compute t(X) %*% B
 *
 * Returns: REALSXP matrix
 */
static int last_spmm_gpu = -1;

SEXP amatrix_mlx_last_spmm_gpu_bridge(void) {
  return ScalarLogical(last_spmm_gpu < 0 ? NA_LOGICAL : last_spmm_gpu);
}

SEXP amatrix_mlx_spmm_resident_bridge(SEXP sp_key_r, SEXP B_r,
                                       SEXP trans_lhs_r) {
  const char* key = CHAR(asChar(sp_key_r));
  amatrix_mlx_sparse_entry* entry = amatrix_mlx_sparse_registry_find(key);
  SEXP out_r = R_NilValue;
  if (entry == NULL)
    error("spmm_resident: sparse key not found: %s", key);

  if (!isReal(B_r) || !isMatrix(B_r))
    error("spmm_resident: B must be a real matrix");

  SEXP B_dim  = getAttrib(B_r, R_DimSymbol);
  int  B_nrow = INTEGER(B_dim)[0];
  int  B_ncol = INTEGER(B_dim)[1];
  int  X_nrow = entry->nrow;
  int  X_ncol = entry->ncol;
  int  trans  = asLogical(trans_lhs_r);
  int  out_nrow = trans ? X_ncol : X_nrow;
  int  expected_rows = trans ? X_nrow : X_ncol;
  if (B_nrow != expected_rows)
    error("spmm_resident: dimension mismatch: B has %d rows but %s(X) has %d cols",
          B_nrow, trans ? "t" : "", expected_rows);

#ifdef HAVE_MLXC
  {
    mlx_stream stream;
    mlx_array B = mlx_array_new();
    mlx_array out = mlx_array_new();
    int err = 0;

    amatrix_mlx_install_error_handler();
    if (!amatrix_mlx_gpu_stream_ok(&stream)) {
      error("spmm_resident: MLX GPU stream unavailable");
    }

    B = amatrix_mlx_matrix_from_r(B_r);
    err = trans ?
      amatrix_mlx_spmm_transposed_apply(&out, entry, B, stream) :
      amatrix_mlx_spmm_kernel_apply(&out, entry, B, stream);
    if (err == 0) {
      if (mlx_synchronize(stream) != 0) {
        mlx_stream_free(stream);
        amatrix_mlx_free_array_if_needed(B);
        amatrix_mlx_free_array_if_needed(out);
        error("spmm_resident: MLX sparse synchronize failed");
      }
      out_r = amatrix_mlx_result_to_r_matrix(out);
      mlx_stream_free(stream);
      amatrix_mlx_free_array_if_needed(B);
      amatrix_mlx_free_array_if_needed(out);
      last_spmm_gpu = 1;
      return out_r;
    }

    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(B);
    amatrix_mlx_free_array_if_needed(out);
  }
#endif

  out_r = PROTECT(allocMatrix(REALSXP, out_nrow, B_ncol));
  {
    double *res = REAL(out_r);
    memset(res, 0, (size_t)out_nrow * (size_t)B_ncol * sizeof(double));

    const double *xdata = entry->values;
    const double *bdata = REAL(B_r);
    const int    *xi    = entry->i;
    const int    *xp    = entry->p;

    amatrix_mlx_spmm_cpu_compute(res, xdata, xi, xp, X_nrow, X_ncol, bdata, B_nrow, B_ncol, trans);
  }

  UNPROTECT(1);
  last_spmm_gpu = 0;
  return out_r;
}

SEXP amatrix_mlx_spmm_resident_key_opts_bridge(SEXP sp_key_r, SEXP y_key_r,
                                               SEXP out_key_r, SEXP trans_lhs_r, SEXP defer) {
#ifdef HAVE_MLXC
  amatrix_mlx_require_device();
  const char* sp_key = CHAR(asChar(sp_key_r));
  amatrix_mlx_sparse_entry* entry = amatrix_mlx_sparse_registry_find(sp_key);
  mlx_stream stream;
  int trans = asLogical(trans_lhs_r);

  if (entry == NULL) {
    error("spmm_resident_key: sparse key not found: %s", sp_key);
  }
  /* Check the borrowed input before the gather and its host fallback.
   * A transposed resident view can have a different leading stride. */
  mlx_array y = amatrix_mlx_array_from_resident_key(y_key_r);
  int rows = trans ? entry->nrow : entry->ncol;
  if (mlx_array_ndim(y) != 2 || mlx_array_dim(y, 0) != rows)
    error("spmm_resident_key: dimension mismatch: expected %d rows", rows);

  amatrix_mlx_install_error_handler();
  if (!amatrix_mlx_gpu_stream_ok(&stream)) {
    error("spmm_resident_key: MLX GPU stream unavailable");
  }

  mlx_array out = mlx_array_new();
  int err = trans ?
    amatrix_mlx_spmm_transposed_apply(&out, entry, y, stream) :
    amatrix_mlx_spmm_kernel_apply(&out, entry, y, stream);
  if (err == 0 && mlx_synchronize(stream) != 0) {
    mlx_stream_free(stream);
    amatrix_mlx_free_array_if_needed(out);
    error("spmm_resident_key: MLX sparse synchronize failed");
  }
  mlx_stream_free(stream);
  if (err == 0) {
    amatrix_mlx_resident_entry* result = amatrix_mlx_registry_reserve(CHAR(asChar(out_key_r)));
    result->array = out;
    last_spmm_gpu = 1;
    return amatrix_mlx_resident_result(result->array, defer);
  }
  amatrix_mlx_free_array_if_needed(out);

  {
    SEXP y_host = PROTECT(amatrix_mlx_result_to_r_matrix(y));
    SEXP y_dim = getAttrib(y_host, R_DimSymbol);
    int y_nrow = INTEGER(y_dim)[0];
    int y_ncol = INTEGER(y_dim)[1];
    int out_nrow = trans ? entry->ncol : entry->nrow;
    SEXP host_out = PROTECT(allocMatrix(REALSXP, out_nrow, y_ncol));

    memset(REAL(host_out), 0, (size_t)out_nrow * (size_t)y_ncol * sizeof(double));
    amatrix_mlx_spmm_cpu_compute(
      REAL(host_out),
      entry->values,
      entry->i,
      entry->p,
      entry->nrow,
      entry->ncol,
      REAL(y_host),
      y_nrow,
      y_ncol,
      trans
    );
    amatrix_mlx_resident_store_real(out_key_r, host_out);
    SEXP result = asLogical(defer) == TRUE ? R_NilValue : host_out;
    UNPROTECT(2);
    last_spmm_gpu = 0;
    return result;
  }
#else
  error("spmm_resident_key requires mlx-c (HAVE_MLXC not defined)");
  return R_NilValue;
#endif
}

/* Keep the four-argument bridge available to existing eager clients. */
SEXP amatrix_mlx_spmm_resident_key_bridge(SEXP sp_key_r, SEXP y_key_r,
                                         SEXP out_key_r, SEXP trans_lhs_r) {
  return amatrix_mlx_spmm_resident_key_opts_bridge(sp_key_r, y_key_r, out_key_r,
                                                    trans_lhs_r, R_NilValue);
}
