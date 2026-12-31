// C++ and Objective-C headers MUST precede the R headers: Rinternals.h
// (without R_NO_REMAP) defines function-like macros such as length() and
// error() that poison libc++/Foundation headers on newer SDKs
// ("too many arguments provided to function-like macro invocation" in
// libc++ __locale, seen with the macOS 26 SDK).
#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef HAVE_METAL
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#endif

#include <R.h>
#include <Rinternals.h>
#include <R_ext/Altrep.h>
#include <R_ext/Error.h>

#ifdef error
#undef error
#endif

namespace {

struct SparseEntry {
  std::string key;
  int nrow = 0;
  int ncol = 0;
  int nnz = 0;
  // Ordinary R vectors live as long as the preserved list. Only the
  // calling R thread creates or releases it. Kernels own separate buffers.
  SEXP slots = R_NilValue;
  const double* values;
  const int* p;
  const int* i;
  ~SparseEntry() {
    if (slots != R_NilValue) R_ReleaseObject(slots);
  }
#ifdef HAVE_METAL
  struct Buffers {
    id<MTLBuffer> ptr = nil;
    id<MTLBuffer> idx = nil;
    id<MTLBuffer> values = nil;

    void clear() {
      [ptr release];
      [idx release];
      [values release];
      ptr = idx = values = nil;
    }
    ~Buffers() { clear(); }
  };
  Buffers csr, csc;
#endif
};

struct DenseEntry {
  std::string key;
  int nrow = 0;
  int ncol = 0;
  bool host_cache_valid = false;
  std::vector<float> row_major_cache;
#ifdef HAVE_METAL
  id<MTLBuffer> buffer = nil;
  id<MTLCommandBuffer> pending_command_buffer = nil;
#endif

  ~DenseEntry() {
#ifdef HAVE_METAL
    if (pending_command_buffer != nil) {
      [pending_command_buffer release];
      pending_command_buffer = nil;
    }
    if (buffer != nil) {
      [buffer release];
      buffer = nil;
    }
#endif
  }
};

static std::unordered_map<std::string, SparseEntry*> sparse_registry;
using DenseRef = std::shared_ptr<DenseEntry>;
static std::unordered_map<std::string, DenseRef> dense_registry;

struct ProfileCounters {
  double sparse_upload_ms = 0.0;
  long long sparse_upload_count = 0;
  long long sparse_upload_reuse_count = 0;
  double dense_upload_ms = 0.0;
  long long dense_upload_count = 0;
  double spmm_submit_ms = 0.0;
  long long spmm_submit_count = 0;
  double spmm_wait_ms = 0.0;
  long long spmm_wait_count = 0;
  double dense_sparse_submit_ms = 0.0;
  long long dense_sparse_submit_count = 0;
  double dense_sparse_wait_ms = 0.0;
  long long dense_sparse_wait_count = 0;
  double transpose_submit_ms = 0.0;
  long long transpose_submit_count = 0;
  double transpose_wait_ms = 0.0;
  long long transpose_wait_count = 0;
  double pending_wait_ms = 0.0;
  long long pending_wait_count = 0;
  double materialize_ms = 0.0;
  long long materialize_count = 0;
};

static bool g_profile_enabled = false;
static ProfileCounters g_profile;

static double profile_time_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

static double profile_start_ms() {
  return g_profile_enabled ? profile_time_ms() : 0.0;
}

static void profile_add(double* total_ms, long long* count, double start_ms) {
  if (!g_profile_enabled) {
    return;
  }
  *total_ms += profile_time_ms() - start_ms;
  *count += 1;
}

#if defined(HAVE_METAL) && defined(__aarch64__)
static inline float32x4_t load_four(const float* p) {
  return vld1q_f32(p);
}

static inline float32x4_t load_four(const double* p) {
  return vcombine_f32(vcvt_f32_f64(vld1q_f64(p)), vcvt_f32_f64(vld1q_f64(p + 2)));
}

static inline void store_four(float* p, float32x4_t a) {
  vst1q_f32(p, a);
}

static inline void store_four(double* p, float32x4_t a) {
  vst1q_f64(p, vcvt_f64_f32(vget_low_f32(a)));
  vst1q_f64(p + 2, vcvt_f64_f32(vget_high_f32(a)));
}
#endif

// Cast and transpose in the same pass. Give each worker complete output
// rows, keeping a small strip hot even when the full matrix is very wide.
// The calling thread resolves both pointers before any work is dispatched.
template<class To, class From>
struct Transpose {
  To* out;
  const From* in;
  size_t rows, cols, strips, parts;

  static void copy(void* context, size_t part) {
    const auto& x = *static_cast<Transpose*>(context);
    const size_t first = 16 * (part * x.strips / x.parts);
    const size_t end = std::min(x.rows, 16 * ((part + 1) * x.strips / x.parts));
    for (size_t start = first; start < end; start += 16) {
      const size_t stop = std::min(end, start + 16);
      size_t j = 0;
#if defined(HAVE_METAL) && defined(__aarch64__)
      // A four-row tile turns both sides of the copy into contiguous
      // loads and stores. Leave the short edges to the scalar loops.
      for (; j + 4 <= x.cols; j += 4) {
        size_t i = start;
        for (; i + 4 <= stop; i += 4) {
          const From* a = x.in + j * x.rows + i;
          To* b = x.out + i * x.cols + j;
          auto ab = vtrnq_f32(load_four(a), load_four(a + x.rows));
          auto cd = vtrnq_f32(load_four(a + 2 * x.rows), load_four(a + 3 * x.rows));
          store_four(b, vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0])));
          store_four(b + x.cols, vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1])));
          store_four(b + 2*x.cols, vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0])));
          store_four(b + 3*x.cols, vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1])));
        }
        for (; i < stop; ++i)
          for (size_t k = j; k < j + 4; ++k)
            x.out[i * x.cols + k] = static_cast<To>(x.in[k * x.rows + i]);
      }
#endif
      for (; j < x.cols; ++j) {
        for (size_t i = start; i < stop; ++i)
          x.out[i * x.cols + j] = static_cast<To>(x.in[j * x.rows + i]);
      }
    }
  }
};

template<class To, class From>
static void transpose_cast(To* out, const From* in, size_t rows, size_t cols) {
  if (rows == 1 || cols == 1) {
    for (size_t i = 0; i < rows * cols; ++i) out[i] = static_cast<To>(in[i]);
    return;
  }
  Transpose<To, From> task{out, in, rows, cols, (rows + 15) / 16, 1};
#ifdef HAVE_METAL
  if (rows * cols >= 131072 && task.strips > 1 && !getenv("_R_CHECK_LIMIT_CORES_")) {
    task.parts = std::min<size_t>(task.strips, 6);
    dispatch_apply_f(task.parts, DISPATCH_APPLY_AUTO, &task, task.copy);
    return;
  }
#endif
  task.copy(&task, 0);
}

static void spmm_cpu_compute(double* out,
                             const double* xdata,
                             const int* xi,
                             const int* xp,
                             int x_nrow,
                             int x_ncol,
                             const double* bdata,
                             int b_nrow,
                             int b_ncol,
                             bool trans_lhs) {
  int out_nrow = trans_lhs ? x_ncol : x_nrow;
  std::fill(out, out + (size_t)out_nrow * (size_t)b_ncol, 0.0);

  if (!trans_lhs) {
    for (int cb = 0; cb < b_ncol; ++cb) {
      const double* bcol = bdata + (size_t)x_ncol * (size_t)cb;
      double* outcol = out + (size_t)out_nrow * (size_t)cb;
      for (int col = 0; col < x_ncol; ++col) {
        double bj = bcol[col];
        if (bj == 0.0) {
          continue;
        }
        for (int sp = xp[col]; sp < xp[col + 1]; ++sp) {
          outcol[xi[sp]] += xdata[sp] * bj;
        }
      }
    }
    return;
  }

  for (int cb = 0; cb < b_ncol; ++cb) {
    const double* bcol = bdata + (size_t)b_nrow * (size_t)cb;
    double* outcol = out + (size_t)out_nrow * (size_t)cb;
    for (int col = 0; col < x_ncol; ++col) {
      double acc = 0.0;
      for (int sp = xp[col]; sp < xp[col + 1]; ++sp) {
        acc += xdata[sp] * bcol[xi[sp]];
      }
      outcol[col] = acc;
    }
  }
}

static SparseEntry* sparse_registry_find(const char* key) {
  auto it = sparse_registry.find(std::string(key));
  return it == sparse_registry.end() ? nullptr : it->second;
}

static void sparse_registry_drop(const char* key) {
  auto it = sparse_registry.find(std::string(key));
  if (it == sparse_registry.end()) {
    return;
  }
  delete it->second;
  sparse_registry.erase(it);
}

static DenseEntry* dense_registry_find(const char* key) {
  auto it = dense_registry.find(std::string(key));
  return it == dense_registry.end() ? nullptr : it->second.get();
}

static void dense_registry_drop(const char* key) {
  dense_registry.erase(key);
}

static void dense_registry_store(const char* key, DenseEntry* entry) {
  dense_registry[key].reset(entry);
}

// Hold a reference to each slot, not the wrapper and its finalizer. R
// copies shared vectors on modification. ALTREP providers need not keep
// their data pointer stable across calls, so snapshot those slots once.
static SEXP stable_slot(SEXP x) {
  if (!ALTREP(x)) return x;
  R_xlen_t n = XLENGTH(x);
  SEXP copy = PROTECT(allocVector(TYPEOF(x), n));
  if (n && TYPEOF(x) == INTSXP) std::memcpy(INTEGER(copy), INTEGER_RO(x), n * sizeof(int));
  if (n && TYPEOF(x) == REALSXP) std::memcpy(REAL(copy), REAL_RO(x), n * sizeof(double));
  UNPROTECT(1);
  return copy;
}

static SparseEntry* sparse_entry_from_slots(const char* key, SEXP values_r, SEXP p_r,
                                            SEXP i_r, SEXP dim_r, bool resident) {
  const int nrow = INTEGER_RO(dim_r)[0], ncol = INTEGER_RO(dim_r)[1];
  if (nrow < 0 || ncol < 0 || XLENGTH(p_r) != (R_xlen_t)ncol + 1 ||
      XLENGTH(values_r) > INT_MAX || XLENGTH(i_r) != XLENGTH(values_r))
    Rf_error("invalid sparse slot lengths");
  const int nnz = LENGTH(values_r);
  SEXP slots = R_NilValue;
  if (resident) {
    slots = PROTECT(allocVector(VECSXP, 3));
    SET_VECTOR_ELT(slots, 0, stable_slot(values_r));
    SET_VECTOR_ELT(slots, 1, stable_slot(p_r));
    SET_VECTOR_ELT(slots, 2, stable_slot(i_r));
    values_r = VECTOR_ELT(slots, 0);
    p_r = VECTOR_ELT(slots, 1);
    i_r = VECTOR_ELT(slots, 2);
  }
  const int* p = INTEGER_RO(p_r);
  const int* i = INTEGER_RO(i_r);
  const double* values = REAL_RO(values_r);
  int bad = p[0] != 0 || p[ncol] != nnz;
  for (int col = 0; col < ncol; ++col) bad |= p[col] > p[col + 1];
  for (int j = 0; j < nnz; ++j) bad |= (unsigned)i[j] >= (unsigned)nrow;
  if (bad) Rf_error("invalid sparse column pointers or row indices");
  if (resident) R_PreserveObject(slots);
  SparseEntry* entry = new SparseEntry();
  entry->key = key;
  entry->nrow = nrow;
  entry->ncol = ncol;
  entry->nnz = nnz;
  entry->values = values;
  entry->p = p;
  entry->i = i;
  entry->slots = slots;
  if (resident) UNPROTECT(1);

  return entry;
}

static DenseEntry* dense_entry_alloc(const char* key, int nrow, int ncol, bool with_cache) {
  DenseEntry* entry = new DenseEntry();
  entry->key = key;
  entry->nrow = nrow;
  entry->ncol = ncol;
  entry->host_cache_valid = with_cache;
  if (with_cache) {
    entry->row_major_cache.assign((size_t)nrow * (size_t)ncol, 0.0f);
  }
  return entry;
}

#ifdef HAVE_METAL
static id<MTLDevice> g_device = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLComputePipelineState> g_spmm_pipeline = nil;
static id<MTLComputePipelineState> g_spmm_wide_pipeline = nil;
static id<MTLComputePipelineState> g_dense_sparse_pipeline = nil;
static id<MTLComputePipelineState> g_transpose_pipeline = nil;
static bool g_metal_initialized = false;
static bool g_metal_available = false;

static bool metal_runtime_ready();

static void dense_entry_clear_pending(DenseEntry* entry) {
  if (entry->pending_command_buffer != nil) {
    [entry->pending_command_buffer release];
    entry->pending_command_buffer = nil;
  }
}

static bool dense_entry_wait_pending(DenseEntry* entry, const char* context) {
  if (entry->pending_command_buffer == nil) {
    return true;
  }

  double start_ms = profile_start_ms();
  [entry->pending_command_buffer waitUntilCompleted];
  profile_add(&g_profile.pending_wait_ms, &g_profile.pending_wait_count, start_ms);
  if (entry->pending_command_buffer.error != nil) {
    dense_entry_clear_pending(entry);
    Rf_error("%s: Metal command buffer failed", context);
  }

  dense_entry_clear_pending(entry);
  return true;
}

static const char* metal_kernel_source =
  "#include <metal_stdlib>\n"
  "using namespace metal;\n"
  "kernel void amatrix_sparse_spmm_csr(\n"
  "  device const int* row_ptr [[buffer(0)]],\n"
  "  device const int* col_idx [[buffer(1)]],\n"
  "  device const float* values [[buffer(2)]],\n"
  "  device const float* B [[buffer(3)]],\n"
  "  device float* out [[buffer(4)]],\n"
  "  constant uint& rows [[buffer(5)]],\n"
  "  constant uint& cols [[buffer(6)]],\n"
  "  uint2 gid [[thread_position_in_grid]]) {\n"
  "    if (gid.y >= rows || gid.x >= cols) return;\n"
  "    uint row = gid.y;\n"
  "    uint col = gid.x;\n"
  "    float acc = 0.0f;\n"
  "    for (int idx = row_ptr[row]; idx < row_ptr[row + 1]; ++idx) {\n"
  "      acc += values[idx] * B[(size_t)col_idx[idx] * cols + col];\n"
  "    }\n"
  "    out[(size_t)row * cols + col] = acc;\n"
  "  }\n"
  "kernel void amatrix_sparse_spmm_wide(\n"
  "  device const int* row_ptr [[buffer(0)]],\n"
  "  device const int* col_idx [[buffer(1)]],\n"
  "  device const float* values [[buffer(2)]],\n"
  "  device const float4* B [[buffer(3)]],\n"
  "  device float4* out [[buffer(4)]],\n"
  "  constant uint& rows [[buffer(5)]],\n"
  "  constant uint& cols [[buffer(6)]],\n"
  "  uint2 gid [[thread_position_in_grid]]) {\n"
  "    if (gid.y >= rows || gid.x >= cols) return;\n"
  "    uint row = gid.y;\n"
  "    uint col = gid.x;\n"
  "    float4 acc = float4(0.0f);\n"
  "    for (int idx = row_ptr[row]; idx < row_ptr[row + 1]; ++idx) {\n"
  "      acc += values[idx] * B[(size_t)col_idx[idx] * cols + col];\n"
  "    }\n"
  "    out[(size_t)row * cols + col] = acc;\n"
  "  }\n"
  "kernel void amatrix_dense_sparse_matmul_csc(\n"
  "  device const int* col_ptr [[buffer(0)]],\n"
  "  device const int* row_idx [[buffer(1)]],\n"
  "  device const float* values [[buffer(2)]],\n"
  "  device const float* A [[buffer(3)]],\n"
  "  device float* out [[buffer(4)]],\n"
  "  constant uint& rows [[buffer(5)]],\n"
  "  constant uint& cols [[buffer(6)]],\n"
  "  constant uint& inner [[buffer(7)]],\n"
  "  uint2 gid [[thread_position_in_grid]]) {\n"
  "    if (gid.x >= rows || gid.y >= cols) return;\n"
  "    uint row = gid.x;\n"
  "    uint col = gid.y;\n"
  "    float acc = 0.0f;\n"
  "    for (int idx = col_ptr[col]; idx < col_ptr[col + 1]; ++idx) {\n"
  "      acc += A[(size_t)row * inner + row_idx[idx]] * values[idx];\n"
  "    }\n"
  "    out[(size_t)row * cols + col] = acc;\n"
  "  }\n"
  "kernel void amatrix_dense_transpose(\n"
  "  device const float* input [[buffer(0)]],\n"
  "  device float* output [[buffer(1)]],\n"
  "  constant uint& in_rows [[buffer(2)]],\n"
  "  constant uint& in_cols [[buffer(3)]],\n"
  "  uint2 gid [[thread_position_in_grid]]) {\n"
  "    if (gid.x >= in_cols || gid.y >= in_rows) return;\n"
  "    output[(size_t)gid.x * in_rows + gid.y] = input[(size_t)gid.y * in_cols + gid.x];\n"
  "  }\n";

static bool dense_entry_allocate_buffer(DenseEntry* entry) {
  if (!entry->nrow || !entry->ncol || !metal_runtime_ready()) {
    return false;
  }

  dense_entry_clear_pending(entry);
  if (entry->buffer != nil) {
    [entry->buffer release];
    entry->buffer = nil;
  }

  entry->buffer = [g_device newBufferWithLength:(size_t) entry->nrow * (size_t) entry->ncol * sizeof(float)
                                        options:MTLResourceStorageModeShared];
  return entry->buffer != nil;
}

static bool dense_entry_upload_buffer(DenseEntry* entry) {
  if (!metal_runtime_ready()) {
    return false;
  }

  double start_ms = profile_start_ms();
  size_t len = (size_t) entry->nrow * (size_t) entry->ncol;
  if (entry->row_major_cache.size() != len) {
    return false;
  }

  dense_entry_clear_pending(entry);
  if (entry->buffer != nil) {
    [entry->buffer release];
    entry->buffer = nil;
  }

  entry->buffer = [g_device newBufferWithBytes:entry->row_major_cache.data()
                                        length:len * sizeof(float)
                                       options:MTLResourceStorageModeShared];
  bool ok = entry->buffer != nil;
  profile_add(&g_profile.dense_upload_ms, &g_profile.dense_upload_count, start_ms);
  return ok;
}

static bool make_pipeline(id<MTLLibrary> library,
                          const char* function_name,
                          id<MTLComputePipelineState>* out_pipeline) {
  NSString* function_ns = [NSString stringWithUTF8String:function_name];
  id<MTLFunction> function = [library newFunctionWithName:function_ns];
  if (function == nil) {
    return false;
  }

  NSError* metal_error = nil;
  *out_pipeline = [g_device newComputePipelineStateWithFunction:function error:&metal_error];
  [function release];
  return *out_pipeline != nil && metal_error == nil;
}

static bool metal_runtime_ready() {
  if (g_metal_initialized) {
    return g_metal_available;
  }

  g_metal_initialized = true;
  @autoreleasepool {
    g_device = MTLCreateSystemDefaultDevice();
    if (g_device == nil) {
      g_metal_available = false;
      return false;
    }
    [g_device retain];

    g_queue = [g_device newCommandQueue];
    if (g_queue == nil) {
      g_metal_available = false;
      return false;
    }

    NSString* source = [NSString stringWithUTF8String:metal_kernel_source];
    NSError* metal_error = nil;
    id<MTLLibrary> library = [g_device newLibraryWithSource:source options:nil error:&metal_error];
    if (library == nil || metal_error != nil) {
      if (library != nil) {
        [library release];
      }
      g_metal_available = false;
      return false;
    }

    bool ok = make_pipeline(library, "amatrix_sparse_spmm_csr", &g_spmm_pipeline) &&
      make_pipeline(library, "amatrix_sparse_spmm_wide", &g_spmm_wide_pipeline) &&
      make_pipeline(library, "amatrix_dense_sparse_matmul_csc", &g_dense_sparse_pipeline) &&
      make_pipeline(library, "amatrix_dense_transpose", &g_transpose_pipeline);
    [library release];
    if (!ok) {
      g_metal_available = false;
      return false;
    }

    g_metal_available = true;
    return true;
  }
}

// Disjoint contiguous column ranges give each worker its own segment of
// every output row. Prefix sums in column order preserve the scalar order
// exactly. Neither pass calls R or accesses the Metal API.
struct RowIndex {
  const SparseEntry& x;
  size_t parts;
  int* offsets;
  int* idx;
  float* values;

  static void count(void* context, size_t part) {
    auto& a = *static_cast<RowIndex*>(context);
    const auto& x = a.x;
    const int begin = x.p[part * x.ncol / a.parts];
    const int end = x.p[(part + 1) * x.ncol / a.parts];
    int* offsets = a.offsets + part * x.nrow;
    for (int j = begin; j < end; ++j) ++offsets[x.i[j]];
  }

  static void scatter(void* context, size_t part) {
    auto& a = *static_cast<RowIndex*>(context);
    const auto& x = a.x;
    const int end = (part + 1) * x.ncol / a.parts;
    int* offsets = a.offsets + part * x.nrow;
    for (int col = part * x.ncol / a.parts; col < end; ++col) {
      for (int j = x.p[col]; j < x.p[col + 1]; ++j) {
        const int pos = offsets[x.i[j]]++;
        a.idx[pos] = col;
        a.values[pos] = (float)x.values[j];
      }
    }
  }
};

static void build_row_index(const SparseEntry& x, int* ptr, int* idx, float* values) {
  // Bound temporary memory on very tall or lightly populated inputs.
  if (x.nnz >= 262144 && x.ncol >= 64 && x.nrow <= std::min(65536, x.nnz / 8) &&
      !getenv("_R_CHECK_LIMIT_CORES_")) {
    const size_t parts = x.nnz >= 524288 ? 6 : 4;
    std::vector<int> offsets(parts * x.nrow, 0);
    RowIndex job{x, parts, offsets.data(), idx, values};
    dispatch_apply_f(parts, DISPATCH_APPLY_AUTO, &job, RowIndex::count);
    int dest = 0;
    for (int row = 0; row < x.nrow; ++row) {
      ptr[row] = dest;
      for (size_t part = 0; part < parts; ++part) {
        int& count = offsets[part * x.nrow + row];
        int n = count;
        count = dest;
        dest += n;
      }
    }
    ptr[x.nrow] = dest;
    dispatch_apply_f(parts, DISPATCH_APPLY_AUTO, &job, RowIndex::scatter);
    return;
  }
  // Use row starts as cursors and restore them after the scalar scatter.
  std::fill(ptr, ptr + x.nrow + 1, 0);
  RowIndex job{x, 1, ptr + 1, idx, values};
  RowIndex::count(&job, 0);
  for (int row = 0; row < x.nrow; ++row) ptr[row + 1] += ptr[row];
  job.offsets = ptr;
  RowIndex::scatter(&job, 0);
  std::memmove(ptr + 1, ptr, (size_t)x.nrow * sizeof(int));
  ptr[0] = 0;
}

// Keep R's CSC layout for transposed or right-hand sparse products.
// Build the row index only if a left-hand product needs it. Both layouts
// are immutable for the lifetime of the key and are shared across calls.
static bool sparse_entry_upload_buffers(SparseEntry* entry, bool use_csc) {
  if (!entry->nnz || !metal_runtime_ready()) return false;
  auto& b = use_csc ? entry->csc : entry->csr;
  if (b.ptr != nil) {
    if (g_profile_enabled) ++g_profile.sparse_upload_reuse_count;
    return true;
  }
  double start_ms = profile_start_ms();
  const size_t outer = use_csc ? entry->ncol : entry->nrow;
  const size_t nnz = entry->nnz;
  b.ptr = [g_device newBufferWithLength:(outer + 1) * sizeof(int)
                                options:MTLResourceStorageModeShared];
  b.idx = [g_device newBufferWithLength:nnz * sizeof(int)
                                options:MTLResourceStorageModeShared];
  b.values = [g_device newBufferWithLength:nnz * sizeof(float)
                                   options:MTLResourceStorageModeShared];
  if (b.ptr == nil || b.idx == nil || b.values == nil) {
    b.clear();
    return false;
  }

  int* ptr = static_cast<int*>([b.ptr contents]);
  int* idx = static_cast<int*>([b.idx contents]);
  float* values = static_cast<float*>([b.values contents]);
  if (use_csc) {
    std::memcpy(ptr, entry->p, (outer + 1) * sizeof(int));
    std::memcpy(idx, entry->i, nnz * sizeof(int));
    for (size_t j = 0; j < nnz; ++j) values[j] = (float)entry->values[j];
  } else {
    build_row_index(*entry, ptr, idx, values);
  }
  profile_add(&g_profile.sparse_upload_ms, &g_profile.sparse_upload_count, start_ms);
  return true;
}

static bool run_spmm_pipeline(const SparseEntry* sparse,
                              const DenseEntry* dense,
                              DenseEntry* out,
                              bool trans_lhs,
                              bool wait_for_completion) {
  if (!metal_runtime_ready() ||
      dense->buffer == nil ||
      out->buffer == nil) {
    return false;
  }

  const auto& b = trans_lhs ? sparse->csc : sparse->csr;
  if (b.ptr == nil || b.idx == nil || b.values == nil) {
    return false;
  }

  uint32_t rows = (uint32_t) out->nrow;
  uint32_t cols = (uint32_t) out->ncol;
  // The CSR of X and CSC of X' use the same traversal. When the stride
  // permits vector loads, reuse each sparse index for four output columns.
  const bool wide = cols >= 32 && cols % 4 == 0;
  if (wide) cols /= 4;
  id<MTLComputePipelineState> pipeline = wide ? g_spmm_wide_pipeline : g_spmm_pipeline;
  if (pipeline == nil) {
    return false;
  }

  @autoreleasepool {
    double submit_start_ms = profile_start_ms();
    id<MTLCommandBuffer> command_buffer = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:b.ptr offset:0 atIndex:0];
    [encoder setBuffer:b.idx offset:0 atIndex:1];
    [encoder setBuffer:b.values offset:0 atIndex:2];
    [encoder setBuffer:dense->buffer offset:0 atIndex:3];
    [encoder setBuffer:out->buffer offset:0 atIndex:4];
    [encoder setBytes:&rows length:sizeof(uint32_t) atIndex:5];
    [encoder setBytes:&cols length:sizeof(uint32_t) atIndex:6];

    // Adjacent lanes traverse one sparse row together and access adjacent
    // columns of the dense row. Pack multiple short rows into a SIMD group.
    MTLSize grid = MTLSizeMake(cols, rows, 1);
    NSUInteger tg_width = pipeline.threadExecutionWidth;
    while (tg_width > cols && tg_width > 1) tg_width /= 2;
    const NSUInteger total = std::min<NSUInteger>(2 * pipeline.threadExecutionWidth,
                                                  pipeline.maxTotalThreadsPerThreadgroup);
    const NSUInteger tg_height = std::max<NSUInteger>(1, total / tg_width);
    MTLSize threadgroup = MTLSizeMake(tg_width, tg_height, 1);
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup];
    [encoder endEncoding];

    [command_buffer commit];
    profile_add(&g_profile.spmm_submit_ms, &g_profile.spmm_submit_count, submit_start_ms);
    if (wait_for_completion) {
      double wait_start_ms = profile_start_ms();
      [command_buffer waitUntilCompleted];
      profile_add(&g_profile.spmm_wait_ms, &g_profile.spmm_wait_count, wait_start_ms);
      if (command_buffer.error != nil) {
        Rf_error("spmm: Metal command buffer failed");
      }
      dense_entry_clear_pending(out);
    } else {
      dense_entry_clear_pending(out);
      out->pending_command_buffer = [command_buffer retain];
    }
  }

  out->host_cache_valid = false;
  return true;
}

static bool run_dense_sparse_pipeline(const DenseEntry* dense,
                                      const SparseEntry* sparse,
                                      DenseEntry* out,
                                      bool wait_for_completion) {
  if (!metal_runtime_ready() ||
      dense->buffer == nil ||
      out->buffer == nil ||
      g_dense_sparse_pipeline == nil ||
      sparse->csc.ptr == nil ||
      sparse->csc.idx == nil ||
      sparse->csc.values == nil) {
    return false;
  }

  uint32_t rows = (uint32_t) out->nrow;
  uint32_t cols = (uint32_t) out->ncol;
  uint32_t inner = (uint32_t) dense->ncol;

  @autoreleasepool {
    double submit_start_ms = profile_start_ms();
    id<MTLCommandBuffer> command_buffer = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:g_dense_sparse_pipeline];
    [encoder setBuffer:sparse->csc.ptr offset:0 atIndex:0];
    [encoder setBuffer:sparse->csc.idx offset:0 atIndex:1];
    [encoder setBuffer:sparse->csc.values offset:0 atIndex:2];
    [encoder setBuffer:dense->buffer offset:0 atIndex:3];
    [encoder setBuffer:out->buffer offset:0 atIndex:4];
    [encoder setBytes:&rows length:sizeof(uint32_t) atIndex:5];
    [encoder setBytes:&cols length:sizeof(uint32_t) atIndex:6];
    [encoder setBytes:&inner length:sizeof(uint32_t) atIndex:7];

    MTLSize grid = MTLSizeMake((NSUInteger) out->nrow, (NSUInteger) out->ncol, 1);
    NSUInteger tg_width = 8;
    NSUInteger tg_height = 8;
    if (g_dense_sparse_pipeline.maxTotalThreadsPerThreadgroup < tg_width * tg_height) {
      tg_height = std::max<NSUInteger>(1, g_dense_sparse_pipeline.maxTotalThreadsPerThreadgroup / tg_width);
    }
    MTLSize threadgroup = MTLSizeMake(tg_width, tg_height, 1);
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup];
    [encoder endEncoding];

    [command_buffer commit];
    profile_add(&g_profile.dense_sparse_submit_ms, &g_profile.dense_sparse_submit_count, submit_start_ms);
    if (wait_for_completion) {
      double wait_start_ms = profile_start_ms();
      [command_buffer waitUntilCompleted];
      profile_add(&g_profile.dense_sparse_wait_ms, &g_profile.dense_sparse_wait_count, wait_start_ms);
      if (command_buffer.error != nil) {
        Rf_error("dense_sparse_matmul: Metal command buffer failed");
      }
      dense_entry_clear_pending(out);
    } else {
      dense_entry_clear_pending(out);
      out->pending_command_buffer = [command_buffer retain];
    }
  }

  out->host_cache_valid = false;
  return true;
}

static bool run_transpose_pipeline(const DenseEntry* input,
                                   DenseEntry* out,
                                   bool wait_for_completion) {
  if (!metal_runtime_ready() || input->buffer == nil || out->buffer == nil || g_transpose_pipeline == nil) {
    return false;
  }

  uint32_t in_rows = (uint32_t) input->nrow;
  uint32_t in_cols = (uint32_t) input->ncol;

  @autoreleasepool {
    double submit_start_ms = profile_start_ms();
    id<MTLCommandBuffer> command_buffer = [g_queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
    [encoder setComputePipelineState:g_transpose_pipeline];
    [encoder setBuffer:input->buffer offset:0 atIndex:0];
    [encoder setBuffer:out->buffer offset:0 atIndex:1];
    [encoder setBytes:&in_rows length:sizeof(uint32_t) atIndex:2];
    [encoder setBytes:&in_cols length:sizeof(uint32_t) atIndex:3];

    MTLSize grid = MTLSizeMake((NSUInteger) input->ncol, (NSUInteger) input->nrow, 1);
    NSUInteger tg_width = 8;
    NSUInteger tg_height = 8;
    if (g_transpose_pipeline.maxTotalThreadsPerThreadgroup < tg_width * tg_height) {
      tg_height = std::max<NSUInteger>(1, g_transpose_pipeline.maxTotalThreadsPerThreadgroup / tg_width);
    }
    MTLSize threadgroup = MTLSizeMake(tg_width, tg_height, 1);
    [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup];
    [encoder endEncoding];

    [command_buffer commit];
    profile_add(&g_profile.transpose_submit_ms, &g_profile.transpose_submit_count, submit_start_ms);
    if (wait_for_completion) {
      double wait_start_ms = profile_start_ms();
      [command_buffer waitUntilCompleted];
      profile_add(&g_profile.transpose_wait_ms, &g_profile.transpose_wait_count, wait_start_ms);
      if (command_buffer.error != nil) {
        Rf_error("transpose_resident: Metal command buffer failed");
      }
      dense_entry_clear_pending(out);
    } else {
      dense_entry_clear_pending(out);
      out->pending_command_buffer = [command_buffer retain];
    }
  }

  out->host_cache_valid = false;
  return true;
}
#endif

// A shared Metal buffer already is CPU-accessible storage. Write into it
// directly, retaining a separate host vector only for the CPU fallback.
static DenseEntry* dense_entry_from_matrix(const char* key, SEXP x_r) {
  const bool dense = Rf_isS4(x_r) && Rf_inherits(x_r, "dgeMatrix");
  SEXP dim = getAttrib(x_r, dense ? install("Dim") : R_DimSymbol);
  if (dense) x_r = getAttrib(x_r, install("x"));
  if (!isReal(x_r) || TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2 ||
      INTEGER(dim)[0] < 0 || INTEGER(dim)[1] < 0 ||
      static_cast<double>(INTEGER(dim)[0]) * INTEGER(dim)[1] != XLENGTH(x_r)) {
    Rf_error("dense_store: expected numeric matrix");
  }
  const int nr = INTEGER(dim)[0], nc = INTEGER(dim)[1];
  const double* src = REAL_RO(x_r);
#ifdef HAVE_METAL
  if (metal_runtime_ready()) {
    double start_ms = profile_start_ms();
    DenseEntry* entry = dense_entry_alloc(key, nr, nc, false);
    if (dense_entry_allocate_buffer(entry)) {
      transpose_cast(static_cast<float*>([entry->buffer contents]), src, nr, nc);
      profile_add(&g_profile.dense_upload_ms, &g_profile.dense_upload_count, start_ms);
      return entry;
    }
    delete entry;
  }
#endif
  DenseEntry* entry = dense_entry_alloc(key, nr, nc, true);
  transpose_cast(entry->row_major_cache.data(), src, nr, nc);
  return entry;
}

static const float* dense_entry_data(DenseEntry* entry) {
  if (entry->host_cache_valid) return entry->row_major_cache.data();
#ifdef HAVE_METAL
  if (entry->buffer != nil) {
    dense_entry_wait_pending(entry, "resident_materialize");
    return static_cast<const float*>([entry->buffer contents]);
  }
#endif
  Rf_error("resident_materialize: dense key not materializable");
}

static SEXP dense_entry_materialize_sexp(DenseEntry* entry, bool matrix = true) {
  double start_ms = profile_start_ms();
  SEXP out = PROTECT(matrix ? allocMatrix(REALSXP, entry->nrow, entry->ncol) :
                     allocVector(REALSXP, (R_xlen_t)entry->nrow * entry->ncol));
  transpose_cast(REAL(out), dense_entry_data(entry), entry->ncol, entry->nrow);
  profile_add(&g_profile.materialize_ms, &g_profile.materialize_count, start_ms);
  UNPROTECT(1);
  return out;
}

// Retain the entry, never a registry key. A Matrix slot may escape the
// wrapper, and the same key can be dropped or reused before its first read.
static R_altrep_class_t metal_result_class;

static void metal_view_release(SEXP ref) {
  auto held = static_cast<DenseRef*>(R_ExternalPtrAddr(ref));
  R_ClearExternalPtr(ref);
  delete held;
}

static R_xlen_t metal_view_length(SEXP x) {
  return static_cast<R_xlen_t>(REAL_ELT(R_ExternalPtrProtected(R_altrep_data1(x)), 0));
}

static SEXP metal_view_data(SEXP x) {
  SEXP data = R_altrep_data2(x);
  if (data != R_NilValue) return data;
  SEXP ref = R_altrep_data1(x);
  auto held = static_cast<DenseRef*>(R_ExternalPtrAddr(ref));
  if (!held) Rf_error("Metal result is no longer available");
  data = PROTECT(dense_entry_materialize_sexp(held->get(), false));
  R_set_altrep_data2(x, data);
  metal_view_release(ref);
  UNPROTECT(1);
  return data;
}

static double metal_view_element(SEXP x, R_xlen_t i) {
  return REAL_ELT(metal_view_data(x), i);
}

static R_xlen_t metal_view_region(SEXP x, R_xlen_t i, R_xlen_t n, double* buf) {
  const R_xlen_t len = metal_view_length(x);
  if (i < 0 || i >= len || n <= 0) return 0;
  n = std::min(n, len - i);
  std::memcpy(buf, REAL_RO(metal_view_data(x)) + i, (size_t)n * sizeof(double));
  return n;
}

static void* metal_view_pointer(SEXP x, Rboolean) {
  return REAL(metal_view_data(x));
}

static const void* metal_view_pointer_or_null(SEXP x) {
  SEXP data = R_altrep_data2(x);
  return data == R_NilValue ? nullptr : REAL_RO(data);
}

static DenseEntry* dense_entry_transpose_host(const char* out_key, DenseEntry* input) {
  const float* src = dense_entry_data(input);
  DenseEntry* out = dense_entry_alloc(out_key, input->ncol, input->nrow, true);
  transpose_cast(out->row_major_cache.data(), src, input->ncol, input->nrow);
  return out;
}

static DenseEntry* sparse_spmm_host_entry(const char* out_key,
                                          const SparseEntry* sparse,
                                          DenseEntry* dense,
                                          bool trans_lhs) {
  int expected_rows = trans_lhs ? sparse->nrow : sparse->ncol;
  if (dense->nrow != expected_rows) {
    Rf_error("spmm_resident_key: dimension mismatch");
  }

  std::vector<double> b_col_major((size_t) dense->nrow * (size_t) dense->ncol);
  transpose_cast(b_col_major.data(), dense_entry_data(dense), dense->ncol, dense->nrow);

  int out_nrow = trans_lhs ? sparse->ncol : sparse->nrow;
  DenseEntry* out = dense_entry_alloc(out_key, out_nrow, dense->ncol, true);
  std::vector<double> out_col_major((size_t) out_nrow * (size_t) dense->ncol);
  spmm_cpu_compute(out_col_major.data(),
                   sparse->values,
                   sparse->i,
                   sparse->p,
                   sparse->nrow,
                   sparse->ncol,
                   b_col_major.data(),
                   dense->nrow,
                   dense->ncol,
                   trans_lhs);
  transpose_cast(out->row_major_cache.data(), out_col_major.data(), out_nrow, dense->ncol);

#ifdef HAVE_METAL
  if (metal_runtime_ready()) {
    dense_entry_upload_buffer(out);
  }
#endif

  return out;
}

static DenseEntry* dense_sparse_host_entry(const char* out_key,
                                           DenseEntry* dense,
                                           const SparseEntry* sparse) {
  const float* src = dense_entry_data(dense);
  if (dense->ncol != sparse->nrow) {
    Rf_error("dense_sparse_matmul: dimension mismatch");
  }

  DenseEntry* out = dense_entry_alloc(out_key, dense->nrow, sparse->ncol, true);
  std::fill(out->row_major_cache.begin(), out->row_major_cache.end(), 0.0f);

  for (int col = 0; col < sparse->ncol; ++col) {
    for (int sp = sparse->p[(size_t) col]; sp < sparse->p[(size_t) col + 1U]; ++sp) {
      int inner = sparse->i[(size_t) sp];
      float value = (float)sparse->values[(size_t) sp];
      for (int row = 0; row < dense->nrow; ++row) {
        out->row_major_cache[(size_t) row * (size_t) sparse->ncol + (size_t) col] +=
          src[(size_t) row * (size_t) dense->ncol + (size_t) inner] * value;
      }
    }
  }

#ifdef HAVE_METAL
  if (metal_runtime_ready()) {
    dense_entry_upload_buffer(out);
  }
#endif

  return out;
}

static int last_spmm_gpu = -1;

extern "C" SEXP amatrix_metal_last_spmm_gpu_bridge(void) {
  return ScalarLogical(last_spmm_gpu < 0 ? NA_LOGICAL : last_spmm_gpu);
}

static SEXP sparse_spmm_direct(SparseEntry* entry, SEXP b_r, bool trans_lhs) {
  DenseEntry* dense = dense_entry_from_matrix("bridge_rhs", b_r);
#ifdef HAVE_METAL
  bool gpu_ready = dense->buffer != nil &&
    sparse_entry_upload_buffers(entry, trans_lhs);
  if (gpu_ready) {
    DenseEntry* out = dense_entry_alloc("bridge_out",
                                        trans_lhs ? entry->ncol : entry->nrow,
                                        dense->ncol,
                                        false);
    if (dense_entry_allocate_buffer(out) &&
        run_spmm_pipeline(entry, dense, out, trans_lhs, true)) {
      last_spmm_gpu = 1;
      SEXP out_r = PROTECT(dense_entry_materialize_sexp(out));
      delete dense;
      delete out;
      UNPROTECT(1);
      return out_r;
    }
    delete out;
  }
#endif

  last_spmm_gpu = 0;
  DenseEntry* out = sparse_spmm_host_entry("bridge_out", entry, dense, trans_lhs);
  delete dense;
  if (out == nullptr) {
    Rf_error("spmm: failed host fallback");
  }
  SEXP out_r = PROTECT(dense_entry_materialize_sexp(out));
  delete out;
  UNPROTECT(1);
  return out_r;
}

static SEXP make_bridge_info() {
  SEXP out = PROTECT(allocVector(VECSXP, 3));
  SEXP names = PROTECT(allocVector(STRSXP, 3));
  SET_STRING_ELT(names, 0, mkChar("compiled"));
  SET_STRING_ELT(names, 1, mkChar("native"));
  SET_STRING_ELT(names, 2, mkChar("engine"));
  setAttrib(out, R_NamesSymbol, names);
#ifdef HAVE_METAL
  SET_VECTOR_ELT(out, 0, ScalarLogical(1));
  SET_VECTOR_ELT(out, 1, ScalarLogical(metal_runtime_ready() ? 1 : 0));
  SET_VECTOR_ELT(out, 2, mkString(metal_runtime_ready() ? "metal-runtime" : "metal-unavailable"));
#else
  SET_VECTOR_ELT(out, 0, ScalarLogical(0));
  SET_VECTOR_ELT(out, 1, ScalarLogical(0));
  SET_VECTOR_ELT(out, 2, mkString("mock-metal-bridge"));
#endif
  UNPROTECT(2);
  return out;
}

static void set_profile_metric(SEXP values, SEXP names, int idx, const char* name, double value) {
  REAL(values)[idx] = value;
  SET_STRING_ELT(names, idx, mkChar(name));
}

static SEXP make_profile_info() {
  const int n = 25;
  SEXP out = PROTECT(allocVector(REALSXP, n));
  SEXP names = PROTECT(allocVector(STRSXP, n));
  int idx = 0;

  set_profile_metric(out, names, idx++, "enabled", g_profile_enabled ? 1.0 : 0.0);
  set_profile_metric(out, names, idx++, "sparse_upload_ms", g_profile.sparse_upload_ms);
  set_profile_metric(out, names, idx++, "sparse_upload_count", (double) g_profile.sparse_upload_count);
  set_profile_metric(out, names, idx++, "sparse_upload_reuse_count", (double) g_profile.sparse_upload_reuse_count);
  set_profile_metric(out, names, idx++, "dense_upload_ms", g_profile.dense_upload_ms);
  set_profile_metric(out, names, idx++, "dense_upload_count", (double) g_profile.dense_upload_count);
  set_profile_metric(out, names, idx++, "spmm_submit_ms", g_profile.spmm_submit_ms);
  set_profile_metric(out, names, idx++, "spmm_submit_count", (double) g_profile.spmm_submit_count);
  set_profile_metric(out, names, idx++, "spmm_wait_ms", g_profile.spmm_wait_ms);
  set_profile_metric(out, names, idx++, "spmm_wait_count", (double) g_profile.spmm_wait_count);
  set_profile_metric(out, names, idx++, "dense_sparse_submit_ms", g_profile.dense_sparse_submit_ms);
  set_profile_metric(out, names, idx++, "dense_sparse_submit_count", (double) g_profile.dense_sparse_submit_count);
  set_profile_metric(out, names, idx++, "dense_sparse_wait_ms", g_profile.dense_sparse_wait_ms);
  set_profile_metric(out, names, idx++, "dense_sparse_wait_count", (double) g_profile.dense_sparse_wait_count);
  set_profile_metric(out, names, idx++, "transpose_submit_ms", g_profile.transpose_submit_ms);
  set_profile_metric(out, names, idx++, "transpose_submit_count", (double) g_profile.transpose_submit_count);
  set_profile_metric(out, names, idx++, "transpose_wait_ms", g_profile.transpose_wait_ms);
  set_profile_metric(out, names, idx++, "transpose_wait_count", (double) g_profile.transpose_wait_count);
  set_profile_metric(out, names, idx++, "pending_wait_ms", g_profile.pending_wait_ms);
  set_profile_metric(out, names, idx++, "pending_wait_count", (double) g_profile.pending_wait_count);
  set_profile_metric(out, names, idx++, "materialize_ms", g_profile.materialize_ms);
  set_profile_metric(out, names, idx++, "materialize_count", (double) g_profile.materialize_count);
  set_profile_metric(out, names, idx++, "sparse_resident_count", (double) sparse_registry.size());
  set_profile_metric(out, names, idx++, "dense_resident_count", (double) dense_registry.size());
  set_profile_metric(out, names, idx++, "profile_schema_version", 1.0);

  setAttrib(out, R_NamesSymbol, names);
  UNPROTECT(2);
  return out;
}

}  // namespace

extern "C" void amatrix_metal_clear_sparse(void) {
  for (auto& pair : sparse_registry) delete pair.second;
  sparse_registry.clear();
}

extern "C" SEXP amatrix_metal_native_available_bridge(void) {
#ifdef HAVE_METAL
  return ScalarLogical(metal_runtime_ready() ? 1 : 0);
#else
  return ScalarLogical(0);
#endif
}

extern "C" SEXP amatrix_metal_bridge_info_bridge(void) {
  return make_bridge_info();
}

extern "C" SEXP amatrix_metal_profile_set_enabled_bridge(SEXP enabled_r) {
  g_profile_enabled = Rf_asLogical(enabled_r) == TRUE;
  return ScalarLogical(g_profile_enabled ? 1 : 0);
}

extern "C" SEXP amatrix_metal_profile_reset_bridge(void) {
  g_profile = ProfileCounters();
  return ScalarLogical(1);
}

extern "C" SEXP amatrix_metal_profile_bridge(void) {
  return make_profile_info();
}

extern "C" SEXP amatrix_metal_sparse_store_bridge(SEXP key_r, SEXP values_r, SEXP p_r, SEXP i_r, SEXP dim_r) {
  if (!isString(key_r) || LENGTH(key_r) != 1) {
    Rf_error("sparse_store: key must be a scalar character");
  }
  if (!isReal(values_r) || TYPEOF(p_r) != INTSXP || TYPEOF(i_r) != INTSXP ||
      TYPEOF(dim_r) != INTSXP || LENGTH(dim_r) != 2) {
    Rf_error("sparse_store: invalid sparse slots");
  }

  const char* key = CHAR(asChar(key_r));
  // Wait for the first product to tell us whether to upload CSR or CSC.
  SparseEntry* entry = sparse_entry_from_slots(key, values_r, p_r, i_r, dim_r, true);

  sparse_registry_drop(key);
  sparse_registry[std::string(key)] = entry;
  return ScalarLogical(1);
}

extern "C" SEXP amatrix_metal_sparse_has_bridge(SEXP key_r) {
  if (!isString(key_r) || LENGTH(key_r) != 1) {
    return ScalarLogical(0);
  }
  return ScalarLogical(sparse_registry_find(CHAR(asChar(key_r))) != nullptr);
}

extern "C" SEXP amatrix_metal_sparse_drop_bridge(SEXP key_r) {
  if (isString(key_r) && LENGTH(key_r) == 1) {
    sparse_registry_drop(CHAR(asChar(key_r)));
  }
  return ScalarLogical(1);
}

extern "C" void amatrix_metal_init_views(DllInfo* dll) {
  metal_result_class = R_make_altreal_class("resident_result", "amatrix.metal", dll);
  R_set_altrep_Length_method(metal_result_class, metal_view_length);
  R_set_altreal_Elt_method(metal_result_class, metal_view_element);
  R_set_altreal_Get_region_method(metal_result_class, metal_view_region);
  R_set_altvec_Dataptr_method(metal_result_class, metal_view_pointer);
  R_set_altvec_Dataptr_or_null_method(metal_result_class, metal_view_pointer_or_null);
  // Use default serialization to write the numeric data, never a device reference.
}

extern "C" SEXP amatrix_metal_resident_view_bridge(SEXP key, SEXP dim) {
  if (TYPEOF(key) != STRSXP || XLENGTH(key) != 1 || TYPEOF(dim) != INTSXP ||
      XLENGTH(dim) != 2 || INTEGER(dim)[0] < 0 || INTEGER(dim)[1] < 0 ||
      (double) INTEGER(dim)[0] * INTEGER(dim)[1] > R_XLEN_T_MAX)
    Rf_error("invalid Metal view arguments");
  SEXP len = PROTECT(ScalarReal((double) INTEGER(dim)[0] * INTEGER(dim)[1]));
  SEXP ref = PROTECT(R_MakeExternalPtr(nullptr, R_NilValue, len));
  R_RegisterCFinalizerEx(ref, metal_view_release, TRUE);
  auto it = dense_registry.find(CHAR(STRING_ELT(key, 0)));
  if (it == dense_registry.end()) Rf_error("Metal result key not found");
  DenseEntry* entry = it->second.get();
  if (entry->nrow != INTEGER(dim)[0] || entry->ncol != INTEGER(dim)[1])
    Rf_error("unexpected Metal result shape");
#ifdef HAVE_METAL
  // Report a failed command at the operation, even if no host read follows.
  dense_entry_wait_pending(entry, "resident_view");
#endif
  R_SetExternalPtrAddr(ref, new DenseRef(it->second));
  SEXP view = R_new_altrep(metal_result_class, ref, R_NilValue);
  UNPROTECT(2);
  return view;
}

extern "C" SEXP amatrix_metal_dense_store_bridge(SEXP key_r, SEXP x_r) {
  if (!isString(key_r) || LENGTH(key_r) != 1) {
    Rf_error("dense_store: key must be a scalar character");
  }

  const char* key = CHAR(asChar(key_r));
  // The R view and registry can share an immutable result. Once R has
  // read the slot, or replaced the shape, its host layout is authoritative.
  if (Rf_isS4(x_r) && Rf_inherits(x_r, "dgeMatrix")) {
    SEXP data = getAttrib(x_r, install("x"));
    SEXP dim = getAttrib(x_r, install("Dim"));
    if (ALTREP(data) && R_altrep_inherits(data, metal_result_class) &&
        R_altrep_data2(data) == R_NilValue && TYPEOF(dim) == INTSXP && XLENGTH(dim) == 2) {
      const int nr = INTEGER(dim)[0], nc = INTEGER(dim)[1];
      auto* held = static_cast<DenseRef*>(R_ExternalPtrAddr(R_altrep_data1(data)));
      if (held && *held && (*held)->nrow == nr && (*held)->ncol == nc) {
        dense_registry[key] = *held;
        return ScalarLogical(1);
      }
    }
  }
  DenseEntry* entry = dense_entry_from_matrix(key, x_r);
  dense_registry_store(key, entry);
  return ScalarLogical(1);
}

extern "C" SEXP amatrix_metal_dense_has_bridge(SEXP key_r) {
  if (!isString(key_r) || LENGTH(key_r) != 1) {
    return ScalarLogical(0);
  }
  return ScalarLogical(dense_registry_find(CHAR(asChar(key_r))) != nullptr);
}

extern "C" SEXP amatrix_metal_dense_drop_bridge(SEXP key_r) {
  if (isString(key_r) && LENGTH(key_r) == 1) {
    dense_registry_drop(CHAR(asChar(key_r)));
  }
  return ScalarLogical(1);
}

extern "C" SEXP amatrix_metal_dense_materialize_bridge(SEXP key_r) {
  if (!isString(key_r) || LENGTH(key_r) != 1) {
    Rf_error("resident_materialize: invalid dense key");
  }

  DenseEntry* entry = dense_registry_find(CHAR(asChar(key_r)));
  if (entry == nullptr) {
    Rf_error("resident_materialize: dense key not found");
  }
  return dense_entry_materialize_sexp(entry);
}

extern "C" SEXP amatrix_metal_spmm_bridge(SEXP values_r, SEXP p_r, SEXP i_r, SEXP dim_r, SEXP b_r, SEXP trans_lhs_r) {
  if (!isReal(values_r) || TYPEOF(p_r) != INTSXP || TYPEOF(i_r) != INTSXP ||
      TYPEOF(dim_r) != INTSXP || LENGTH(dim_r) != 2 || !isReal(b_r) || !isMatrix(b_r)) {
    Rf_error("spmm: invalid arguments");
  }

  const bool trans_lhs = asLogical(trans_lhs_r);
  if (Rf_nrows(b_r) != INTEGER(dim_r)[trans_lhs ? 0 : 1]) {
    Rf_error("spmm: dimension mismatch");
  }
  SparseEntry* entry = sparse_entry_from_slots("bridge", values_r, p_r, i_r, dim_r, false);

  SEXP out = PROTECT(sparse_spmm_direct(entry, b_r, trans_lhs));
  delete entry;
  UNPROTECT(1);
  return out;
}

extern "C" SEXP amatrix_metal_spmm_resident_bridge(SEXP key_r, SEXP b_r, SEXP trans_lhs_r) {
  if (!isString(key_r) || LENGTH(key_r) != 1 || !isReal(b_r) || !isMatrix(b_r)) {
    Rf_error("spmm_resident: invalid arguments");
  }

  const bool trans_lhs = asLogical(trans_lhs_r);
  SparseEntry* entry = sparse_registry_find(CHAR(asChar(key_r)));
  if (entry == nullptr) {
    Rf_error("spmm_resident: sparse key not found");
  }
  if (Rf_nrows(b_r) != (trans_lhs ? entry->nrow : entry->ncol)) {
    Rf_error("spmm_resident: dimension mismatch");
  }

  return sparse_spmm_direct(entry, b_r, trans_lhs);
}

extern "C" SEXP amatrix_metal_spmm_resident_key_bridge(SEXP sp_key_r,
                                                       SEXP y_key_r,
                                                       SEXP out_key_r,
                                                       SEXP trans_lhs_r,
                                                       SEXP defer_r) {
  if (!isString(sp_key_r) || LENGTH(sp_key_r) != 1 ||
      !isString(y_key_r) || LENGTH(y_key_r) != 1 ||
      !isString(out_key_r) || LENGTH(out_key_r) != 1) {
    Rf_error("spmm_resident_key: invalid arguments");
  }

  const bool trans_lhs = asLogical(trans_lhs_r);
  const bool defer = asLogical(defer_r);
  const char* sp_key = CHAR(asChar(sp_key_r));
  const char* y_key = CHAR(asChar(y_key_r));
  const char* out_key = CHAR(asChar(out_key_r));

  SparseEntry* sparse = sparse_registry_find(sp_key);
  if (sparse == nullptr) {
    Rf_error("spmm_resident_key: sparse key not found");
  }
  DenseEntry* dense = dense_registry_find(y_key);
  if (dense == nullptr) {
    Rf_error("spmm_resident_key: dense rhs key not found");
  }

  int expected_rows = trans_lhs ? sparse->nrow : sparse->ncol;
  if (dense->nrow != expected_rows) {
    Rf_error("spmm_resident_key: dimension mismatch");
  }

  DenseEntry* out = dense_entry_alloc(out_key,
                                      trans_lhs ? sparse->ncol : sparse->nrow,
                                      dense->ncol,
                                      false);

#ifdef HAVE_METAL
  bool gpu_ready = metal_runtime_ready() &&
    sparse_entry_upload_buffers(sparse, trans_lhs) &&
    dense->buffer != nil;
  if (gpu_ready && dense_entry_allocate_buffer(out) &&
      run_spmm_pipeline(sparse, dense, out, trans_lhs, !defer)) {
    last_spmm_gpu = 1;
    dense_registry_store(out_key, out);
    if (defer) {
      return R_NilValue;
    }
    return dense_entry_materialize_sexp(out);
  }
#endif

  delete out;
  last_spmm_gpu = 0;
  out = sparse_spmm_host_entry(out_key, sparse, dense, trans_lhs);
  if (out == nullptr) {
    Rf_error("spmm_resident_key: failed host fallback");
  }
  dense_registry_store(out_key, out);
  if (defer) {
    return R_NilValue;
  }
  return dense_entry_materialize_sexp(out);
}

extern "C" SEXP amatrix_metal_dense_sparse_matmul_resident_key_bridge(SEXP x_key_r,
                                                                      SEXP sp_key_r,
                                                                      SEXP out_key_r,
                                                                      SEXP defer_r) {
  if (!isString(x_key_r) || LENGTH(x_key_r) != 1 ||
      !isString(sp_key_r) || LENGTH(sp_key_r) != 1 ||
      !isString(out_key_r) || LENGTH(out_key_r) != 1) {
    Rf_error("dense_sparse_matmul_resident_key: invalid arguments");
  }

  const bool defer = asLogical(defer_r);
  const char* x_key = CHAR(asChar(x_key_r));
  const char* sp_key = CHAR(asChar(sp_key_r));
  const char* out_key = CHAR(asChar(out_key_r));

  DenseEntry* dense = dense_registry_find(x_key);
  if (dense == nullptr) {
    Rf_error("dense_sparse_matmul_resident_key: dense lhs key not found");
  }
  SparseEntry* sparse = sparse_registry_find(sp_key);
  if (sparse == nullptr) {
    Rf_error("dense_sparse_matmul_resident_key: sparse key not found");
  }
  if (dense->ncol != sparse->nrow) {
    Rf_error("dense_sparse_matmul_resident_key: dimension mismatch");
  }

  DenseEntry* out = dense_entry_alloc(out_key, dense->nrow, sparse->ncol, false);

#ifdef HAVE_METAL
  bool gpu_ready = metal_runtime_ready() &&
    dense->buffer != nil &&
    sparse_entry_upload_buffers(sparse, true);
  if (gpu_ready && dense_entry_allocate_buffer(out) &&
      run_dense_sparse_pipeline(dense, sparse, out, !defer)) {
    last_spmm_gpu = 1;
    dense_registry_store(out_key, out);
    if (defer) {
      return R_NilValue;
    }
    return dense_entry_materialize_sexp(out);
  }
#endif

  delete out;
  last_spmm_gpu = 0;
  out = dense_sparse_host_entry(out_key, dense, sparse);
  if (out == nullptr) {
    Rf_error("dense_sparse_matmul_resident_key: failed host fallback");
  }
  dense_registry_store(out_key, out);
  if (defer) {
    return R_NilValue;
  }
  return dense_entry_materialize_sexp(out);
}

extern "C" SEXP amatrix_metal_transpose_resident_bridge(SEXP x_key_r, SEXP out_key_r) {
  if (!isString(x_key_r) || LENGTH(x_key_r) != 1 ||
      !isString(out_key_r) || LENGTH(out_key_r) != 1) {
    Rf_error("transpose_resident: invalid arguments");
  }

  const char* x_key = CHAR(asChar(x_key_r));
  const char* out_key = CHAR(asChar(out_key_r));

  DenseEntry* input = dense_registry_find(x_key);
  if (input == nullptr) {
    Rf_error("transpose_resident: dense key not found");
  }

  DenseEntry* out = dense_entry_alloc(out_key, input->ncol, input->nrow, false);

#ifdef HAVE_METAL
  bool gpu_ready = metal_runtime_ready() && input->buffer != nil;
  if (gpu_ready && dense_entry_allocate_buffer(out) && run_transpose_pipeline(input, out, false)) {
    dense_registry_store(out_key, out);
    return ScalarLogical(1);
  }
#endif

  delete out;
  out = dense_entry_transpose_host(out_key, input);
  if (out == nullptr) {
    Rf_error("transpose_resident: failed host fallback");
  }
#ifdef HAVE_METAL
  if (metal_runtime_ready()) {
    dense_entry_upload_buffer(out);
  }
#endif
  dense_registry_store(out_key, out);
  return ScalarLogical(1);
}
