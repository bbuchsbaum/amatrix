.amatrix_build_dgeMatrix <- function(x, dn = base::dimnames(x)) {
  stopifnot(is.matrix(x))
  if (is.complex(x)) {
    stop("complex matrices are not supported", call. = FALSE)
  }
  if (!is.double(x)) storage.mode(x) <- "double"
  if (is.null(dn)) {
    dn <- vector("list", 2L)
  }
  if (!is.list(dn) || length(dn) != 2L) {
    return(new("dgeMatrix", x = as.double(x), Dim = as.integer(dim(x)), Dimnames = dn, factors = list()))
  }
  # x is a genuine base matrix, so data length and dim agree by construction.
  .amatrix_plain_dge(as.double(x), as.integer(dim(x)), dn, list())
}

.amatrix_build_lgeMatrix <- function(x, dn = base::dimnames(x)) {
  stopifnot(is.matrix(x))
  storage.mode(x) <- "logical"
  if (is.null(dn)) {
    dn <- vector("list", 2L)
  }
  new(
    "lgeMatrix",
    x = as.logical(x),
    Dim = as.integer(dim(x)),
    Dimnames = dn,
    factors = list()
  )
}

.amatrix_dense_slot_matrix <- function(x) {
  stopifnot(inherits(x, "denseMatrix") || inherits(x, "adgeMatrix"))
  # A deferred adgeMatrix keeps a non-authoritative rep(NaN, n) placeholder in
  # @x; its real data lives on the device (or in the cached host_x). Reading @x
  # directly would leak that sentinel, which is indistinguishable from genuine
  # user NaN. Route through materialization (flag-gated, never value-sniffed) so
  # the @x read below sees authoritative data.
  if (inherits(x, "adgeMatrix") && .amatrix_host_slot_stale(x)) {
    x <- amatrix_materialize_dense(x)
  }
  out <- x@x
  dim(out) <- as.integer(x@Dim)
  # Matrix omits dimnames for two unlabelled NULL margins.
  if (!identical(x@Dimnames, list(NULL, NULL))) dimnames(out) <- x@Dimnames
  storage.mode(out) <- "double"
  out
}

.amatrix_new_dense <- function(
  data,
  dim,
  dimnames = NULL,
  factors = list(),
  preferred_backend = .amatrix_default_preferred_backend(policy, precision),
  policy = amatrix_default_policy(),
  precision = amatrix_default_precision(),
  src_id = ""
) {
  if (is.complex(data)) {
    stop("complex matrices are not supported", call. = FALSE)
  }
  if (!is.double(data)) {
    storage.mode(data) <- "double"
  }
  if (is.null(dimnames)) {
    dimnames <- vector("list", 2L)
  }
  # A base matrix needs an attribute-free @x. Keep ordinary double
  # storage alive without copying it or retaining unrelated attributes.
  x_data <- if (length(data) >= 2048L && is.matrix(data) && !is.object(data) &&
                length(attributes(data)) == 1L + !is.null(base::dimnames(data))) {
    .Call(am_host_vector, data)
  } else as.double(data)
  dim <- as.integer(dim)
  obj <- .Call(am_adopt_checked, .amatrix_state, x_data, dim, dimnames, factors,
               NULL, NULL, preferred_backend, policy, precision, src_id)
  if (!is.null(obj)) return(obj)

  object_id <- .amatrix_next_object_id()
  new(
    "adgeMatrix",
    x = x_data,
    Dim = dim,
    Dimnames = dimnames,
    factors = factors,
    preferred_backend = preferred_backend,
    policy = policy,
    precision = precision,
    object_id = object_id,
    src_id = src_id,
    finalizer_env = .amatrix_make_finalizer_env(object_id)
  )
}

# Adopt a trusted Matrix kernel result with an assigned identity.
.amatrix_adopt_dense <- function(x_data, dim, dimnames, preferred_backend,
                                 policy, precision, object_id, src_id) {
  obj <- .amatrix_state$dense_prototype
  if (is.null(obj)) {
    obj <- new("adgeMatrix")
    .amatrix_state$dense_prototype <- obj
  }
  attr(obj, "x") <- x_data
  attr(obj, "Dim") <- dim
  attr(obj, "Dimnames") <- dimnames
  attr(obj, "preferred_backend") <- preferred_backend
  attr(obj, "policy") <- policy
  attr(obj, "precision") <- precision
  attr(obj, "object_id") <- object_id
  attr(obj, "src_id") <- src_id
  attr(obj, "finalizer_env") <- .amatrix_make_finalizer_env(object_id)
  obj
}

.amatrix_new_dense_logical <- function(
  data,
  dim,
  dimnames = NULL,
  factors = list(),
  preferred_backend = .amatrix_default_preferred_backend(policy, precision),
  policy = amatrix_default_policy(),
  precision = amatrix_default_precision(),
  src_id = ""
) {
  storage.mode(data) <- "logical"
  if (is.null(dimnames)) {
    dimnames <- vector("list", 2L)
  }
  object_id <- .amatrix_next_object_id()
  new(
    "adlgeMatrix",
    x = as.logical(data),
    Dim = as.integer(dim),
    Dimnames = dimnames,
    factors = factors,
    preferred_backend = preferred_backend,
    policy = policy,
    precision = precision,
    object_id = object_id,
    src_id = src_id,
    finalizer_env = .amatrix_make_finalizer_env(object_id)
  )
}

.amatrix_dense_base <- function(x) {
  if (inherits(x, "dgeMatrix")) {
    return(x)
  }
  if (inherits(x, "denseMatrix")) {
    return(.amatrix_build_dgeMatrix(as.matrix(x), dn = base::dimnames(x)))
  }
  if (is.matrix(x)) {
    return(.amatrix_build_dgeMatrix(x))
  }
  stop("x must be a base matrix or dgeMatrix")
}

.amatrix_dense_logical_base <- function(x) {
  if (inherits(x, "lgeMatrix")) {
    return(x)
  }
  if (inherits(x, "denseMatrix")) {
    return(.amatrix_build_lgeMatrix(as.matrix(x), dn = base::dimnames(x)))
  }
  if (is.matrix(x)) {
    return(.amatrix_build_lgeMatrix(x))
  }
  stop("x must be a base matrix or lgeMatrix")
}

# Adopt validated dgCMatrix slots with a fresh identity and finalizer.
.amatrix_adopt_sparse <- function(value, preferred_backend, policy, precision) {
  obj <- .amatrix_state$sparse_prototype
  if (is.null(obj)) {
    obj <- new("adgCMatrix")
    .amatrix_state$sparse_prototype <- obj
  }
  id <- .amatrix_next_object_id()
  attr(obj, "i") <- value@i
  attr(obj, "p") <- value@p
  attr(obj, "x") <- value@x
  attr(obj, "Dim") <- value@Dim
  attr(obj, "Dimnames") <- value@Dimnames
  attr(obj, "factors") <- value@factors
  attr(obj, "preferred_backend") <- preferred_backend
  attr(obj, "policy") <- policy
  attr(obj, "precision") <- precision
  attr(obj, "object_id") <- id
  attr(obj, "finalizer_env") <- .amatrix_make_finalizer_env(id)
  obj
}

.amatrix_dgC_class <- structure("dgCMatrix", package = "Matrix")

.amatrix_sparse_base <- function(x) {
  if (is.matrix(x) && is.complex(x)) {
    stop("complex matrices are not supported", call. = FALSE)
  }
  if (inherits(x, "dgCMatrix")) {
    return(x)
  }
  if (inherits(x, "sparseMatrix")) {
    base <- x
    if (!inherits(base, "generalMatrix")) {
      base <- as(base, "generalMatrix")
    }
    return(as(base, "dgCMatrix"))
  }
  if (inherits(x, "denseMatrix")) {
    x <- as.matrix(x)
  }
  if (is.matrix(x)) {
    base <- Matrix::Matrix(x, sparse = TRUE)
    if (!inherits(base, "generalMatrix")) {
      base <- as(base, "generalMatrix")
    }
    return(as(base, "dgCMatrix"))
  }
  stop("x must be a base matrix or dgCMatrix")
}

.amatrix_sparse_logical_base <- function(x) {
  if (inherits(x, "lgCMatrix")) {
    return(x)
  }
  if (inherits(x, "sparseMatrix")) {
    base <- x
    if (!inherits(base, "generalMatrix")) {
      base <- as(base, "generalMatrix")
    }
    return(as(base, "lgCMatrix"))
  }
  if (is.matrix(x)) {
    base <- Matrix::Matrix(x, sparse = TRUE)
    if (!inherits(base, "generalMatrix")) {
      base <- as(base, "generalMatrix")
    }
    return(as(base, "lgCMatrix"))
  }
  stop("x must be a base matrix or lgCMatrix")
}

# Only for an authoritative host slot. Resolve device writes before entry.
.amatrix_from_dge <- function(x, preferred_backend, policy, precision, src_id = "") {
  # A plain numeric slot is already flat. Use the same checked
  # constructor directly, retaining the general S4 path for factors
  # or unusual storage.
  data <- x@x
  if (is.null(attributes(data))) {
    obj <- .Call(am_adopt_checked, .amatrix_state, data, x@Dim, x@Dimnames, x@factors,
                 NULL, NULL, preferred_backend, policy, precision, src_id)
    if (!is.null(obj)) return(obj)
  }
  .amatrix_new_dense(
    data = data,
    dim = x@Dim,
    dimnames = x@Dimnames,
    factors = x@factors,
    preferred_backend = preferred_backend,
    policy = policy,
    precision = precision,
    src_id = src_id
  )
}

#' Construct an adgeMatrix from a matrix or dgeMatrix
#'
#' Wraps a base R matrix or \code{Matrix::dgeMatrix} in an
#' \code{adgeMatrix}, attaching backend-dispatch metadata.
#'
#' @param x A base R \code{matrix}, \code{dgeMatrix}, or any
#'   \code{denseMatrix} coercible to \code{dgeMatrix}.
#' @param preferred_backend Single string; the preferred compute
#'   backend. Defaults to \code{"cpu"}.
#' @param policy Single string; backend dispatch policy. Defaults to
#'   \code{amatrix_default_policy()}.
#' @param precision Single string; either \code{"strict"} or
#'   \code{"fast"}. Defaults to \code{amatrix_default_precision()}.
#' @param src_id String recording the source object identifier.
#'   Pass \code{""} (default) for new objects.
#' @param automatic Whether the user left backend selection to amatrix.
#'
#' @return An \code{adgeMatrix} object with the same data as \code{x}.
#'
#' @keywords internal
new_adgeMatrix <- function(
  x,
  preferred_backend = .amatrix_default_preferred_backend(policy, precision),
  policy = amatrix_default_policy(),
  precision = amatrix_default_precision(),
  src_id = "",
  automatic = missing(preferred_backend)
) {
  if (inherits(x, "dgeMatrix")) {
    # A fresh identity does not inherit the source's device binding. Take
    # a snapshot first if @x predates a write or is only a placeholder.
    if (inherits(x, "adgeMatrix") && .amatrix_host_slot_stale(x)) {
      x <- amatrix_materialize_dense(x)
    }
    obj <- .amatrix_from_dge(x, preferred_backend, policy, precision, src_id)
  } else if (is.matrix(x)) {
    obj <- .amatrix_new_dense(
      data = x,
      dim = dim(x),
      dimnames = base::dimnames(x),
      factors = list(),
      preferred_backend = preferred_backend,
      policy = policy,
      precision = precision,
      src_id = src_id
    )
  } else {
    base <- .amatrix_dense_base(x)
    obj <- .amatrix_new_dense(
      data = base@x,
      dim = base@Dim,
      dimnames = base@Dimnames,
      factors = base@factors,
      preferred_backend = preferred_backend,
      policy = policy,
      precision = precision,
      src_id = src_id
    )
  }
  # A later plain CSC operand may need to inherit this preference.
  # Explicit MLX selection must never turn into implicit Metal selection.
  if (identical(preferred_backend, "mlx") && automatic &&
      identical(policy, "auto") && identical(precision, "fast")) {
    env <- obj@finalizer_env
    env$auto_spmm <- TRUE
  }
  obj
}

#' Construct a deferred adgeMatrix with GPU-only storage
#'
#' Creates an \code{adgeMatrix} whose host \code{@x} slot holds a
#' \code{NaN} sentinel vector. The true data lives only on the device
#' until the first host access, which triggers a transparent download.
#'
#' Deferred objects are intentionally not process-serializable: after a
#' serialization boundary such as \code{saveRDS()}/\code{readRDS()} or
#' \code{serialize()}/\code{unserialize()}, the device resident key is no
#' longer valid unless the host copy was materialized before persistence.
#' Coercion or printing of such a dead deferred object fails with a clean
#' error rather than returning sentinel data.
#'
#' @param dim Integer vector of length 2 giving \code{c(nrow, ncol)}.
#' @param dimnames List of length 2 with row and column names, or
#'   \code{list(NULL, NULL)}.
#' @param preferred_backend Single string naming the preferred backend.
#' @param policy Single string; backend dispatch policy.
#' @param precision Single string; \code{"strict"} (double precision) or
#'   \code{"fast"} (single precision permitted).
#' @param src_id String recording the source object identifier.
#'
#' @return An \code{adgeMatrix} with \code{finalizer_env$host_deferred}
#'   set to \code{TRUE}.
#'
#' @keywords internal
new_adgeMatrix_deferred <- function(
  dim,
  dimnames = list(NULL, NULL),
  preferred_backend = .amatrix_default_preferred_backend(policy, precision),
  policy = amatrix_default_policy(),
  precision = amatrix_default_precision(),
  src_id = ""
) {
  dim <- as.integer(dim)
  if (length(dim) != 2L || anyNA(dim) || any(dim < 0L)) {
    stop("invalid deferred dimensions", call. = FALSE)
  }
  n <- as.double(dim[1L]) * dim[2L]
  obj <- .amatrix_new_dense(.Call(am_deferred_placeholder, n), dim, dimnames,
                             preferred_backend = preferred_backend,
                             policy = policy, precision = precision, src_id = src_id)
  fenv <- obj@finalizer_env
  fenv$host_deferred <- TRUE
  fenv$host_x <- NULL
  obj
}

#' Construct an adgCMatrix from a sparse or dense matrix
#'
#' Wraps a \code{Matrix::dgCMatrix} or any sparse or dense matrix
#' in an \code{adgCMatrix}, attaching backend-dispatch metadata.
#'
#' @param x A \code{dgCMatrix}, other \code{sparseMatrix}, or base R
#'   \code{matrix} to convert.
#' @param preferred_backend Single string; the preferred compute
#'   backend. Defaults to \code{"cpu"}.
#' @param policy Single string; backend dispatch policy.
#' @param precision Single string; \code{"strict"} (double precision) or
#'   \code{"fast"} (single precision permitted).
#' @param automatic Whether the user left backend selection to amatrix.
#'
#' @return An \code{adgCMatrix} object.
#'
#' @keywords internal
new_adgCMatrix <- function(
  x,
  preferred_backend = .amatrix_default_preferred_backend(policy, precision),
  policy = amatrix_default_policy(),
  precision = amatrix_default_precision(),
  automatic = missing(preferred_backend)
) {
  base <- .amatrix_sparse_base(x)
  # Verify column pointers and sorted row indices before borrowing slots.
  # Leave unusual storage and metadata to the normal S4 constructor.
  obj <- NULL
  if (identical(class(base), .amatrix_dgC_class)) {
    obj <- .Call(am_adopt_checked, .amatrix_state, base@x, base@Dim, base@Dimnames,
                 base@factors, base@i, base@p, preferred_backend, policy, precision, "")
    if (is.null(obj)) methods::validObject(base)
  }
  if (is.null(obj)) {
    object_id <- .amatrix_next_object_id()
    obj <- new("adgCMatrix", i = base@i, p = base@p, Dim = base@Dim,
               Dimnames = base@Dimnames, x = base@x, factors = base@factors,
               preferred_backend = preferred_backend, policy = policy,
               precision = precision, object_id = object_id,
               finalizer_env = .amatrix_make_finalizer_env(object_id))
  }
  # Preserve the difference between a default preference and an explicit
  # request for MLX. Never reinterpret the latter as permission to switch.
  limits <- .amatrix_state$auto_spmm
  if (!is.null(limits) && length(obj@x) >= limits[["nnz"]] && automatic &&
      identical(preferred_backend, "mlx") && identical(policy, "auto") &&
      identical(precision, "fast")) {
    env <- obj@finalizer_env
    env$auto_spmm <- TRUE
  }
  obj
}

#' Construct an adlgeMatrix from a matrix or lgeMatrix
#'
#' @keywords internal
new_adlgeMatrix <- function(
  x,
  preferred_backend = .amatrix_default_preferred_backend(policy, precision),
  policy = amatrix_default_policy(),
  precision = amatrix_default_precision(),
  src_id = ""
) {
  if (inherits(x, "lgeMatrix")) {
    return(.amatrix_new_dense_logical(
      data = x@x,
      dim = x@Dim,
      dimnames = x@Dimnames,
      factors = x@factors,
      preferred_backend = preferred_backend,
      policy = policy,
      precision = precision,
      src_id = src_id
    ))
  }

  if (is.matrix(x)) {
    return(.amatrix_new_dense_logical(
      data = x,
      dim = dim(x),
      dimnames = base::dimnames(x),
      factors = list(),
      preferred_backend = preferred_backend,
      policy = policy,
      precision = precision,
      src_id = src_id
    ))
  }

  base <- .amatrix_dense_logical_base(x)
  .amatrix_new_dense_logical(
    data = base@x,
    dim = base@Dim,
    dimnames = base@Dimnames,
    factors = base@factors,
    preferred_backend = preferred_backend,
    policy = policy,
    precision = precision,
    src_id = src_id
  )
}

#' Construct an adlgCMatrix from a sparse or dense logical matrix
#'
#' @keywords internal
new_adlgCMatrix <- function(
  x,
  preferred_backend = .amatrix_default_preferred_backend(policy, precision),
  policy = amatrix_default_policy(),
  precision = amatrix_default_precision()
) {
  base <- .amatrix_sparse_logical_base(x)
  object_id <- .amatrix_next_object_id()
  new(
    "adlgCMatrix",
    i = base@i,
    p = base@p,
    Dim = base@Dim,
    Dimnames = base@Dimnames,
    x = base@x,
    factors = base@factors,
    preferred_backend = preferred_backend,
    policy = policy,
    precision = precision,
    object_id = object_id,
    finalizer_env = .amatrix_make_finalizer_env(object_id)
  )
}

#' Create a backend-aware dense matrix
#'
#' Converts a base R matrix or \code{Matrix::dgeMatrix} to an
#' \code{adgeMatrix} with the specified backend, policy, and precision.
#' This is the primary user-facing constructor for dense amatrix
#' objects.
#'
#' @param x A base R \code{matrix}, \code{dgeMatrix}, or any
#'   \code{denseMatrix} coercible to \code{dgeMatrix}.
#' @param mode One of \code{"exact"}, \code{"fast"} or its explicit
#'   alias \code{"float32"}; sets \code{backend}, \code{policy} and
#'   \code{precision} together (\code{NULL} uses the individual arguments).
#'   \code{"exact"} computes in double precision on the CPU.
#'   \code{"fast"} / \code{"float32"} \strong{permits single-precision
#'   (float32) arithmetic}, about 7 significant digits instead of 16, so
#'   that an available accelerator can be used; results then differ from
#'   base R at roughly the \code{1e-6} relative level. With no accelerator
#'   available it falls back to the CPU in double precision.
#' @param backend Alias for \code{preferred_backend}; ignored when
#'   \code{preferred_backend} is non-\code{NULL}.
#' @param preferred_backend Single string naming the preferred compute
#'   backend, e.g. \code{"cpu"}, \code{"mlx"}, or \code{"metal"}.
#' @param policy Single string; one of \code{"auto"}, \code{"cpu"},
#'   \code{"mlx"}, \code{"metal"}, \code{"arrayfire"},
#'   \code{"opencl"}.
#' @param precision Single string; \code{"strict"} for full
#'   double-precision accuracy or \code{"fast"} to allow reduced
#'   precision on GPU backends.
#'
#' @return An \code{adgeMatrix} with the data from \code{x} and the
#'   requested backend metadata.
#'
#' @examples
#' m <- matrix(1:6, nrow = 2)
#' A <- adgeMatrix(m)
#' A
#'
#' @export
adgeMatrix <- function(
  x,
  mode             = NULL,
  backend          = NULL,
  preferred_backend = NULL,
  policy           = NULL,
  precision        = NULL
) {
  params <- .amatrix_resolve_mode(mode, backend, preferred_backend, policy, precision)
  new_adgeMatrix(x, preferred_backend = params$preferred_backend,
                 policy = params$policy, precision = params$precision,
                 automatic = is.null(backend) && is.null(preferred_backend))
}

#' Create a backend-aware sparse matrix
#'
#' Converts a sparse or dense matrix to an \code{adgCMatrix} with the
#' specified backend, policy, and precision. This is the primary
#' user-facing constructor for sparse amatrix objects.
#'
#' @param x A \code{dgCMatrix}, other \code{sparseMatrix}, or base R
#'   \code{matrix}.
#' @param mode One of \code{"exact"}, \code{"fast"} or its explicit
#'   alias \code{"float32"}; sets \code{backend}, \code{policy} and
#'   \code{precision} together (\code{NULL} uses the individual arguments).
#'   \code{"exact"} computes in double precision on the CPU.
#'   \code{"fast"} / \code{"float32"} \strong{permits single-precision
#'   (float32) arithmetic}, about 7 significant digits instead of 16, so
#'   that an available accelerator can be used; results then differ from
#'   base R at roughly the \code{1e-6} relative level. With no accelerator
#'   available it falls back to the CPU in double precision.
#' @param backend Alias for \code{preferred_backend}; ignored when
#'   \code{preferred_backend} is non-\code{NULL}.
#' @param preferred_backend Single string naming the preferred compute
#'   backend.
#' @param policy Single string; one of \code{"auto"}, \code{"cpu"},
#'   \code{"mlx"}, \code{"metal"}, \code{"arrayfire"},
#'   \code{"opencl"}.
#' @param precision Single string; \code{"strict"} (double precision) or
#'   \code{"fast"} (single precision permitted).
#'
#' @return An \code{adgCMatrix} with the data from \code{x} and the
#'   requested backend metadata.
#'
#' @examples
#' m <- matrix(c(1, 0, 0, 2), nrow = 2)
#' S <- adgCMatrix(m)
#' S
#'
#' @export
adgCMatrix <- function(
  x,
  mode             = NULL,
  backend          = NULL,
  preferred_backend = NULL,
  policy           = NULL,
  precision        = NULL
) {
  params <- .amatrix_resolve_mode(mode, backend, preferred_backend, policy, precision)
  new_adgCMatrix(x, preferred_backend = params$preferred_backend,
                 policy = params$policy, precision = params$precision,
                 automatic = is.null(backend) && is.null(preferred_backend))
}

#' Coerce an object to adgeMatrix
#'
#' Converts a matrix-like object or a \code{resident_handle} to an
#' \code{adgeMatrix}. When \code{x} is a \code{resident_handle},
#' ownership of the GPU-resident buffer is transferred to the new
#' \code{adgeMatrix}.
#'
#' @param x A \code{resident_handle}, base R \code{matrix},
#'   \code{dgeMatrix}, or any \code{denseMatrix}.
#' @param mode Single string shortcut; see \code{\link{adgeMatrix}}.
#' @param backend Alias for \code{preferred_backend}.
#' @param preferred_backend Single string; preferred compute backend.
#' @param policy Single string dispatch policy.
#' @param precision Single string; \code{"strict"} (double precision) or
#'   \code{"fast"} (single precision permitted).
#'
#' @return An \code{adgeMatrix}.
#'
#' @examples
#' m <- matrix(1:6, nrow = 2)
#' A <- as_adgeMatrix(m)
#' dim(A)
#'
#' @export
as_adgeMatrix <- function(
  x,
  mode             = NULL,
  backend          = NULL,
  preferred_backend = NULL,
  policy           = NULL,
  precision        = NULL
) {
  # resident_handle → adgeMatrix with ownership transfer
  if (inherits(x, "resident_handle")) {
    return(as_adgeMatrix.resident_handle(x))
  }
  params <- .amatrix_resolve_mode(mode, backend, preferred_backend, policy, precision)
  new_adgeMatrix(x, preferred_backend = params$preferred_backend,
                 policy = params$policy, precision = params$precision,
                 automatic = is.null(backend) && is.null(preferred_backend))
}

#' Coerce an object to adgCMatrix
#'
#' Converts a sparse or dense matrix-like object to an
#' \code{adgCMatrix} with the requested backend metadata.
#'
#' @param x A \code{dgCMatrix}, other \code{sparseMatrix}, or base R
#'   \code{matrix}.
#' @param mode Single string shortcut; see \code{\link{adgCMatrix}}.
#' @param backend Alias for \code{preferred_backend}.
#' @param preferred_backend Single string; preferred compute backend.
#' @param policy Single string dispatch policy.
#' @param precision Single string; \code{"strict"} (double precision) or
#'   \code{"fast"} (single precision permitted).
#'
#' @return An \code{adgCMatrix}.
#'
#' @examples
#' m <- Matrix::sparseMatrix(i = c(1, 2, 3), j = c(1, 3, 2), x = c(1, 2, 3))
#' A <- as_adgCMatrix(m)
#' class(A)
#' A %*% c(1, 1, 1)
#'
#' @export
as_adgCMatrix <- function(
  x,
  mode             = NULL,
  backend          = NULL,
  preferred_backend = NULL,
  policy           = NULL,
  precision        = NULL
) {
  params <- .amatrix_resolve_mode(mode, backend, preferred_backend, policy, precision)
  new_adgCMatrix(x, preferred_backend = params$preferred_backend,
                 policy = params$policy, precision = params$precision,
                 automatic = is.null(backend) && is.null(preferred_backend))
}

# Internal constructor for zero-copy transpose views.
# Always creates a new object_id distinct from the source so caches and
# the residency registry remain independent.
.new_aTransposeView <- function(source) {
  view <- .Call(am_transpose_view, .amatrix_state, source)
  if (!is.null(view)) return(view)
  oid <- .amatrix_next_object_id()
  dn <- source@Dimnames
  new(
    "aTransposeView",
    source           = source,
    Dim              = rev(source@Dim),
    Dimnames         = if (length(dn) == 2L) rev(dn) else list(NULL, NULL),
    preferred_backend = source@preferred_backend,
    policy           = source@policy,
    precision        = source@precision,
    object_id        = oid,
    src_id           = source@object_id,
    finalizer_env    = .amatrix_make_finalizer_env(oid)
  )
}

.amatrix_extract_metadata <- function(x) {
  list(
    preferred_backend = x@preferred_backend,
    policy = x@policy,
    precision = x@precision
  )
}

.amatrix_restore_metadata <- function(meta, default_preferred = amatrix_default_policy(), default_policy = amatrix_default_policy(), default_precision = amatrix_default_precision()) {
  if (!is.list(meta)) {
    return(list(
      preferred_backend = default_preferred,
      policy = default_policy,
      precision = default_precision
    ))
  }

  list(
    preferred_backend = if (!is.null(meta$preferred_backend)) meta$preferred_backend else default_preferred,
    policy = if (!is.null(meta$policy)) meta$policy else default_policy,
    precision = if (!is.null(meta$precision)) meta$precision else default_precision
  )
}

setAs("matrix", "adgeMatrix", function(from) new_adgeMatrix(from))
setAs("matrix", "adlgeMatrix", function(from) new_adlgeMatrix(from))
setAs("dgeMatrix", "adgeMatrix", function(from) {
  meta <- attr(from, "amatrix_metadata", exact = TRUE)
  restored <- .amatrix_restore_metadata(meta)
  new_adgeMatrix(
    from,
    preferred_backend = restored$preferred_backend,
    policy = restored$policy,
    precision = restored$precision
  )
})
setAs("lgeMatrix", "adlgeMatrix", function(from) {
  meta <- attr(from, "amatrix_metadata", exact = TRUE)
  restored <- .amatrix_restore_metadata(meta)
  new_adlgeMatrix(
    from,
    preferred_backend = restored$preferred_backend,
    policy = restored$policy,
    precision = restored$precision
  )
})
setAs("matrix", "adgCMatrix", function(from) new_adgCMatrix(from))
setAs("matrix", "adlgCMatrix", function(from) new_adlgCMatrix(from))
setAs("dgCMatrix", "adgCMatrix", function(from) {
  meta <- attr(from, "amatrix_metadata", exact = TRUE)
  restored <- .amatrix_restore_metadata(meta)
  new_adgCMatrix(
    from,
    preferred_backend = restored$preferred_backend,
    policy = restored$policy,
    precision = restored$precision
  )
})
setAs("lgCMatrix", "adlgCMatrix", function(from) {
  meta <- attr(from, "amatrix_metadata", exact = TRUE)
  restored <- .amatrix_restore_metadata(meta)
  new_adlgCMatrix(
    from,
    preferred_backend = restored$preferred_backend,
    policy = restored$policy,
    precision = restored$precision
  )
})
setAs("adgeMatrix", "dgeMatrix", function(from) {
  out <- .Call(am_cpu_materialize, .amatrix_state, from, TRUE)
  if (is.null(out)) {
    # Deferred or modified device data must be resolved before reading @x.
    host <- amatrix_materialize_dense(from)
    out <- new("dgeMatrix", x = host@x, Dim = host@Dim, Dimnames = host@Dimnames, factors = host@factors)
  }
  attr(out, "amatrix_metadata") <- .amatrix_extract_metadata(from)
  out
})
setAs("adlgeMatrix", "lgeMatrix", function(from) {
  out <- new("lgeMatrix", x = from@x, Dim = from@Dim, Dimnames = from@Dimnames, factors = from@factors)
  attr(out, "amatrix_metadata") <- .amatrix_extract_metadata(from)
  out
})
setAs("adgCMatrix", "dgCMatrix", function(from) {
  out <- .Call(am_cpu_materialize, .amatrix_state, from, TRUE)
  if (is.null(out)) {
    out <- new("dgCMatrix", i = from@i, p = from@p, Dim = from@Dim, Dimnames = from@Dimnames, x = from@x, factors = from@factors)
  }
  attr(out, "amatrix_metadata") <- .amatrix_extract_metadata(from)
  out
})
setAs("adlgCMatrix", "lgCMatrix", function(from) {
  out <- new("lgCMatrix", i = from@i, p = from@p, Dim = from@Dim, Dimnames = from@Dimnames, x = from@x, factors = from@factors)
  attr(out, "amatrix_metadata") <- .amatrix_extract_metadata(from)
  out
})
setAs("adgCMatrix", "adgeMatrix", function(from) {
  new_adgeMatrix(
    as.matrix(from),
    preferred_backend = from@preferred_backend,
    policy = from@policy,
    precision = from@precision
  )
})
setAs("adgeMatrix", "adgCMatrix", function(from) {
  new_adgCMatrix(
    as.matrix(from),
    preferred_backend = from@preferred_backend,
    policy = from@policy,
    precision = from@precision
  )
})
setAs("dgCMatrix", "adgeMatrix", function(from) {
  meta <- attr(from, "amatrix_metadata", exact = TRUE)
  restored <- .amatrix_restore_metadata(meta)
  new_adgeMatrix(
    as.matrix(from),
    preferred_backend = restored$preferred_backend,
    policy = restored$policy,
    precision = restored$precision
  )
})
setAs("dgeMatrix", "adgCMatrix", function(from) {
  meta <- attr(from, "amatrix_metadata", exact = TRUE)
  restored <- .amatrix_restore_metadata(meta)
  new_adgCMatrix(
    as.matrix(from),
    preferred_backend = restored$preferred_backend,
    policy = restored$policy,
    precision = restored$precision
  )
})
