.amatrix_state <- new.env(parent = emptyenv())
.amatrix_state$backends <- new.env(parent = emptyenv())
.amatrix_state$cold_support <- new.env(parent = emptyenv())
.amatrix_state$default_policy <- "auto"
.amatrix_state$default_precision <- "strict"
# Lower bounds for discovery only. Metal checks transfer costs and width.
# Only automatically selected MLX objects can opt into a second backend.
# No driver is loaded here.
.amatrix_state$auto_spmm <- c(nnz = 500000L, width = 64L, right_width = 512L)
.amatrix_state$residency <- new.env(parent = emptyenv())
.amatrix_state$resident_owners <- new.env(parent = emptyenv())
.amatrix_state$model_cache <- new.env(parent = emptyenv())
.amatrix_state$resident_counter <- 0
.amatrix_state$object_counter <- 0
.amatrix_state$session_id <- ""

.amatrix_backend_registration_valid <- function(backend) {
  required_fields <- c(
    "capabilities",
    "features",
    "precision_modes",
    "available",
    "supports",
    "matmul",
    "crossprod",
    "tcrossprod",
    "ewise",
    "rowSums",
    "colSums"
  )

  if (!is.list(backend)) return(FALSE)
  if (length(setdiff(required_fields, names(backend))) > 0L) return(FALSE)
  if (!all(vapply(backend[required_fields], is.function, logical(1)))) return(FALSE)

  capabilities <- tryCatch(backend$capabilities(), error = function(e) NULL)
  features <- tryCatch(backend$features(), error = function(e) NULL)
  precision_modes <- tryCatch(backend$precision_modes(), error = function(e) NULL)

  is.character(capabilities) &&
    is.character(features) &&
    is.character(precision_modes) &&
    length(precision_modes) > 0L &&
    all(precision_modes %in% .amatrix_valid_precisions)
}

.amatrix_register_cpu_backend_on_load <- function() {
  existing <- get0("cpu", envir = .amatrix_state$backends, inherits = FALSE)
  if (is.null(existing) || !isTRUE(.amatrix_backend_registration_valid(existing))) {
    cpu <- .amatrix_cpu_backend()
    amatrix_register_backend("cpu", cpu, overwrite = !is.null(existing))
    .amatrix_state$builtin_cpu <- cpu
  }
  invisible(NULL)
}

# Only the no-options path uses this closure. Avoid building promises for
# literal defaults on every miss, leaving Matrix's registered symbol and
# namespace lookup intact. Fall back unchanged on any unfamiliar argument.
.amatrix_default_factor_impl <- function(f) {
  args <- formals(f)
  call <- as.list(body(f))
  if (!length(args) || length(call) < 4L || !is.symbol(call[[2L]]) ||
      !identical(call[[3L]], as.name(names(args)[1L]))) return(f)
  values <- as.list(args[-1L])
  if (identical(values[["LDL"]], quote(!super)) && identical(values[["super"]], FALSE))
    values$LDL <- TRUE
  for (j in seq.int(4L, length(call))) {
    a <- call[[j]]
    if (identical(a, quote(as.logical(warnSing))) && is.logical(values[["warnSing"]]))
      a <- quote(warnSing)
    if (!is.symbol(a) || identical(values[[as.character(a)]], quote(expr = ))) return(f)
    value <- values[[as.character(a)]]
    if (!(is.logical(value) || is.numeric(value)) || length(value) != 1L || is.object(value))
      return(f)
    call[[j]] <- value
  }
  compiler::cmpfun(as.function(c(as.list(args[1L]), list(as.call(call))), envir = environment(f)))
}

.amatrix_qr_warns_on_augmentation <- function(f) {
  if (!is.function(f)) return(FALSE)
  code <- body(f)
  if (!is.call(code) || length(code) != 3L || !identical(code[[1L]], quote(`{`)) ||
      !identical(code[[3L]], quote(m0))) return(FALSE)
  branch <- code[[2L]]
  is.call(branch) && length(branch) == 3L && identical(branch[[1L]], quote(`if`)) &&
    identical(branch[[2L]], quote(m0 <- qr@V@Dim[1L] - qr@Dim[1L]))
}

# Each of these methods accepts the original input as its first formal.
# Save the installed implementation before methods added its ... wrapper.
# Never save a native symbol or infer defaults from another Matrix release.
.amatrix_factor_defaults <- function(tables) {
  defaults <- new.env(hash = FALSE, parent = emptyenv())
  register <- function(op, cls, key, result = key) {
    m <- tables[[op]][[cls]]
    if (!is.function(m) || !identical(environment(m), tables$namespace)) return()
    impl <- methods::unRematchDefinition(m)
    if (!is.function(impl) || !identical(environment(impl), tables$namespace) ||
        !is.call(body(impl)) || !identical(body(impl)[[1L]], quote(.Call))) return()
    # The C fast path checks the original method against the live table
    # before using either this implementation or this exact cache key.
    defaults[[cls]] <- list(m, .amatrix_default_factor_impl(impl), key, result)
  }
  register("lu", "dgeMatrix", "denseLU")
  register("lu", "dgCMatrix", "sparseLU~", "sparseLU")
  register("BunchKaufman", "dsyMatrix", "BunchKaufman")
  register("BunchKaufman", "dspMatrix", "pBunchKaufman")
  register("Cholesky", "dsCMatrix", "sPDCholesky", "dCHMsimpl")
  # Sparse QR also owns a default factor, but the installed method
  # checks the number of augmented rows even on cache hits. Limit reuse
  # to this method and the installed warning predicate. Keep the Matrix
  # call on a miss, including the warning itself on every augmented QR.
  m <- tables$qr$dgCMatrix
  if (is.function(m) && identical(environment(m), tables$namespace)) {
    impl <- methods::unRematchDefinition(m)
    code <- body(impl)
    warn <- get0(".qr.rank.def.warn", tables$namespace, inherits = FALSE)
    # Inspect the native symbol as data. The installed Matrix method owns
    # the call and its registration. No Matrix symbol belongs to amatrix.
    native <- call(".Call", quote(dgCMatrix_orf), quote(x), quote(order), TRUE)
    if (identical(environment(impl), tables$namespace) && identical(formals(impl)$order, 3L) &&
        is.call(code) && length(code) == 4L && identical(code[[1L]], quote(`{`)) &&
        identical(code[[2L]], call("<-", quote(r), native)) &&
        identical(code[[3L]], quote(.qr.rank.def.warn(r))) && identical(code[[4L]], quote(r)) &&
        .amatrix_qr_warns_on_augmentation(warn)) {
      code[[2L]][[3L]][[4L]] <- formals(impl)$order
      code[[3L]] <- quote(if (r@V@Dim[1L] != r@Dim[1L]) .qr.rank.def.warn(r))
      fast <- as.function(list(x = quote(expr = ), code), envir = tables$namespace)
      defaults$sparse_qr <- list(m, compiler::cmpfun(fast), "sparseQR~", "sparseQR")
    }
  }
  defaults
}

.onLoad <- function(libname, pkgname) {
  .amatrix_matrix_exports()
  # Session-unique id for object identity. Must not draw from R's RNG:
  # loading a package may not perturb the user's .Random.seed. tempfile()
  # uses its own (non-RNG) source of randomness.
  .amatrix_state$session_id <- paste0(
    format(Sys.time(), "%Y%m%d%H%M%OS6"), "-",
    Sys.getpid(), "-",
    basename(tempfile(pattern = ""))
  )
  ns <- asNamespace(pkgname)
  registerS3method("as.matrix", "KronMatrix", get("as.matrix.KronMatrix", envir = ns), envir = ns)
  registerS3method("as.matrix", "resident_handle", get("as.matrix.resident_handle", envir = ns), envir = ns)
  registerS3method("determinant", "adgeMatrix",
    get("determinant.adgeMatrix", envir = ns),
    envir = asNamespace("base"))
  # Probe Matrix itself even if the caller has already overridden the
  # generic. A session method may have a different output or side effects.
  installed <- function(op, signature = "dgeMatrix") {
    generic <- methods::getGeneric(op, where = asNamespace("Matrix"))
    table <- getExportedValue("Matrix", paste0(".__T__", op, ":", generic@package))
    methods::selectMethod(generic, signature, mlist = table)
  }
  # Matrix releases differ on whether the Dimnames list itself is labelled.
  probe <- .amatrix_plain_dge(c(1, 2), c(2L, 1L), list(rows = NULL, cols = "x"))
  gram <- installed("crossprod", c("dgeMatrix", "missing"))
  .amatrix_state$product_labels <- !is.null(names(gram(probe)@Dimnames))
  # A mean with no observations is NA on early Matrix 1.5 and NaN on
  # later releases. Use the package loaded now, including after an upgrade.
  probe@x <- c(NaN, NA_real_)
  .amatrix_state$empty_mean <- installed("colMeans")(probe, na.rm = TRUE)[[1L]]
  .amatrix_state$nan_as_missing <- identical(installed("rowSums")(probe)[[1L]], NA_real_)
  # The inverse and matrix-RHS naming rules changed in separate releases,
  # both before Matrix started carrying axis labels through multiplication.
  matrix_version <- package_version(getNamespaceVersion("Matrix"))
  # Early releases can return sparse all-false masks or compute the
  # mean by dividing the sum by the length. Keep their original methods.
  vector_methods <- matrix_version >= "1.6-5" && matrix_version < "1.8-0"
  if (vector_methods) .amatrix_state$nge_prototype <- new("ngeMatrix")
  .amatrix_state$matrix_methods <- .amatrix_operator_methods(asNamespace("Matrix"), vector_methods)
  # The factor keys and triangular chol results changed together in 1.6.
  # Keep unfamiliar releases on their own methods.
  if (matrix_version >= "1.6-0" && matrix_version < "1.8-0") {
    .amatrix_state$dpp_prototype <- new("dppMatrix")
    .amatrix_state$factor_methods$modern <- TRUE
    .amatrix_state$factor_methods$defaults <- .amatrix_factor_defaults(.amatrix_state$factor_methods)
    .amatrix_state$factor_methods$coerce <- methods::getMethodsForDispatch(
      methods::getGeneric("coerce"), inherited = TRUE)
    .amatrix_state$factor_methods$templates <- list(
      dtrMatrix = new("dtrMatrix"), dtpMatrix = new("dtpMatrix"),
      dtCMatrix = new("dtCMatrix", uplo = "L"), ddiMatrix = new("ddiMatrix"),
      Schur = new("Schur"))
  }
  .amatrix_state$unnamed_inverse <- matrix_version < "1.5-3"
  .amatrix_state$solve_rhs_names <- matrix_version < "1.6-0"
  .amatrix_state$legacy_empty_csc <- matrix_version < "1.6-0"
  # Cache the linked library independently of the planner override. Never
  # replace a recognized optimized BLAS with the reference-BLAS kernel.
  .amatrix_state$host_blas_class <- .amatrix_detect_host_blas()
  .amatrix_state$accelerate_narrow <- startsWith(R.version$platform, "aarch64-apple-darwin") &&
    isTRUE(tryCatch(grepl("(Accelerate|vecLib)[.]framework/", extSoftVersion()[["BLAS"]]),
                    error = function(e) FALSE))
  .amatrix_state$cold_limits <- new.env(hash = FALSE, parent = emptyenv())
  .amatrix_state$cpu_buffers <- .Call(am_buffer_pool)
  .amatrix_state$matrix_scopes <- new.env(hash = FALSE, parent = emptyenv())
  .amatrix_state$resident_entry <- .amatrix_resident_entry
  .amatrix_state$policies <- .amatrix_valid_policies
  .amatrix_state$precisions <- .amatrix_valid_precisions
  .amatrix_state$dense_prototype <- new("adgeMatrix")
  .amatrix_state$transpose_prototype <- new("aTransposeView")
  .amatrix_state$sparse_prototype <- new("adgCMatrix")
  .amatrix_state$dgc_prototype <- new("dgCMatrix")
  .amatrix_state$dpo_prototype <- new("dpoMatrix", uplo = "U")
  .amatrix_state$dsc_prototype <- new("dsCMatrix", uplo = "U")
  .amatrix_cache_init()
  .amatrix_register_cpu_backend_on_load()
  .amatrix_state$named_inputs <- .amatrix_named_inputs
  .amatrix_state$matmul_fallback <- .amatrix_fallback_matmul
  .amatrix_state$margin_fallback <- list(
    .am_rowsums_impl, .am_colsums_impl, .am_rowmeans_impl, .am_colmeans_impl
  )
  .Call(am_cpu_context, .amatrix_state, TRUE)
  # Resolve the installed Matrix generics once, after method registration.
  # No preferred device is discovered for a strict block.
  .amatrix_state$matrix_scopes$auto <- .amatrix_make_matrix_bindings(
    list(preferred = "cpu", policy = "auto", precision = "strict"))
  .amatrix_state$scope_bindings <- .amatrix_scope_bindings()
}

# TRUE when the user has asked for a silent attach, via either
# options(amatrix.quiet_startup = TRUE) or AMATRIX_QUIET ("1"/"true").
.amatrix_quiet_startup <- function() {
  if (isTRUE(getOption("amatrix.quiet_startup", FALSE))) {
    return(TRUE)
  }
  tolower(Sys.getenv("AMATRIX_QUIET", unset = "")) %in% c("1", "true")
}

.onAttach <- function(libname, pkgname) {
  # R completes the local qr.solve method table after .onLoad. Match
  # the generic the user can now see, including on a second attachment.
  .amatrix_state$matrix_scopes$auto$original$qr.solve <- qr.solve
  # One-line GPU visibility note. Cheap checks only: installed-package
  # lookups (no namespace loads) and pure policy evaluation — no
  # probing, registration, or subprocess work at attach time. Silent
  # for pure-CPU users (no backend packages installed), and fully
  # suppressible via options(amatrix.quiet_startup = TRUE) or the
  # AMATRIX_QUIET environment variable.
  if (.amatrix_quiet_startup()) {
    return(invisible())
  }
  # optional_backends disabled globally: no optional backend will be
  # used this session, so there is nothing worth announcing.
  if (!.amatrix_optional_backends_enabled()) {
    return(invisible())
  }
  notes <- tryCatch({
    specs <- .amatrix_optional_backend_specs()
    parts <- character()
    for (name in intersect(.amatrix_auto_fast_backend_order(), names(specs))) {
      spec <- specs[[name]]
      if (!nzchar(system.file(package = spec$package))) next
      # Per-backend opt-out (e.g. options(amatrix.disable_mlx = TRUE)):
      # omit a disabled backend from the note entirely. If every
      # installed backend is disabled, `parts` stays empty and nothing
      # is printed.
      if (!.amatrix_optional_backend_enabled(spec)) next
      policy <- .amatrix_optional_backend_probe_policy(name, spec)
      parts[name] <- if (isTRUE(policy$allowed) && isTRUE(spec$auto_probe)) {
        sprintf("%s installed (activates on first use)", name)
      } else if (isTRUE(policy$allowed)) {
        sprintf("%s installed (enable with amatrix_use_gpu())", name)
      } else {
        sprintf("%s installed but disabled (%s)", name, policy$reason)
      }
    }
    parts
  }, error = function(e) character())

  if (length(notes) > 0L) {
    packageStartupMessage(
      "amatrix GPU backends: ", paste(notes, collapse = "; "),
      ". See amatrix_gpu_status()."
    )
  }
}

# importMethodsFrom() looks in the exporting namespace, not its imports
# environment. Give downstream packages local tables of the same methods.
# Never change Matrix's tables, including during namespace unload.
.amatrix_matrix_exports <- function() {
  if (!is.null(.amatrix_state$matrix_tables)) return(invisible(NULL))
  ns <- environment(.amatrix_matrix_exports)
  api <- getNamespaceExports("Matrix")
  classes <- ls(ns, pattern = "^[.]__C__", all.names = TRUE)
  own <- vapply(classes, function(key) identical(ns[[key]]@package, "amatrix"), logical(1))
  parents <- c(adgeMatrix = "dgeMatrix", adgCMatrix = "dgCMatrix",
               adlgeMatrix = "lgeMatrix", adlgCMatrix = "lgCMatrix")
  # Older R versions save local copies of Matrix class unions when we
  # extend their members. Keep only our own extensions on the live union.
  for (key in classes[!own]) {
    old <- ns[[key]]
    if (!identical(old@package, "Matrix")) next
    live <- methods::getClassDef(substring(key, 7L), where = asNamespace("Matrix"),
                                 inherits = FALSE)
    if (is.null(live)) {
      rm(list = key, envir = ns)
    } else {
      # A union can still exist after a base class has left it. Keeping
      # that subclass link would reintroduce an obsolete superclass.
      members <- names(parents)[parents %in% names(live@subclasses)]
      keep <- intersect(names(old@subclasses), members)
      live@subclasses[keep] <- old@subclasses[keep]
      assign(key, live, envir = ns)
    }
  }
  # R also serializes indirect superclasses on our four Matrix subclasses.
  # Rebuild those definitions when Matrix changed its hierarchy between
  # installation and loading (for example, removing mMatrix in 1.6).
  for (cls in names(parents)) {
    def <- ns[[paste0(".__C__", cls)]]
    parent <- parents[[cls]]
    live <- methods::getClassDef(parent, where = asNamespace("Matrix"), inherits = FALSE)
    if (!setequal(names(def@contains), c("aMatrix", parent, names(live@contains)))) {
      methods::resetClass(cls, def, where = ns)
    }
  }
  # R caches conditional NAMESPACE imports at installation. Use anchored
  # exportPattern declarations for names that change between Matrix
  # releases so replacing Matrix does not require reinstalling amatrix.
  optional <- c(
    "rowScale", "colScale", "dimScale", ".CR2RC", ".CR2T", ".T2CR", ".tCR2RC",
    ".M2diag", ".M2sym", ".M2tri", ".dense2g", ".dense2kind", ".dense2m",
    ".dense2sparse", ".dense2v", ".diag2dense", ".diag2sparse", ".diagN2U",
    ".m2dense", ".m2sparse", ".sparse2dense", ".sparse2g", ".sparse2kind",
    ".sparse2m", ".sparse2v",
    "qr.X", "uniqTsparse", "cBind", "rBind", "Matrix.Version", "aggregateT",
    "asUniqueT", "isUniqueT", "expand1", "expand2", "asPerm", "invertPerm",
    "isPerm", "signPerm", ".M2C", ".M2R", ".M2T", ".M2gen", ".M2kind", ".M2m",
    ".M2packed", ".M2unpacked", ".M2v", ".ind2dense", ".ind2sparse", ".tCRT",
    ".M2V", ".m2V", ".__C__BunchKaufmanFactorization", ".__C__QR",
    ".__C__SchurFactorization", ".__C__copMatrix", ".__C__ndiMatrix",
    ".__C__pcorMatrix", ".__C__xsparseVector"
  )
  for (key in intersect(api, optional)) {
    assign(key, getExportedValue("Matrix", key), envir = ns)
  }
  keys <- api[startsWith(api, ".__T__")]
  for (key in keys) {
    src <- getExportedValue("Matrix", key)
    entries <- as.list(src, all.names = TRUE)
    # R registers local tables after .onLoad. Re-registering a Matrix
    # signature that a client already replaced would undo its method,
    # even after unloading amatrix. Never export the client's code either.
    op <- sub(":[^:]+$", "", substring(key, 7L))
    generic <- methods::getGeneric(op, where = asNamespace("Matrix"))
    if (is(generic, "genericFunction")) {
      current <- methods::getMethodsForDispatch(generic)
      for (sig in names(entries)) {
        method <- current[[sig]]
        if (is.function(method) && !identical(method, entries[[sig]])) entries[[sig]] <- NULL
      }
    }
    table <- list2env(entries, parent = parent.env(src))
    # A table serialized by setMethod can include the Matrix implementation
    # used at build time. Its native symbols may not exist after an upgrade.
    local <- ns[[key]]
    if (is.environment(local)) {
      for (sig in ls(local, all.names = TRUE)) {
        env <- environment(local[[sig]])
        if (!is.null(env) && identical(topenv(env), ns)) table[[sig]] <- local[[sig]]
      }
    }
    assign(key, table, envir = ns)
  }
  # Matrix added the qr.X generic after the 1.5 series. Register against
  # the running method table even if another version built this package.
  if (".__T__qr.X:base" %in% keys) {
    methods::setMethod("qr.X", "amQR", .amatrix_qr_X, where = ns)
  }
  # Matrix 1.5 dispatches Schur on both arguments. Later releases
  # dispatch on x alone. Register against the running generic.
  if ("vectors" %in% Matrix::Schur@signature) {
    for (sig in c("logical", "missing")) {
      methods::setMethod("Schur", c(x = "adgeMatrix", vectors = sig),
                         .amatrix_dense_schur, where = ns)
    }
  } else {
    methods::setMethod("Schur", "adgeMatrix", .amatrix_dense_schur, where = ns)
  }
  .amatrix_state$sparse_qr <- methods::selectMethod("qr", "dgCMatrix", fdef = Matrix::qr)
  # The generics update these environments when methods are added or
  # reset. Multi-argument signatures on older releases need full dispatch.
  factors <- new.env(hash = FALSE, parent = emptyenv())
  factors$namespace <- asNamespace("Matrix")
  factors$rcond <- methods::getMethodsForDispatch(Matrix::rcond, inherited = TRUE)
  for (op in c("qr", "chol", "Cholesky", "chol2inv", "lu", "BunchKaufman", "Schur", "triu")) {
    generic <- getExportedValue("Matrix", op)
    if (is(generic, "genericFunction") && length(generic@signature) == 1L)
      factors[[op]] <- methods::getMethodsForDispatch(generic, inherited = TRUE)
  }
  .amatrix_state$factor_methods <- factors
  .amatrix_state$matrix_tables <- keys
  invisible(NULL)
}

# Keep the dispatch tables themselves, never copies of their contents.
# A generic with only inherited methods may not have seen the signature
# before. Let methods perform that lookup once, including a cold GPU call.
.amatrix_operator_methods <- function(ns, vector_methods) {
  tables <- new.env(parent = emptyenv())
  tables$namespace <- ns
  generics <- new.env(parent = emptyenv())
  for (op in c("rowSums", "colSums", "rowMeans", "colMeans", "t", "diag", "as.matrix",
               "sum", "prod", "min", "max", "range", "anyNA", "nnzero",
               if (vector_methods) c("as.integer", "as.logical", "rep", "mean",
                                     "is.na", "is.nan", "is.finite", "is.infinite"),
               "[", "%*%", "crossprod", "tcrossprod", "solve", "+", "-", "*", "/")) {
    generic <- methods::getGeneric(op, where = ns)
    if (!is(generic, "genericFunction")) next
    tables[[op]] <- methods::getMethodsForDispatch(generic, inherited = TRUE)
    generics[[op]] <- generic
  }
  tables$resolve <- function(op, key) {
    signature <- strsplit(key, "#", fixed = TRUE)[[1L]]
    methods::selectMethod(generics[[op]], signature, optional = TRUE, doCache = TRUE)
    invisible(NULL)
  }
  tables
}

# R removes every local method from dispatch after this hook. Only methods
# introduced by amatrix belong to this unload. This also applies to inherited
# methods merged by R into a table where we add a new signature.
.onUnload <- function(libpath) {
  .Call(am_cpu_context, .amatrix_state, FALSE)
  ns <- environment(.onUnload)
  for (key in .amatrix_state$matrix_tables) {
    local <- ns[[key]]
    src <- getExportedValue("Matrix", key)
    if (!is.environment(local) || identical(local, src)) next
    inherited <- intersect(ls(local, all.names = TRUE), ls(src, all.names = TRUE))
    if (length(inherited)) rm(list = inherited, envir = local)
  }
  invisible(NULL)
}
