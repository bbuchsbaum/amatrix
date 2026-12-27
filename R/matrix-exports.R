#' Matrix constructors and utilities
#'
#' These are the original functions from \pkg{Matrix}. They retain their
#' original arguments, storage choices and return classes. Use
#' \code{\link{as_adgeMatrix}} or \code{\link{as_adgCMatrix}} to opt into
#' backend dispatch for a particular matrix.
#'
#' The version query, triplet aggregation, factor expansion and permutation
#' helpers are re-exported when supplied by the installed Matrix version.
#' The installed version also determines whether \code{qr.X} has a sparse
#' method and whether \code{uniqTsparse} is deprecated. Prefer
#' \code{asUniqueT} when available. The legacy \code{cBind} and \code{rBind}
#' bindings preserve Matrix's defunct diagnostics. Use \code{cbind} and
#' \code{rbind} in working code.
#'
#' @examples
#' x <- sparseMatrix(i = 1:2, j = 2:1, x = c(3, 4))
#' nnzero(x + Diagonal(2))
#' crossprod(as_adgCMatrix(x))
#' @name matrix-exports
#' @importFrom Matrix determinant
#' @importMethodsFrom Matrix summary diff rcond chol2inv drop
#' @exportMethod summary
#' @exportMethod determinant
#' @exportMethod diff
#' @exportMethod rcond
#' @exportMethod chol2inv
#' @importMethodsFrom Matrix all.equal format head tail image print toeplitz unname update zapsmall diag<-
#' @exportMethod all.equal
#' @exportMethod format
#' @exportMethod head
#' @exportMethod tail
#' @exportMethod image
#' @exportMethod print
#' @exportMethod toeplitz
#' @exportMethod unname
#' @exportMethod update
#' @exportMethod zapsmall
#' @exportMethod diag<-
#' @aliases all.equal format head tail image print toeplitz unname update zapsmall diag<-
#' @rawNamespace if ("qr.X" %in% getNamespaceExports("Matrix")) {
#'   importMethodsFrom(Matrix,qr.X)
#'   exportMethods(qr.X)
#' }
#' @aliases qr.X
#' @importFrom Matrix is.null.DN c.sparseVector
#' @export is.null.DN c.sparseVector
#' @aliases is.null.DN c.sparseVector
#' @rawNamespace if ("uniqTsparse" %in% getNamespaceExports("Matrix")) {
#'   importFrom(Matrix,uniqTsparse)
#'   export(uniqTsparse)
#' }
#' @aliases uniqTsparse
#' @rawNamespace if ("cBind" %in% getNamespaceExports("Matrix")) {
#'   importFrom(Matrix,cBind)
#'   export(cBind)
#' }
#' @rawNamespace if ("rBind" %in% getNamespaceExports("Matrix")) {
#'   importFrom(Matrix,rBind)
#'   export(rBind)
#' }
#' @aliases cBind rBind
#' @importFrom Matrix Arith Compare Logic Math Math2 Ops Summary cbind2 rbind2 coerce
#' @export Arith Compare Logic Math Math2 Ops Summary cbind2 rbind2 coerce show
#' @aliases Arith Compare Logic Math Math2 Ops Summary cbind2 rbind2 coerce show
#' @rawNamespace if (getRversion() >= "4.4.0") {
#'   importFrom(Matrix,crossprod,tcrossprod)
#'   export(crossprod,tcrossprod)
#' }
#' @aliases crossprod tcrossprod
#' @importFrom Matrix sparseMatrix Diagonal bdiag drop0 nnzero rsparsematrix
#' @importFrom Matrix sparseVector bandSparse sparse.model.matrix forceSymmetric
#' @importFrom Matrix tril triu rankMatrix Cholesky lu nearPD readMM writeMM
#' @export Matrix sparseMatrix Diagonal bdiag drop0 nnzero rsparsematrix
#' @export sparseVector bandSparse sparse.model.matrix forceSymmetric
#' @export tril triu rankMatrix Cholesky lu nearPD readMM writeMM
#' @importFrom Matrix band isDiagonal isTriangular pack unpack symmpart skewpart
#' @export band isDiagonal isTriangular pack unpack symmpart skewpart
#' @aliases band isDiagonal isTriangular pack unpack symmpart skewpart
#' @importFrom Matrix expand expm Schur BunchKaufman KhatriRao fac2sparse spMatrix
#' @export expand expm Schur BunchKaufman KhatriRao fac2sparse spMatrix
#' @aliases expand expm Schur BunchKaufman KhatriRao fac2sparse spMatrix
#' @importFrom Matrix condest qrR updown readHB dmperm diagN2U diagU2N isLDL onenormest Hilbert
#' @export condest qrR updown readHB dmperm diagN2U diagU2N isLDL onenormest Hilbert
#' @aliases condest qrR updown readHB dmperm diagN2U diagU2N isLDL onenormest Hilbert
#' @importFrom Matrix rowScale colScale dimScale fac2Sparse facmul mat2triplet anyDuplicatedT
#' @export rowScale colScale dimScale fac2Sparse facmul mat2triplet anyDuplicatedT
#' @aliases rowScale colScale dimScale fac2Sparse facmul mat2triplet anyDuplicatedT
#' @importFrom Matrix qr2rankMatrix invPerm MatrixClass T2graph graph2T
#' @export qr2rankMatrix invPerm MatrixClass T2graph graph2T
#' @aliases qr2rankMatrix invPerm MatrixClass T2graph graph2T
#' @importFrom Matrix formatSparseM formatSpMatrix printSpMatrix printSpMatrix2 abIseq abIseq1 rep2abI
#' @export formatSparseM formatSpMatrix printSpMatrix printSpMatrix2 abIseq abIseq1 rep2abI
#' @aliases formatSparseM formatSpMatrix printSpMatrix printSpMatrix2 abIseq abIseq1 rep2abI
#' @rawNamespace if ("Matrix.Version" %in% getNamespaceExports("Matrix")) {
#'   importFrom(Matrix,Matrix.Version)
#'   export(Matrix.Version)
#' }
#' @aliases Matrix.Version
#' @rawNamespace if (all(c("aggregateT", "asUniqueT", "isUniqueT") %in% getNamespaceExports("Matrix"))) {
#'   importFrom(Matrix,aggregateT,asUniqueT,isUniqueT)
#'   export(aggregateT,asUniqueT,isUniqueT)
#' }
#' @aliases aggregateT asUniqueT isUniqueT
#' @rawNamespace if (all(c("expand1", "expand2") %in% getNamespaceExports("Matrix"))) {
#'   importFrom(Matrix,expand1,expand2)
#'   export(expand1,expand2)
#' }
#' @aliases expand1 expand2
#' @rawNamespace if (all(c("asPerm", "invertPerm", "isPerm", "signPerm") %in% getNamespaceExports("Matrix"))) {
#'   importFrom(Matrix,asPerm,invertPerm,isPerm,signPerm)
#'   export(asPerm,invertPerm,isPerm,signPerm)
#' }
#' @aliases asPerm invertPerm isPerm signPerm
#' @importFrom Matrix %&%
#' @exportMethod drop
#' @export %&%
#' @aliases summary diff rcond chol2inv drop %&%
#'   Matrix sparseMatrix Diagonal bdiag drop0 nnzero rsparsematrix
#'   sparseVector bandSparse sparse.model.matrix forceSymmetric
#'   tril triu rankMatrix Cholesky lu nearPD readMM writeMM
NULL

# base::det calls the S3 determinant in base's namespace. Give Matrix
# inputs an S4 entry point even when only amatrix is attached.
#' @exportMethod det
#' @noRd
setMethod("det", "Matrix", function(x, ...) Matrix::det(x, ...))
