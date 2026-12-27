#' Matrix constructors and utilities
#'
#' These are the original functions from \pkg{Matrix}. They retain their
#' original arguments, storage choices and return classes. Use
#' \code{\link{as_adgeMatrix}} or \code{\link{as_adgCMatrix}} to opt into
#' backend dispatch for a particular matrix.
#'
#' The version query, triplet aggregation, factor expansion and permutation
#' helpers are re-exported when supplied by the installed Matrix version.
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
