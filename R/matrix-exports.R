#' Matrix constructors and utilities
#'
#' These are the original functions from \pkg{Matrix}. They retain their
#' original arguments, storage choices and return classes. Use
#' \code{\link{as_adgeMatrix}} or \code{\link{as_adgCMatrix}} to opt into
#' backend dispatch for a particular matrix.
#'
#' Downstream packages can import the installed Matrix classes and S4
#' methods through \pkg{amatrix}. The dot-prefixed helpers exported by Matrix
#' are also available, including \code{.bdiag} and \code{.sparseDiagonal}.
#' Their signatures and availability follow the installed version.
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
#' @importFrom Matrix det determinant
#' @export det
#' @aliases det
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
#' @rawNamespace exportPattern("^(qr[.]X|uniqTsparse|cBind|rBind|Matrix[.]Version|aggregateT|asUniqueT|isUniqueT)$")
#' @rawNamespace exportPattern("^(expand1|expand2|asPerm|invertPerm|isPerm|signPerm)$")
#' @rawNamespace exportPattern("^([.]M2C|[.]M2R|[.]M2T|[.]M2gen|[.]M2kind|[.]M2m|[.]M2packed|[.]M2unpacked|[.]M2v|[.]ind2dense|[.]ind2sparse|[.]tCRT|[.]M2V|[.]m2V)$")
#' @rawNamespace exportPattern("^[.]__C__(BunchKaufmanFactorization|QR|SchurFactorization|copMatrix|ndiMatrix|pcorMatrix|xsparseVector)$")
#' @rawNamespace exportPattern("^[.]__T__(all|any|prod|sum|as[.]complex|expand[12]|qr[.]X):")
#' @aliases qr.X
#' @importFrom Matrix is.null.DN c.sparseVector
#' @export is.null.DN c.sparseVector
#' @aliases is.null.DN c.sparseVector
#' @aliases uniqTsparse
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
#' @aliases Matrix.Version
#' @aliases aggregateT asUniqueT isUniqueT
#' @aliases expand1 expand2
#' @aliases asPerm invertPerm isPerm signPerm
#' @importFrom Matrix %&%
#' @section Additional exports:
#' The package follows the Matrix release installed alongside it. Some
#' releases rename or retire low-level conversions and factorization classes.
#' Use \code{getNamespaceExports("Matrix")} to check availability.
#' @rawNamespace importFrom(Matrix,..2dge,.C2nC,.CR2RC,.CR2T,.M2diag,.M2sym,.M2tri,.SuiteSparse_version,.T2CR)
#' @rawNamespace export(..2dge,.C2nC,.CR2RC,.CR2T,.M2diag,.M2sym,.M2tri,.SuiteSparse_version,.T2CR)
#' @rawNamespace importFrom(Matrix,.T2Cmat,.asmatrix,.bdiag,.dense2g,.dense2kind,.dense2m,.dense2sparse,.dense2sy)
#' @rawNamespace export(.T2Cmat,.asmatrix,.bdiag,.dense2g,.dense2kind,.dense2m,.dense2sparse,.dense2sy)
#' @rawNamespace importFrom(Matrix,.dense2v,.diag.dsC,.diag2dense,.diag2mat,.diag2sT,.diag2sparse,.diag2tT)
#' @rawNamespace export(.dense2v,.diag.dsC,.diag2dense,.diag2mat,.diag2sT,.diag2sparse,.diag2tT)
#' @rawNamespace importFrom(Matrix,.diagN2U,.diagU2N,.dsy2dsp,.dsy2mat,.dxC2mat,.formatSparseSimple,.m2dense)
#' @rawNamespace export(.diagN2U,.diagU2N,.dsy2dsp,.dsy2mat,.dxC2mat,.formatSparseSimple,.m2dense)
#' @rawNamespace importFrom(Matrix,.m2dgC,.m2lgC,.m2ngC,.m2ngCn,.m2ngTn,.m2sparse,.n2dgT,.nC2d,.nC2l)
#' @rawNamespace export(.m2dgC,.m2lgC,.m2ngC,.m2ngCn,.m2ngTn,.m2sparse,.n2dgT,.nC2d,.nC2l)
#' @rawNamespace importFrom(Matrix,.solve.dgC.chol,.solve.dgC.lu,.solve.dgC.qr,.sparse2dense,.sparse2g)
#' @rawNamespace export(.solve.dgC.chol,.solve.dgC.lu,.solve.dgC.qr,.sparse2dense,.sparse2g)
#' @rawNamespace importFrom(Matrix,.sparse2kind,.sparse2m,.sparse2v,.sparseDiagonal,.symDiagonal,.tCR2RC)
#' @rawNamespace export(.sparse2kind,.sparse2m,.sparse2v,.sparseDiagonal,.symDiagonal,.tCR2RC)
#' @rawNamespace importFrom(Matrix,.trDiagonal,.updateCHMfactor,.validateCsparse)
#' @rawNamespace export(.trDiagonal,.updateCHMfactor,.validateCsparse)
#' @rawNamespace importClassesFrom(Matrix,BunchKaufman,CHMfactor,CHMsimpl,CHMsuper,Cholesky,CholeskyFactorization)
#' @rawNamespace exportClasses(BunchKaufman,CHMfactor,CHMsimpl,CHMsuper,Cholesky,CholeskyFactorization)
#' @rawNamespace importClassesFrom(Matrix,CsparseMatrix,LU,Matrix,MatrixFactorization,RsparseMatrix,Schur,TsparseMatrix)
#' @rawNamespace exportClasses(CsparseMatrix,LU,Matrix,MatrixFactorization,RsparseMatrix,Schur,TsparseMatrix)
#' @rawNamespace importClassesFrom(Matrix,abIndex,atomicVector,compMatrix,corMatrix,dCHMsimpl,dCHMsuper,dMatrix)
#' @rawNamespace exportClasses(abIndex,atomicVector,compMatrix,corMatrix,dCHMsimpl,dCHMsuper,dMatrix)
#' @rawNamespace importClassesFrom(Matrix,ddenseMatrix,ddiMatrix,denseLU,denseMatrix,dgRMatrix,dgTMatrix)
#' @rawNamespace exportClasses(ddenseMatrix,ddiMatrix,denseLU,denseMatrix,dgCMatrix,dgRMatrix,dgTMatrix)
#' @rawNamespace importClassesFrom(Matrix,diagonalMatrix,dpoMatrix,dppMatrix,dsCMatrix,dsRMatrix,dsTMatrix)
#' @rawNamespace exportClasses(dgeMatrix,diagonalMatrix,dpoMatrix,dppMatrix,dsCMatrix,dsRMatrix,dsTMatrix)
#' @rawNamespace importClassesFrom(Matrix,dspMatrix,dsparseMatrix,dsparseVector,dsyMatrix,dtCMatrix,dtRMatrix,dtTMatrix)
#' @rawNamespace exportClasses(dspMatrix,dsparseMatrix,dsparseVector,dsyMatrix,dtCMatrix,dtRMatrix,dtTMatrix)
#' @rawNamespace importClassesFrom(Matrix,dtpMatrix,dtrMatrix,generalMatrix,iMatrix,indMatrix,index,isparseVector)
#' @rawNamespace exportClasses(dtpMatrix,dtrMatrix,generalMatrix,iMatrix,indMatrix,index,isparseVector)
#' @rawNamespace importClassesFrom(Matrix,lMatrix,ldenseMatrix,ldiMatrix,lgCMatrix,lgRMatrix,lgTMatrix,lgeMatrix)
#' @rawNamespace exportClasses(lMatrix,ldenseMatrix,ldiMatrix,lgCMatrix,lgRMatrix,lgTMatrix,lgeMatrix)
#' @rawNamespace importClassesFrom(Matrix,lsCMatrix,lsRMatrix,lsTMatrix,lspMatrix,lsparseMatrix,lsparseVector,lsyMatrix)
#' @rawNamespace exportClasses(lsCMatrix,lsRMatrix,lsTMatrix,lspMatrix,lsparseMatrix,lsparseVector,lsyMatrix)
#' @rawNamespace importClassesFrom(Matrix,ltCMatrix,ltRMatrix,ltTMatrix,ltpMatrix,ltrMatrix,nCHMsimpl,nCHMsuper,nMatrix)
#' @rawNamespace exportClasses(ltCMatrix,ltRMatrix,ltTMatrix,ltpMatrix,ltrMatrix,nCHMsimpl,nCHMsuper,nMatrix)
#' @rawNamespace importClassesFrom(Matrix,ndenseMatrix,ngCMatrix,ngRMatrix,ngTMatrix,ngeMatrix,nsCMatrix,nsRMatrix)
#' @rawNamespace exportClasses(ndenseMatrix,ngCMatrix,ngRMatrix,ngTMatrix,ngeMatrix,nsCMatrix,nsRMatrix)
#' @rawNamespace importClassesFrom(Matrix,nsTMatrix,nspMatrix,nsparseMatrix,nsparseVector,nsyMatrix,ntCMatrix,ntRMatrix)
#' @rawNamespace exportClasses(nsTMatrix,nspMatrix,nsparseMatrix,nsparseVector,nsyMatrix,ntCMatrix,ntRMatrix)
#' @rawNamespace importClassesFrom(Matrix,ntTMatrix,ntpMatrix,ntrMatrix,number,pBunchKaufman,pCholesky,pMatrix)
#' @rawNamespace exportClasses(ntTMatrix,ntpMatrix,ntrMatrix,number,pBunchKaufman,pCholesky,pMatrix)
#' @rawNamespace importClassesFrom(Matrix,packedMatrix,replValue,rleDiff,sparseLU,sparseMatrix,sparseQR,sparseVector)
#' @rawNamespace exportClasses(packedMatrix,replValue,rleDiff,sparseLU,sparseMatrix,sparseQR,sparseVector)
#' @rawNamespace importClassesFrom(Matrix,symmetricMatrix,triangularMatrix,unpackedMatrix,zMatrix,zsparseVector)
#' @rawNamespace exportClasses(symmetricMatrix,triangularMatrix,unpackedMatrix,zMatrix,zsparseVector)
#' @rawNamespace importMethodsFrom(Matrix,"%%","%&%","%/%","&","*","+","-","/")
#' @rawNamespace exportMethods("%%","%&%","%/%","&","*","+","-","/")
#' @rawNamespace importMethodsFrom(Matrix,BunchKaufman,Cholesky,Compare,Schur,"^")
#' @rawNamespace exportMethods(BunchKaufman,Cholesky,Compare,Schur,"^")
#' @rawNamespace importMethodsFrom(Matrix,anyNA,as.integer,as.logical,as.vector,band)
#' @rawNamespace exportMethods(anyNA,as.integer,as.logical,as.vector,band)
#' @rawNamespace importMethodsFrom(Matrix,expand,expm,facmul,forceSymmetric,is.finite)
#' @rawNamespace exportMethods(expand,expm,facmul,forceSymmetric,is.finite)
#' @rawNamespace importMethodsFrom(Matrix,is.infinite,is.na,is.nan,isDiagonal,isTriangular)
#' @rawNamespace exportMethods(is.infinite,is.na,is.nan,isDiagonal,isTriangular)
#' @rawNamespace importMethodsFrom(Matrix,lu,nnzero,pack,rep,skewpart,symmpart)
#' @rawNamespace exportMethods(lu,nnzero,pack,rep,skewpart,symmpart)
#' @rawNamespace importMethodsFrom(Matrix,tril,triu,unpack,updown,writeMM)
#' @rawNamespace exportMethods(tril,triu,unpack,updown,writeMM)
#' @aliases ..2dge .C2nC .CR2RC .CR2T .M2diag .M2sym .M2tri .SuiteSparse_version .T2CR
#' @aliases .T2Cmat .asmatrix .bdiag .dense2g .dense2kind .dense2m .dense2sparse
#' @aliases .dense2sy .dense2v .diag.dsC .diag2dense .diag2mat .diag2sT .diag2sparse
#' @aliases .diag2tT .diagN2U .diagU2N .dsy2dsp .dsy2mat .dxC2mat .formatSparseSimple
#' @aliases .m2dense .m2dgC .m2lgC .m2ngC .m2ngCn .m2ngTn .m2sparse .n2dgT .nC2d .nC2l
#' @aliases .solve.dgC.chol .solve.dgC.lu .solve.dgC.qr .sparse2dense .sparse2g
#' @aliases .sparse2kind .sparse2m .sparse2v .sparseDiagonal .symDiagonal .tCR2RC
#' @aliases .trDiagonal .updateCHMfactor .validateCsparse .M2C .M2R .M2T .M2gen .M2kind
#' @aliases .M2m .M2packed .M2unpacked .M2v .ind2dense .ind2sparse .tCRT .M2V .m2V
#' @exportMethod drop
#' @export %&%
#' @aliases summary diff rcond chol2inv drop %&%
#'   Matrix sparseMatrix Diagonal bdiag drop0 nnzero rsparsematrix
#'   sparseVector bandSparse sparse.model.matrix forceSymmetric
#'   tril triu rankMatrix Cholesky lu nearPD readMM writeMM
NULL

#' Matrix classes available to downstream packages
#'
#' The class definitions come from the installed version of \\pkg{Matrix}.
#' For example, a package can use
#' \\code{importClassesFrom(amatrix, dgeMatrix, dgCMatrix)} in its
#' \\file{NAMESPACE}. Existing objects keep their original Matrix class and
#' defining package. Class names for some factorizations and structured
#' matrices vary by release.
#'
#' Use \\code{help("dgeMatrix-class", package = "Matrix")} or the corresponding
#' class name for details on representation and methods. See
#' \\code{\\link{as_adgeMatrix}} and \\code{\\link{as_adgCMatrix}} for
#' backend-aware subclasses.
#' @name matrix-classes
#' @aliases BunchKaufman-class BunchKaufmanFactorization-class CHMfactor-class
#' @aliases CHMsimpl-class CHMsuper-class Cholesky-class CholeskyFactorization-class
#' @aliases CsparseMatrix-class LU-class Matrix-class MatrixFactorization-class QR-class
#' @aliases RsparseMatrix-class Schur-class SchurFactorization-class TsparseMatrix-class
#' @aliases abIndex-class atomicVector-class compMatrix-class copMatrix-class
#' @aliases corMatrix-class dCHMsimpl-class dCHMsuper-class dMatrix-class ddenseMatrix-class
#' @aliases ddiMatrix-class denseLU-class denseMatrix-class dgCMatrix-class dgRMatrix-class
#' @aliases dgTMatrix-class dgeMatrix-class diagonalMatrix-class dpoMatrix-class
#' @aliases dppMatrix-class dsCMatrix-class dsRMatrix-class dsTMatrix-class dspMatrix-class
#' @aliases dsparseMatrix-class dsparseVector-class dsyMatrix-class dtCMatrix-class
#' @aliases dtRMatrix-class dtTMatrix-class dtpMatrix-class dtrMatrix-class
#' @aliases generalMatrix-class iMatrix-class indMatrix-class index-class
#' @aliases isparseVector-class lMatrix-class ldenseMatrix-class ldiMatrix-class
#' @aliases lgCMatrix-class lgRMatrix-class lgTMatrix-class lgeMatrix-class lsCMatrix-class
#' @aliases lsRMatrix-class lsTMatrix-class lspMatrix-class lsparseMatrix-class
#' @aliases lsparseVector-class lsyMatrix-class ltCMatrix-class ltRMatrix-class
#' @aliases ltTMatrix-class ltpMatrix-class ltrMatrix-class nCHMsimpl-class nCHMsuper-class
#' @aliases nMatrix-class ndenseMatrix-class ndiMatrix-class ngCMatrix-class ngRMatrix-class
#' @aliases ngTMatrix-class ngeMatrix-class nsCMatrix-class nsRMatrix-class nsTMatrix-class
#' @aliases nspMatrix-class nsparseMatrix-class nsparseVector-class nsyMatrix-class
#' @aliases ntCMatrix-class ntRMatrix-class ntTMatrix-class ntpMatrix-class ntrMatrix-class
#' @aliases number-class pBunchKaufman-class pCholesky-class pMatrix-class
#' @aliases packedMatrix-class pcorMatrix-class replValue-class rleDiff-class sparseLU-class
#' @aliases sparseMatrix-class sparseQR-class sparseVector-class symmetricMatrix-class
#' @aliases triangularMatrix-class unpackedMatrix-class xsparseVector-class zMatrix-class
#' @aliases zsparseVector-class
NULL
