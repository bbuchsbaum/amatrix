# Matrix classes available to downstream packages

The class definitions come from the installed version of Matrix. For
example, a package can use
`importClassesFrom(amatrix, dgeMatrix, dgCMatrix)` in its `NAMESPACE`.
Existing objects keep their original Matrix class and defining package.
Class names for some factorizations and structured matrices vary by
release.

## Details

Use
[`help("dgeMatrix-class", package = "Matrix")`](https://rdrr.io/pkg/Matrix/man/dgeMatrix-class.html)
or the corresponding class name for details on representation and
methods. See
[`as_adgeMatrix`](https://bbuchsbaum.github.io/amatrix/reference/as_adgeMatrix.md)
and
[`as_adgCMatrix`](https://bbuchsbaum.github.io/amatrix/reference/as_adgCMatrix.md)
for backend-aware subclasses.
