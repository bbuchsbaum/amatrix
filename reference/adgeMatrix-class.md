# Dense general matrix with backend-dispatch metadata

`adgeMatrix` extends both `aMatrix` and `Matrix::dgeMatrix`, adding
backend-dispatch slots to a column-major dense double-precision matrix.
All arithmetic generics dispatch through the amatrix backend system
rather than directly to BLAS.

## Details

For direct Matrix factorizations and structural operations such as `lu`,
`Schur`, `forceSymmetric` and `pack`, a device-only result or a matrix
modified through a shared handle supplies its current values to Matrix.
Matrix chooses the storage and factor classes. The `qr` and `chol`
methods retain the backend-aware interface. Use
`with_amatrix(keep_classes = TRUE, code = ...)` to request the installed
Matrix classes for those methods as well.

## See also

[`adgeMatrix`](https://bbuchsbaum.github.io/amatrix/reference/adgeMatrix.md)
for the user-facing constructor,
[`adgCMatrix`](https://bbuchsbaum.github.io/amatrix/reference/adgCMatrix.md)
for the sparse counterpart
