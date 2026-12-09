## SpMM and LULESH campaign correction

Apply these rules only when the application context identifies SpMM or LULESH.

1. Treat the application context as authoritative for the meaning of `n`,
   derived problem sizes, element types, and global-array extents. Do not
   redefine `n` as the logical thread count.
2. For LULESH, `n` is the mesh edge length. Substitute `numElem = n*n*n`,
   `numNode = (n+1)*(n+1)*(n+1)`, `numNodeBC = (n+1)*(n+1)`, and the total
   node-to-element corner-list traversal count `8*n*n*n` where those source
   quantities control execution. Keep these expressions symbolic in `n`.
3. For SpMM, `n` is `nnz` and `NUM_VECS` is 1024. Count a memory operation at
   its actual lexical execution scope: `row[i]` and `col[i]` execute once per
   nonzero, while operations in the `j` loop execute `n*1024` times.
   Count two floating-point operations per loop iteration: one multiplication
   for `vals[i] * matrix[...]` and one addition performed by `atomicAdd`.
   `atomicAdd(result_address, value)` is a read-modify-write and therefore
   contributes one load and one store of `result` per invocation.
4. Use 4-byte `int`, `Index_t`, and `Int_t` elements and 8-byte `double` and
   `Real_t` elements. Do not turn integer arrays into double arrays.

Derive all remaining arithmetic and memory operations from the supplied source;
do not copy or target a pre-existing prediction value. Never emit an empty
`execute` block; derive its operations from the source or omit the empty block.
