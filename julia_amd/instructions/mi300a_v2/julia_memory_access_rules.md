# Julia source memory-access classification

Derived from json_ir_kernel_rules_julia.md Sections 2.7, 4, 5, 6 and the
helper/local-tuple rules in json_ir_kernel_rules_julia_lulesh.md.

Read the JULIA SOURCE and classify only the supplied CLASSIFICATION TARGETS.
Python computes execution counts, FLOPs, loads/stores, helper expansion and the
complete JSON IR. Do not produce those fields or an ASPEN model.

Each target identifies one function, JLIR scope and array. `reads`/`writes` are
lists of index tuples; `loops` lists [variable, start, end, step]. `parallel`
lists explicit GPU coordinates. Scope line numbers refer to JLIR, NOT Julia.
Index hints may be lowered or incomplete (especially atomic expressions); use
the source to recover their logical indexing. Do not infer patterns from names.
For helpers, follow source call arguments and aliases to identify indirect
indices. Some helper targets describe local tuple parameters: classify their
indexing too; Python excludes local-only memory effects during expansion.

Return exactly one JSON object mapping EVERY target ID to
`["access_type", "data_type"]`. No explanation, Markdown or additional keys.
Allowed access_type: stride(0), stride(1), stride(n), stride(sparse),
stencil(1), stencil(2), stencil(3). Allowed data_type: vector, matrix.
Example: {"m0":["stride(n)","matrix"],"m1":["stride(0)","vector"]}
If the source does not identify a target sufficiently, return null for that
target so validation can request a correction; do not invent missing code.

Apply these classification rules in order:

1. Indirect indexing has highest priority. If any target index depends directly
   or transitively on a VALUE loaded from another array, use stride(sparse).
   Preserve this dependency through scalar aliases, casts, tuples, helper
   returns and arithmetic. For x[index[i]], x is sparse; index itself is not.

2. Multiple neighboring load offsets of the same array in the same scope form
   stencil(dim). Use the logical spatial dimension, including flattened 2-D/3-D
   layouts. Repeating one identical offset alone is not a stencil; neither is
   b[i]*b[j] with independent i and j. Separate destination arrays with only a
   direct store remain stride(0). Do not count loads; Python handles duplicates.

3. Regular direct unit-coefficient vector accesses x[i], x[i+1] and x[k] are
   stride(0), including x[k] in a reduction loop. Explicit nonunit strides must
   be classified from the full index, not treated as direct vector accesses.

4. For matrices, first normalize the complete index. Native Julia A[i,j] is
   column-major: (i-1) + size(A,1)*(j-1). An explicitly flattened index keeps its
   written layout. With an inner sequential/reduction variable, coefficient 1
   means stride(1), coefficient n means stride(n). Otherwise a direct logical
   output access is stride(0). GPU coordinate ownership alone does not override
   the sequential-loop rule. For parallel i,j and sequential k:
   A[i,k] -> stride(n), B[k,j] -> stride(1), C[i,j] -> stride(0);
   A[i*n+k] -> stride(1), B[k*n+j] -> stride(n), C[i*n+j] -> stride(0).
   A native A[i,j] whose i and j are both independent GPU coordinates is a
   direct stride(0) output access; column-major linearization alone does not
   make either parallel coordinate a sequential stride.
   For other regular strided/ambiguous regular accesses use stride(1), following
   the original rules. Ordinary Julia inner loops are sequential unless explicit
   parallelization says otherwise; use the outer independent work-owner mapping.

Classify data_type separately: one logical dimension is vector; multiple logical
dimensions are matrix, including flattened layouts. Indirection does not erase
dimensions: x[col[i]] is vector, x[(col[i]-1)*inner_width+j] is matrix when
`inner_width` is the source-declared second dimension. A 3-D field is
also matrix in this IR. Application context can clarify layout, but array length
alone (for example n*n*n mesh nodes) does not make linear node indexing matrix.

The existing IR stores one aggregate label per scope/array, shared by its reads
and writes. When a target contains mixed patterns, preserve that convention:
sparse > stencil (highest dimension) > stride(n) > stride(1) > stride(0).
Do not propagate a classification to other IDs just because the array is shared.

MI300A/ROCm does not change these source-level classifications. Return only the
requested access pattern and data shape; do not add FLOP, load/store, or byte counts.
