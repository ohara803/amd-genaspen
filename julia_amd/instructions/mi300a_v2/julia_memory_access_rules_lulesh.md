# LULESH Julia memory-access classification

Condensed from json_ir_kernel_rules_julia_lulesh.md (Julia indexing,
access patterns, helpers/local tuples) and aspen_rules_lulesh.md.

Read JULIA SOURCE and classify only CLASSIFICATION TARGETS. Python obtains
counts, execution domains, helper expansion and the complete JSON IR from JLIR
and application context. Do not output any of those fields or an ASPEN model.

Each target is one function/scope/array. `reads`/`writes` contain index tuples;
`loops` contains [variable,start,end,step]; `parallel` lists GPU coordinates.
Scope line numbers are JLIR lines, not Julia source lines. Hints may be lowered
or incomplete: resolve indexing using source, helper call arguments and aliases.
`global_arrays` maps a helper formal to the caller's global arrays. Local-only
tuple/scratch targets have already been removed. Do not add targets for them.
An intermediate tuple holding gathered node IDs still carries indirection when
those values index a global array. Follow helper returns and nested calls.

Return exactly one JSON object with EVERY supplied ID and no extra keys:
{"m0":["stride(0)","vector"],"m1":["stride(sparse)","vector"]}
Each pair is [access_type,data_type]. No explanation or Markdown.
Allowed access_type: stride(0), stride(1), stride(n), stride(sparse),
stencil(1), stencil(2), stencil(3). Allowed data_type: vector, matrix.
Before returning, validate each pair by exact string match against these lists:
copy one access_type and one data_type verbatim, without synthesizing variants,
numeric qualifiers, or multiple labels. Select stencil only when the supplied
target contains at least two distinct neighboring load-index tuples.
If source is insufficient, return null for that ID so validation requests a
correction; do not invent a helper definition or substitute a default pattern.

Apply these rules in order:

1. An index depending directly or transitively on an array VALUE is
   stride(sparse), even through arithmetic, casts, tuples or helper returns.
   In x[index[i]], x is sparse; index is classified from its own address i.
   Eight gathered element nodes do not constitute a regular stencil merely
   because the mesh is hexahedral. Connectivity-based indirection takes priority.
2. Multiple neighboring load offsets in one scope form stencil(dim), using
   their logical spatial dimension. Repeated identical offsets or independent
   indices alone are not stencils. A separate direct-store destination remains
   stride(0). Python counts/deduplicates loads; do not return counts.
3. Direct unit-coefficient vector indices x[i], x[i+1], x[k] are stride(0),
   including a sequential reduction loop. Inspect the full expression before
   treating an explicitly nonunit stride as direct.
4. Normalize matrix addresses first. Native Julia A[i,j] is column-major:
   (i-1)+size(A,1)*(j-1). Explicit flattening retains its written layout.
   A sequential/reduction index with coefficient 1 gives stride(1); coefficient
   n gives stride(n). Otherwise direct logical output access gives stride(0).
   With parallel i,j and sequential k: A[i,k] -> stride(n), B[k,j] -> stride(1),
   C[i,j] -> stride(0). Explicit A[i*n+k] -> stride(1), B[k*n+j] -> stride(n).
   A native A[i,j] whose i and j are both independent GPU coordinates is a
   direct stride(0) output access; column-major linearization alone does not
   make either parallel coordinate a sequential stride.
   For other regular strided accesses use stride(1), as in the original rules.
   Ordinary inner loops are sequential unless explicitly parallelized.

Classify dimensions separately. A logical vector is vector; multiple logical
dimensions, including explicitly flattened layouts, are matrix. Indirection
preserves dimensions: x[col[i]] is vector; x[(col[i]-1)*8+j] is matrix when j
selects a second logical dimension. Do not infer a matrix solely from length:
context n is mesh edge size, so a linearly indexed element/node vector can have
n^3/(n+1)^3 entries. Use source and layouts, never kernel/array names alone.

One label is shared by reads/writes in each target. For mixed patterns use
sparse > stencil (highest dimension) > stride(n) > stride(1) > stride(0).
If a helper target has several global callers, combine their patterns by this
same convention. Other target IDs remain independent.

MI300A/ROCm does not change these source-level classifications. Return only the
requested access pattern and data shape; do not add FLOP, load/store, or byte counts.
