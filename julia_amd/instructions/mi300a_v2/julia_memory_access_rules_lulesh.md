# General Julia memory-access classification (MI300A v2)

This prompt is application-independent. Read the supplied source and classify
only the requested targets. Do not infer a classification from a function,
kernel, benchmark, or array name. Do not output counts or ASPEN.

Return exactly one JSON object that maps every target ID to
`["access_type","data_type"]`. Allowed access types are `stride(0)`,
`stride(1)`, `stride(n)`, `stride(sparse)`, `stencil(1)`, `stencil(2)`, and
`stencil(3)`. Allowed data types are `vector` and `matrix`. Return `null` for a
target whose supplied source is insufficient; do not invent missing structure.

Apply these rules in order:

1. Follow aliases, helper arguments, tuples, casts, and arithmetic. If a target
   index depends on a value loaded from another array, classify the target as
   `stride(sparse)`. The index array itself is classified from its own access.
2. Multiple neighboring offsets of the same logical field in one spatial
   operation form `stencil(d)`, where `d` is the number of logical spatial
   dimensions. Repeating one identical offset is not a stencil.
3. A regular direct unit-progress vector access is `stride(0)`.
4. For a multidimensional or flattened matrix, normalize the full index. An
   inner sequential coordinate with unit coefficient gives `stride(1)`; with a
   leading-dimension coefficient it gives `stride(n)`. A direct output-element
   access is `stride(0)`. Ordinary inner loops are sequential unless the source
   explicitly maps them to independent parallel coordinates.
5. Classify one logical dimension as `vector` and multiple logical dimensions
   as `matrix`, including flattened layouts. Indirection does not erase the
   source's dimensionality.

For a compound or atomic update, classify the destination index in the same way
as any other access; the count generator separately handles read-modify-write.
When one requested target contains mixed patterns, use the existing aggregate
precedence: sparse, then stencil of highest dimension, then stride(n), stride(1),
and stride(0). Do not propagate a classification between unrelated targets.
