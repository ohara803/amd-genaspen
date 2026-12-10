# Source-semantic access-pattern addendum

Apply these rules after the base JSON-IR or Aspen rules.  They clarify how to
preserve source semantics across GPU languages and architectures.  They do not
provide operation totals for any application.

1. Classify each global-memory access from its dynamic address expression,
   independently of the application name, function name, or target GPU.
2. Preserve the canonical GenASPEN stride convention from the base rules:
   direct coalesced access such as `x[i]` or `x[i+c]`, where `i` is the logical
   work-item coordinate and `c` is fixed, uses `stride(0)`.  Do not reinterpret
   that notation as a literal broadcast distance.
3. Use the base rules' regular numeric stride convention for other affine
   addresses derived only from logical work-item coordinates, loop indices,
   compile-time constants, and scalar parameters.
4. Use `stencil(d)` when a regular access visits fixed neighbor offsets in `d`
   logical dimensions.  Do not relabel an indirect gather as a stencil.
5. Use `stride(sparse)` when an array-loaded index, search result, random
   choice, connectivity value, pointer lookup, or other data-dependent value
   determines the address of another global access.
6. Reserve `matrix` for dense affine row, column, or tile traversal.  A flat
   allocation, multidimensional declaration, or large table does not by itself
   make an access a matrix access.  Indirect table gathers remain `vector` with
   `stride(sparse)`.
7. Recursively account for reachable device helpers whose definitions are
   present in the supplied source.  Preserve call-site and loop repetition,
   count each source memory operation once, and do not turn local scalar or
   tuple reuse into additional global traffic.
8. Treat application context as authoritative only for supplied types, array
   shapes, launch conditions, active branches, and source-derived loop bounds.
   Never invent a FLOP, load, store, or Type total from an application name.
9. Preserve the source-derived access traits in the final Aspen model.  Do not
   change a trait merely to select a desired downstream performance equation.
10. Never serialize an empty Aspen `execute` block.  If a reachable helper has
    no modeled FLOPs, global loads, global stores, or modeled child calls, omit
    both that no-effect helper declaration and its no-effect call.  Do not add
    dummy work merely to make an empty block parse.
