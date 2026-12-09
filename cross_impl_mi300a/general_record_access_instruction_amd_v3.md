# General record-access and indirect-indexing addendum

Apply these rules in addition to the existing JSON-IR and Aspen rules. They
clarify source-semantic accounting and are independent of any one application.
They take precedence over any optional helper/call representation in a base
prompt.

1. Recursively inspect every reachable device helper whose definition is
   present in the supplied source. Inline its arithmetic and global-memory
   effects into the caller while preserving the source control-flow and
   execution-count expressions. Do not emit a top-level `helpers` array and do
   not leave reachable helper calls unresolved. Build the summary bottom-up
   from leaf helpers, multiply each summary by its source call-site and loop
   repetition, and retain every reachable effect; flattening must never mean
   dropping a helper's work.
2. Count a global-memory operation when the source performs the memory access,
   not once for every later arithmetic use of the loaded value. Reuse of a
   previously loaded local value does not create another global-memory access.
3. Use exactly one mutually exclusive accounting granularity for records and
   aggregate values. Either count one record element with the record byte size,
   or count the actual independently loaded fields with their scalar byte
   sizes. Never multiply a field count by the whole-record byte size, and never
   add both representations of the same source access. In particular, if `k`
   source expressions each load one whole record, emit `k` record-element
   loads—not `k` times the number of scalar fields. Field expansion is valid
   only when each field is modeled with its scalar byte size instead of the
   record byte size.
4. Infer an Aspen access pattern from the dynamic address relation in the
   source, not merely from the declared rank or flattened storage size. An
   address selected through an index array is an indirect sparse gather or
   scatter and must use vector data type even when the underlying allocation
   represents a flattened multidimensional object. Reserve matrix data type
   for dense source computations that actually traverse rows, columns, or
   tiles through affine indices; do not combine matrix data type with a
   data-dependent sparse access. Use `stride(1)` only when the dynamic address
   is a unit-stride affine function of the logical thread coordinate, and use
   `stride(0)` only for a broadcast address shared by the active threads.
   Addresses involving array-loaded indices, search results, random choices,
   or other non-affine data-dependent values must remain `stride(sparse)`; do
   not relabel them as dense merely to satisfy another validation rule.
5. Count only global-memory traffic. Do not model registers, scalar temporaries,
   thread-local tuples, or small fixed local arrays as global arrays.
6. When application context supplies an active path or a source-derived
   expected iteration count for data-dependent control flow, use it as the
   corresponding symbolic execution-count factor. Do not replace such a loop
   with one iteration, and do not create a numeric total absent from the
   supplied source or context.
7. Every JSON-IR execute block must have an empty `calls` list after reachable
   helper expansion. The final Aspen model must contain only explicit execute,
   FLOP, load, and store effects for those helpers.
8. Preserve symbolic problem-size expressions from the source and application
   context. Declare `param n = $SIZE` and set
   `param cuda_logical_threads = n` in the final Aspen model.
