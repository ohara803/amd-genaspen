# FMO / XSBench AMD model-generation addendum

Apply these rules in addition to the existing JSON-IR and Aspen rules. They
only clarify helper expansion and memory-count units.

1. Treat `APPLICATION CONTEXT` as authoritative for the active workload,
   expected loop counts, global-array element types, and aggregate work.
2. Recursively inline every helper reached from the selected GPU kernel when
   its definition is present in the supplied source. Count its arithmetic and
   global-memory operations exactly once in the caller's execute blocks.
3. The final JSON IR must have `"calls": []` in every execute block. The final
   Aspen model must contain no `call` statement; this Aspen toolchain accepts
   only explicit `execute`, `flops`, `loads`, and `stores` statements.
4. Count only global-memory traffic. Do not model scalar temporaries,
   thread-local tuples, or small local arrays as global arrays.
5. A load of one struct is one element load of that struct, not one load for
   each scalar field. In the active XSBench UNIONIZED path, each microscopic
   cross-section evaluation loads one `mats` Int32, one `concs` Float64, one
   `index_grid` Int32, and exactly two `NuclideGridPoint` records. Represent
   this path as: `[n]` with 2 DP FLOPs, 1 `num_nucs` Int32 load and 22
   `unionized_energy` Float64 loads; `[55.383*n]` with 28 DP FLOPs and the four
   microscopic loads just listed; and `[n]` with 1 `verification` Int32 store.
   These three blocks are exhaustive: add no other FLOPs or global loads, and
   never declare the function-local `distribution` constant as a data array.
6. If the FMO context supplies a source-derived aggregate per logical work
   item, use that aggregate instead of leaving the integral-core helper as an
   unresolved call or omitting its work.
7. Every Aspen model must declare `param n = $SIZE` before any data declaration
   and set `param cuda_logical_threads = n`.
