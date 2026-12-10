# CUDA / Julia Kernel to JSON Translation Rules

## TASK
You are an agent whose job is to describe the kernel characteristics of CUDA or Julia kernels in the same JSON IR format. Follow these rules when writing your JSON. For Julia input, apply Section 2.7 as well.

**Assumption:** All arrays contain double precision values unless specified otherwise.

---

## 1. JSON STRUCTURE

### 1.1 Complete JSON Schema
```json
{
  "kernel_name": "string",
  "cuda_logical_threads": "expression using n",
  "arrays": ["array_names"],
  "execute_blocks": [
    {
      "execution_count": "expression",
      "flops": number,
      "memory_operations": {
        "array_name": {
          "loads": number,
          "stores": number,
          "data_type": "vector|matrix<, shared>",
          "access_type": "stride(0)|stride(1)|stride(n)|stride(sparse)|stencil(dim)"
        }
      },
      "calls": ["additional", "function", "calls"]
    },
  ]
}
```

### 1.1.1 Optional Julia Helper Models

Keep the JSON structure in Section 1.1 unchanged for ordinary Julia kernels and microbenchmarks.

When a Julia `@kernel` function calls a reachable `@inline function` or ordinary helper function whose complete definition is present in the input, an optional top-level `helpers` array MAY be added.

Use the same `execute_blocks` structure for helpers:

```json
"helpers": [
  {
    "name": "helper_name",
    "execute_blocks": [
      {
        "execution_count": "1",
        "flops": 0,
        "memory_operations": {},
        "calls": []
      }
    ]
  }
]
```

A helper's `execution_count` is relative to ONE invocation of that helper. The caller supplies the outer kernel/thread repetition.

If a helper call is represented in `calls`, do not also expand that helper's FLOPs into the caller.

Model each reachable helper definition only once. Do not invent helper definitions when the body is absent from the input.

### 1.2 Multiple Execute Blocks
- Use separate execution blocks for operations that execute at different frequencies
- Execute blocks represent operations happening at different iteration counts
- Example: Outer loop operations vs nested loop operations require separate blocks
- `flops`, `loads`, and `stores` are counts for one execution of that block. Put repetition only in `execution_count`; do not multiply by the same loop factor again inside `flops`, `loads`, or `stores`.
- If a scalar accumulator is updated inside a loop and an output array is written only after the loop, put the loop computation and the final array store in separate execute blocks.
- Never create an empty execute block. If a scope has 0 FLOPs, no loads/stores, and no calls, omit it.
- A loop containing floating-point arithmetic MUST produce a nonzero `flops` block even if it has no array memory operations.

---

## 2. EXECUTION COUNT

### 2.1 Thread-Level Parallelism
- **Simple parallel (n threads):** `"execution_count": "n"`
- **2D thread grid (n×m threads):** `"execution_count": "n*m"`
- **3D thread grid:** `"execution_count": "n*m*p"`

### 2.2 Combined Thread and Loop Parallelism
- **Threads + internal loop:** `"execution_count": "N*K"`
  - N threads each executing K loop iterations
  - Example: `for(int k=0; k<K; k++)` inside kernel with N threads
- **Sequential loops combine multiplicatively** with parallel dimensions

### 2.3 Special Patterns
- **Triangular loop:** Use the exact count `"execution_count": "n*(n+1)/2"` when the loop bounds are known.
- If another independent dimension of size `n` surrounds that triangular work, multiply it once in `execution_count`, for example `"n*n*(n+1)/2"`. Keep `flops`, `loads`, and `stores` as per-execution numeric counts.

### 2.4 Standard CUDA Thread Indexing
```c
// 1D: i = blockIdx.x * blockDim.x + threadIdx.x
// 2D: i = blockIdx.x * blockDim.x + threadIdx.x
//     j = blockIdx.y * blockDim.y + threadIdx.y
// 3D: Similar pattern for z dimension
```

### 2.5 CUDA Logical Threads
Add a top-level field named `cuda_logical_threads` for warp estimation:
```json
"cuda_logical_threads": "<expression>"
```

This value is the number of independent CUDA threads responsible for logical output coordinates in one kernel launch. Unlike `execution_count`, it must not include sequential loop iterations performed inside one CUDA thread.

- **1D output coordinates:** `"cuda_logical_threads": "n"`
- **2D output coordinates:** `"cuda_logical_threads": "n*n"`
- **3D output coordinates:** `"cuda_logical_threads": "n*n*n"`

Determine the expression from indices derived from `blockIdx` and `threadIdx`, together with their boundary conditions. Do not infer it from the kernel name or FLOP complexity. For the current ASPEN interface, normalize the problem-size symbol to `n`.

For example, a kernel with two independent GPU coordinates and one sequential loop of length `n` has `execution_count = n*n*n` but `cuda_logical_threads = n*n`.

### 2.6 Problem-Size Symbol Normalization
For the current ASPEN interface, use `n` as the single problem-size symbol in JSON expressions. If the CUDA kernel uses another name such as `N`, `size`, or `nnz` for the same single problem size, normalize that symbol to `n` in `execution_count` and `cuda_logical_threads`.

### 2.7 Julia Input Compatibility

For Julia input only, this section overrides the generic CUDA thread-mapping and access-pattern rules whenever they conflict. Once a Julia access or logical-thread mapping is resolved by this section, do not reclassify it using later generic rules.

Keep `cuda_logical_threads` and output only valid JSON. Derive the kernel name from the requested Julia function and remove a trailing `!`. Julia arrays are identified from their types and array use, including broadcast.

Julia uses 1-based indexing. Count loop ranges exactly and normalize the single problem-size symbol to `n`.

For a coordinate derived from Julia GPU indices, preserve every constant offset in the coordinate expression and derive its integer domain before counting a guarded region. The unshifted coordinate

```julia
(blockIdx().axis - 1) * blockDim().axis + threadIdx().axis
```

has lower bound 1. If an affine coordinate `q` has lower bound `L`, convert every strict upper bound `q < U` to the inclusive bound `q <= U - 1`; a non-strict bound `q <= U` remains inclusive. The exact number of active integer coordinates is `upper - L + 1`. Intersect all applicable bounds before counting, and multiply the resulting counts only for independent GPU axes. Do not discard an affine offset merely because it looks like a language indexing adjustment. Boundary restrictions change the relevant `execution_count`; they do not turn an explicitly mapped GPU axis into a sequential loop or remove that axis from `cuda_logical_threads`.

The indexing semantics of CUDA.jl GPU intrinsics are authoritative:

- `blockIdx().axis` is 1-based.
- `threadIdx().axis` is 1-based.

Never reinterpret either intrinsic as CUDA C's zero-based index, even when the surrounding expression resembles a CUDA C indexing idiom. After recognizing the unshifted CUDA.jl coordinate with lower bound 1, a subsequent `+ c` must change its lower bound to `1 + c`; it is not an index-base conversion.

Coordinate-domain analysis is independent of the function name and computation body. Two Julia kernels with equivalent GPU-coordinate assignments and equivalent guards must receive the same per-axis active count, regardless of how their computation is named or which arithmetic operation it performs.

For ordinary Julia loops without explicit GPU indexing, determine `cuda_logical_threads` only from the outer loop dimensions that own independent work. An ordinary nested inner loop is sequential work performed by that logical thread unless the source explicitly parallelizes that inner loop.

A sequential inner loop contributes to `execution_count` but MUST NOT contribute to `cuda_logical_threads`, even when different inner-loop iterations update different array elements.

Example:

```julia
for i in 1:n
    for j in 1:i
        ...
    end
end
```

When `i` is the outer work-owner dimension and `j` is an ordinary sequential inner loop:

```text
cuda_logical_threads = n
execution_count = n*(n+1)/2
```

NEVER derive `cuda_logical_threads` from the total number of loop iterations, the total number of updated array elements, or `execution_count`.

Determine Julia `access_type` in the following priority order. Stop at the first matching rule.

1. If the target index directly or transitively depends on a VALUE loaded from another array, use `stride(sparse)`.

2. If the same array is accessed at multiple neighboring offsets, use `stencil(dim)`.

3. For a regular one-dimensional vector access with a direct index of coefficient 1, use `stride(0)`. Thus `x[i]` and `x[j]` are `stride(0)` unless the access is sparse, stencil, or explicitly strided.

4. For a regular flattened matrix access, inspect the complete normalized linear index expression:

   * if a sequential or reduction-loop variable has coefficient 1, use `stride(1)`;
   * if a sequential or reduction-loop variable has coefficient `n`, use `stride(n)`;
   * otherwise, if the access follows the direct contiguous logical output coordinate, use `stride(0)`.

For a native multidimensional Julia access such as `A[i,j]`, if every varying
index is an independent GPU coordinate and no sequential/reduction variable is
present, classify the direct logical output access as `stride(0)`. Column-major
linearization does not by itself turn a parallel coordinate into a sequential
`stride(n)` traversal; the coefficient tests above apply to sequential or
reduction variables.

This matrix classification is final. Do not override it because the same index expression also contains a parallel or outer-loop variable.

Examples with outer work-owner variables `i`, `j` and sequential variable `k`:

```text
A[i*n+k] -> stride(1)
B[k*n+j] -> stride(n)
C[i*n+j] -> stride(0)
x[k]     -> stride(0)
```

For the triangular Julia pattern:

```julia
for i in 1:n
    for j in 1:i
        a[(i-1)*n+j] += b[i]*b[j]
    end
end
```

the required classifications are:

```text
cuda_logical_threads = n
execution_count = n*(n+1)/2
a[(i-1)*n+j] = stride(1)
b[i], b[j] = stride(0)
```

For native multidimensional Julia matrices, first apply Julia column-major linearization, then apply the same matrix rule. Do not force native Julia matrix accesses to match CUDA row-major layout.

Count each array access at the execution frequency of the source-code scope where it actually occurs. Do not hoist an access merely because its index is invariant in an inner loop. Conversely, once an array value has been loaded into a local scalar, reuse of that scalar does not create additional array loads.

For stencil accesses, deduplicate repeated stencil offsets only when counting loads. This does not change the FLOP count. Classify a stencil destination store separately from its input loads.

Expand Julia broadcast and `@.` as fused scalar work. Julia metadata such as `@inbounds`, `@simd`, `@threads`, `eachindex`, `axes`, `length`, `size`, type annotations, and `return` adds no computational work by itself.

### KernelAbstractions launch domains

For KernelAbstractions.jl, `@index(Global, Linear)` identifies the logical work-item coordinate but does NOT by itself determine the launch extent.

Determine `cuda_logical_threads` and the outer execution domain from the explicit `ndrange` when it is provided in the input context or driver metadata. If the launch extent is not present directly in the kernel body, use supplied application context rather than assuming that `@index(Global, Linear)` means exactly `n` work items.

For a structured cubic mesh, when the application context defines `n` as the number of elements per mesh edge, use the context-derived domains:

- element domain: `n*n*n`
- node domain: `(n+1)*(n+1)*(n+1)`
- boundary-face domain: `(n+1)*(n+1)`

Use these expressions only when justified by the supplied application context. Do not infer them from the kernel name.

### Exact aggregate counts from application context

A loop may have a different trip count for each logical work item. If the supplied application context gives the exact aggregate number of iterations across all work items, use that exact aggregate count.

For example, if a mesh-connectivity structure contains exactly `8*n*n*n` element-corner incidences in total, a traversal that visits every incidence exactly once has:

`execution_count = 8*n*n*n`

for the loop body, even though the number of incidences per individual node is variable.

Do not introduce an undefined symbolic count such as `n*count` when an exact aggregate count is available from application context.

### 2.8 Source-derived checks for AMD/HIP targets

The target GPU changes performance parameters, not the source-level operation semantics. Apply these checks without using a kernel name or expected aggregate total:

- Derive logical GPU coordinates, active guards, and sequential loop trip counts independently. Put only independent GPU work in `cuda_logical_threads` and all repeated work in `execution_count`.
- Keep operations that occur at different source scopes in separate execute blocks, especially an inner-loop accumulation followed by one output store.
- Count the complete floating-point expression tree. A compound or atomic floating-point update includes the arithmetic operation and both a destination load and destination store.
- Count array reads and writes at the scope where they occur. Reuse of a previously loaded local scalar is not another global load.
- Infer vector/matrix shape and stride from the index expression and Julia column-major semantics, not from the array or kernel name.
- Preserve source-declared element types. Integer index arrays and floating-point data arrays may have different byte widths; the MI300A target does not change them.
- Resolve fixed bounds only from source declarations or supplied application context. If a value is absent, report the ambiguity instead of borrowing a benchmark-specific constant.


---

## 3. FLOATING-POINT OPERATIONS (FLOPs)

### 3.1 What Counts as FLOPs
`flops` is the number of floating-point operations performed in one execution of the execute block. Loop and thread repetition belongs in `execution_count`.

**Count FLOPs from the complete scalar expression tree:**
- Each floating-point `+`, `-`, `*`, or `/` operator node counts as one FLOP.
- Count bottom-up through every nesting level. Include operators inside parenthesized subexpressions and operators that combine those subexpressions or weighted terms; parentheses do not replace or eliminate the outer operators.
- A compound update such as `+=` includes its floating-point arithmetic operator.

**Mandatory binary-chain check:**
- At any one nesting level, a chain of `m` operands connected by binary floating-point operators contains exactly `m - 1` connecting operator nodes.
- Treat each parenthesized or higher-precedence child expression as one operand at the current level; count the operators inside that child separately when traversing its own level.
- For example, `t1 + t2 + t3 + t4 - center` has five operands at that level and exactly four connecting operators: three additions and one subtraction.
- Before writing `flops`, verify every multi-operand chain using this `m - 1` rule. If the counted subtotal disagrees, recount it before producing the JSON.

**Do NOT count:**
- Integer operations (indexing, loop counters)
- Comparisons: `x > y`, `x == y`
- Type casts: `(float)x`
- Assignments without arithmetic: `x = y`

- Do not invent rounded or arbitrary FLOP counts.
- For a fixed inner loop of K iterations, model the loop body separately with `execution_count = outer_count*K`; `flops` is the count for one loop-body execution.

### 3.2 FLOP Counting Examples
```c
y = a*x + y          // 2 FLOPs (1 multiply, 1 add)
sum += a[i] * b[j]   // 2 FLOPs (1 multiply, 1 add)
x = y                // 0 FLOPs (assignment only)
c[i] = a[i] + b[i]   // 1 FLOP (1 add)
```

### 3.3 Special Functions
- `sqrt()`, `sin()`, `cos()`, `tanh()`, `exp()`, `log()`: Count as 1 FLOP each and do not list them in `calls`.
---

## 4. MEMORY OPERATIONS

### 4.1 Fundamental Rules
Memory-operation counts are for one execution of the current execute block. If an array access happens outside an inner loop, do not multiply it by that inner loop count.

If a value is accumulated in a scalar local variable inside a loop and written to an array only after the loop, the scalar accumulation creates no array load/store for the output array inside the loop; model the final array write in a separate execute block.

**Count each effective streaming array access separately, except for the uniform-read rule above:**
For stencil arrays, Section 5.4 overrides this general rule: repeated occurrences of the same normalized stencil offset within one expression count as one load.
- `b[i] * b[j]` = **2 loads** from b (one for `b[i]`, one for `b[j]`)
- `a[i] += x` = **1 load** from a + **1 store** to a
- `c[i] = a[i] + b[i]` = **2 loads** (from a and b) + **1 store** (to c)

**Critical distinction:**
- **Array access:** Uses square brackets `[]` → Creates loads/stores
- **Scalar variable:** No brackets → NO loads/stores
- Example: `abc = def / 2.0` → NO loads/stores (no brackets = scalars)

### Julia local tuples and NTuples

A Julia `Tuple` or `NTuple` constructed from values already loaded by the current work item is a local temporary, not a global-memory array.

Indexing such a local tuple, for example `xlocal[j]`, does NOT create another global load. Count only the original global-array accesses that produced the tuple values.

Likewise, values produced by `ntuple(...)` are local scalar/tuple computation. Count their FLOPs, but do not create global-memory operations unless the `ntuple` body itself directly reads or writes a global array.

Compile-time constant tuples such as coefficient/sign tables are not global application arrays and must not be added to `arrays`.

**Mandatory loop-scope split:**
Operations outside an inner loop MUST NOT include its loop factor. Operations inside the loop MUST include it.
Example:
`tmp=a[i]; for(r=0;r<8;r++) tmp=tmp*c+d; out[i]=tmp;`
→ load `a`: `n`, loop FLOPs: `n*8`, store `out`: `n`.

### 4.2 Memory Operation Counting
```c
// Example 1: Simple vector operation
c[i] = a[i] + b[i];
// Result: 2 loads (a[i], b[i]), 1 store (c[i]), 1 FLOP

// Example 2: Accumulation
sum[i] += a[i] * b[i];
// Result: 3 loads (sum[i], a[i], b[i]), 1 store (sum[i]), 2 FLOPs

// Example 3: Reused access
result = b[i] * b[j];
// Result: 2 loads from b (separate indices count separately, possible of different stride)
```

### 4.3 Scalar vs Array
```c
double x;           // Scalar - NO loads/stores
double* x;          // Array pointer - has loads/stores
x[i] = 5.0;        // Array access - 1 store
temp = value * 2;  // Scalars only - NO loads/stores
```

---

## 5. ACCESS PATTERNS

### 5.1 Stride(0) - Contiguous Access

**Definition:** Adjacent logical threads access adjacent memory locations.

Before applying this generic rule, apply the sparse and stencil rules. For Julia input, apply Section 2.7 first; a Julia access classified there MUST NOT be reclassified by this section.

**When to use:**

* A regular vector access directly indexed by the logical output coordinate, with or without a constant offset.
* A direct output access where adjacent logical threads access adjacent elements.
* The normalized index must not contain a sequential or reduction-loop dimension that already determines the matrix traversal pattern.

Examples:

```c
x[i]        // stride(0)
x[i+1]      // stride(0)
```

The presence of a parallel or outer-loop variable somewhere in an index is NOT by itself sufficient to classify an access as `stride(0)`.

For example, if `i` is the outer work-owner variable and `j` is sequential:

```text
A[i*n+j]
```

must first be classified from the complete matrix index expression. Because the sequential variable `j` has coefficient 1, this access is `stride(1)`, not `stride(0)`.

Similarly, for Julia:

```text
a[(i-1)*n+j]
```

with outer work-owner `i` and sequential `j` is `stride(1)`.

If the same array has multiple neighboring offsets such as `x[i-1]`, `x[i]`, and `x[i+1]`, classify the combined pattern as a stencil according to Section 5.4 instead of `stride(0)`.


### 5.2 Stride(1) - Column/Strided Access
**Definition:** Adjacent threads skip elements in memory

**When to use:**
- Inner loop variable in nested structure
- Multiplication in index (column access in row-major)

**Examples:**
```c
// Parallelized over i, sequential over j
for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) {
        A[i*cols + j] = ...;  // stride(1) - column access
    }
}

// Thread 0 → A[0*cols+j], Thread 1 → A[1*cols+j]
// (skipping 'cols' elements between threads)
```

### 5.3 Stride(n) - General Strided Access
**When to use:**
- Skipping n elements between accesses
- Pattern: `array[k*n + j]` where k varies and n is constant stride

### 5.4 Stencil Patterns
**Definition:** Access to multiple neighboring elements with different offsets

**Critical distinction from stride:**
- **Stencil:** MULTIPLE offsets (i-1, i, i+1)
- **Stride:** SINGLE offset per access

**Examples:**
```c
// 3-point stencil
result = u[i-1] + u[i] + u[i+1];  // stencil(1) 1 being the dimension of the data structure

// 5-point stencil  
result =  0.25 * (u[(i - 1) * n + j] + u[(i + 1) * n + j]) + 0.25 * (u[(i - 1) * n + j - 1] + u[(i - 1) * n + j + 1]);
  // stencil(2)

// NOT a stencil (single offset)
result = a[i] + b[i];  // stride(0) for both
```

**How to count loads in a stencil:**
1. List all unique index offsets
2. Count them (including offset 0)
3. Example: `u[i-1]`, `u[i]`, `u[i+1], 'u[i]` → 3 **unique** offsets → loads 3.
4. Do not count duplicate loads! Example:
```c
u_new[i] = u[i] * u[i+1] + u[i] * u[i] + u[i] * u[i-1];
```
The offsets accessed from `u` are `0, +1, 0, 0, -1`. After removing duplicates, the unique offsets are `-1, 0, +1`. Therefore `loads = 3` and `access_type = "stencil(1)"`. Do not count the five textual occurrences as five loads.

**Common stencil kernels:**
- Jacobi, Laplacian, 5ptStencil, heat diffusion

### 5.5 Stencil vs Coefficient Arrays
In expressions like: `a1[i]*u[i+1] + a2[i]*u[i] + a3[i]*u[i-1]`

- **u:** Stencil array (3 offsets: i-1, i, i+1) → `stencil(1) loads 3`
- **a1, a2, a3:** Coefficient arrays (single offset: i) → `stride(0)`

### 5.6 Access Pattern Decision Tree

Apply these rules in order. Once a rule resolves the access, STOP and do not reclassify it with a later rule.

0. Does the target index directly or transitively depend on a VALUE loaded from another array?

   YES → `stride(sparse)`, STOP.

1. Does the same array have multiple neighboring offsets in the same operation scope?

   YES → `stencil(N)`, STOP.

2. Is the input Julia?

   YES → apply the complete access-classification rules in Section 2.7, STOP.

   A Julia access resolved by Section 2.7 MUST NOT continue through the generic rules below.

3. Does a regular matrix index contain a sequential or reduction-loop variable?

   YES:

   * coefficient 1 → `stride(1)`, STOP.
   * coefficient `n` → `stride(n)`, STOP.

4. Do adjacent logical threads access adjacent memory elements through a direct regular access?

   YES → `stride(0)`, STOP.

5. Otherwise, if the access is regular but strided:

   → use `stride(1)` or `stride(n)` according to the normalized index expression.

6. If the access is still ambiguous:

   → use `stride(1)` as the conservative default.


### 5.7 Sparse Pattern
**Priority rule:**
- Sparse-pattern classification takes precedence over all regular stride classifications.
- Before assigning `stride(0)`, `stride(1)`, or `stride(n)`, first check whether the target array index depends on a VALUE loaded from another array.
- If it does, the target array MUST be classified as `stride(sparse)`.

**When to use:**
- Indirect array indexing, e.g. `array[index[i]]`
- If any part of the target array index depends on a value loaded from another array
- The classification remains `stride(sparse)` even when the indirect index is combined with arithmetic, multiplication, constants, or sequential loop variables

**Examples:**
- `vec[col[i]]` → `vec` is `stride(sparse)`
- `res[row[i]]` → `res` is `stride(sparse)`
- `vec[(col[i] - 1) * inner_width + j]` → `vec` is `stride(sparse)`
- `res[(row[i] - 1) * inner_width + j]` → `res` is `stride(sparse)`

**Important distinction:**
- `col[i]` itself is `stride(0)` when `i` is the CUDA thread index
- `row[i]` itself is `stride(0)` when `i` is the CUDA thread index
- But arrays indexed using the VALUES of `col[i]` or `row[i]` are `stride(sparse)`

**Key principle:**
If any part of an array index depends on a VALUE loaded from another array, classify the target array as `stride(sparse)`, regardless of additional loop variables or arithmetic in the index.

- Indirect-index dependency is transitive through scalar/local aliases.
  Example: `idx = index[i]; x[idx]` means `index` is stride(0) and `x` is stride(sparse).
  Do not change the target access to stride(0) merely because the indirect index was first copied into a local scalar. This rule also applies to multiple aliases used for fixed-size gathers. Example: `n0=index0[i]; ...; x[n0], x[n1], ...` means all accesses to x are stride(sparse).

---

## 6. DATA STRUCTURE CLASSIFICATION

### 6.1 Vector (1D)
**Characteristics:**
- Single index dimension
- Linear memory layout

**Examples:**
```c
x[i]
b[threadIdx.x]
array[index]
```

### 6.2 Matrix (2D)

**Characteristics:**
- Two-dimensional indexing
- Can be explicit or flattened
- A one-dimensional pointer is still classified as `matrix` when its index represents two logical dimensions using a flattened expression
- Indirect indexing does not change the dimensionality classification

**Examples:**
```c
A[i][j]                                  // matrix
A[i*n + j]                               // matrix
B[row*cols + col]                        // matrix
vec[(col[i] - 1) * inner_width + j]         // matrix
res[(row[i] - 1) * inner_width + j]         // matrix
```

**Important distinction:**
- `vec[col[i]]` has one logical index -> `vector`
- `vec[(col[i] - 1) * inner_width + j]` has two logical indices flattened into one -> `matrix`
- `res[row[i]]` has one logical index -> `vector`
- `res[(row[i] - 1) * inner_width + j]` has two logical indices flattened into one -> `matrix`

**Key principle:**
Classify dimensionality from the logical indexing expression, not from the pointer declaration. A `double*` may represent either a vector or a flattened matrix.



### 6.3 Shared Memory 
**Characteristics:**
- Denoted with `extern __shared__`
- Use as additional notation to vector and matrix

---
## 7. Julia Helper Functions and Calls

For Julia input, `@inline` means compiler inlining; it does not mean a separate GPU launch.

When a reachable helper definition is present in the input:

1. For a nontrivial computational helper, model it in the optional `helpers` array and put its name in the caller's `calls`.

2. A helper's `execution_count` is relative to ONE invocation of that helper. Never repeat the caller's element/thread count inside the helper.

3. If a helper is present in `calls`, do not also expand its FLOPs into the caller.

4. If the helper operates only on scalars or local tuples passed from the caller, its `memory_operations` must be empty unless it directly accesses a global application array.

5. Small indexing/gather wrapper helpers whose purpose is to load global arrays and return local tuples MAY be expanded at the call site instead of emitted as helpers. When expanded, preserve the actual caller array names and access patterns.

6. Do not create a generic application array named after a helper parameter such as `a`, `xlocal`, or `tuple` when that parameter represents a local value or an actual array supplied by the caller.

## 8. SPECIAL CASES AND EDGE CASES

### 8.1 Conditional Execution
- A simple launch guard such as `if (i < n)` does not create a separate execute block.
- A branch that executes a different set of FLOPs or memory operations over a different subset of threads DOES require a separate execute block.
- Use the exact number of threads satisfying each branch when it can be derived from the conditions.

### 8.2 Boundary Conditions
- If boundary threads perform no work, count only the interior points in the execute block.
- If boundary threads execute a distinct operation (for example, writing zero), represent that operation in a separate execute block.
- Keep `cuda_logical_threads` equal to the total logical threads launched for the output domain; branch-specific `execution_count` values describe which subset performs each operation.

### 8.3 Ambiguity Handling
When uncertain:
- **Execution count:** Use conservative estimate
- **Access pattern:** Default to `stride(1)`
- **Add notes field:** Document assumptions
  - Example: `"notes": "Assumed row-major layout"`

---


## 9. COMMON PATTERNS REFERENCE

### 9.1 Access Pattern Summary Table

| Pattern | Code Example | Thread Access | Classification |
|---------|-------------|---------------|----------------|
| `x[i]` | `for(i...) x[i]=...` | T0→x[0], T1→x[1] | stride(0) |
| `x[i+1]` | `for(i...) x[i+1]=...` | T0→x[1], T1→x[2] | stride(0) |
| `A[i*n+j]` | Nested loops, parallel i | T0→A[0*n+j], T1→A[1*n+j] | stride(1) |
| `u[i-1]+u[i]+u[i+1]` | Stencil computation | Multiple offsets | stencil(1) |

### 9.2 Common Kernel Patterns

**Vector Addition:**
```c
c[i] = a[i] + b[i];
// 2 loads (stride(0)), 1 store (stride(0)), 1 FLOP
```

**Matrix Multiply (element):**
```c
C[i*n+j] = A[i*n+j] * B[i*n+j];
// 2 loads (stride(1)), 1 store (stride(1)), 1 FLOP
```

**Stencil:**
```c
out[i] = in[i-1] + in[i] + in[i+1];
// 3 loads (stencil(1)), 1 store (stride(0)), 2 FLOPs
```

---

## 10. STEP-BY-STEP TRANSLATION PROCEDURE
FOR EACH KERNEL:

1. **Identify kernel name** from `__global__ void kernel_name(...)`

2. **List all arrays** (parameters with `*` or accessed with `[]`)

3. **Analyze thread structure:**
   - Count dimensions of parallelism
   - Determine `cuda_logical_threads` from independent CUDA-thread output coordinates
   - Identify any internal loops
   - Exclude internal sequential loops from `cuda_logical_threads`
   - Calculate total execution count

4. **For each operation scope (execute block):**
   - Determine execution frequency
   - Keep repeated loop/thread factors in `execution_count`, not in `flops`, `loads`, or `stores`
   - Count FLOPs (arithmetic operations only)
   - Count memory operations:
     - Each unique `array[...]` read = 1 load
     - Each uniqe `array[...]` write = 1 store
   - Classify access pattern (stride/stencil/sparse)
   - Classify data structure (vector/matrix/shared)

5. **Create separate execute blocks** when operations have different frequencies, especially when an inner-loop scalar accumulation is followed by one final output-array store.

6. **Verify consistency:**
   - All arrays in JSON are actually arrays (have `[]` access)
   - FLOPs count matches arithmetic operations
   - Memory ops account for all array accesses
   - No loop factor is counted both in `execution_count` and again inside `flops`, `loads`, or `stores`

---

## 11. NOTES FIELD (OPTIONAL)

When to add notes:
- Ambiguous access patterns
- Assumptions about memory layout
- Complex execution patterns
- Approximations used

Example:
```json
"notes": "Assumed row-major matrix layout; triangular loop approximated as n*n"
```

---

## 12. QUICK CHECKLIST

Before finalizing your JSON, verify:
- [ ] Kernel name matches function name
- [ ] All arrays with `*` or `[]` are listed
- [ ] Execution count accounts for all parallelism dimensions
- [ ] Different operation frequencies are represented by separate execute blocks
- [ ] Loop factors are not duplicated inside `flops`, `loads`, or `stores`
- [ ] Final output stores after scalar accumulation loops are not counted once per inner-loop iteration
- [ ] `cuda_logical_threads` is present and excludes sequential loops inside one thread
- [ ] `cuda_logical_threads` is derived from CUDA indexing and boundary conditions, not the kernel name
- [ ] For KernelAbstractions `@index(Global, ...)`, the launch extent comes from `ndrange`/application context, not automatically from `n`
- [ ] Local Julia tuples/NTuples and helper-local values are not counted as global memory operations
- [ ] Thread-invariant uniform reads such as `a[0]` are not represented as `execution_count = n` streaming loads
- [ ] FLOPs count includes every floating-point operator node in the complete expression tree, including operators that combine nested or parenthesized terms
- [ ] Every `array[...]` read is counted as a load
- [ ] Every `array[...]` write is counted as a store
- [ ] Stencil pattern used only when multiple offsets exist
- [ ] Sparse pattern used for indirect indexing
- [ ] Data type matches dimensionality (vector=1D, matrix=2D+)
- [ ] List any function calls
- [ ] Output ONLY valid JSON
- [ ] No markdown, no explanations
- [ ] For an explicit flattened Julia matrix access containing an inner sequential/reduction variable with coefficient 1 or n, access_type is fixed to stride(1) or stride(n) respectively and has not been overridden by the generic stride rules.
- [ ] A native multidimensional Julia access whose varying indices are all independent GPU coordinates is not classified as a sequential stride solely because of column-major linearization.

--- 

## EXAMPLES SECTION
### Example 1:
**CUDA**: 
```
__global__ void shared_fun(double a, double *x, double *y, int n) {
    extern __shared__ double sdata[];
    extern __shared__ double fdata[][];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;
    
    if (idx < n) {
        sdata[tid] = x[idx];
        fdata[tid][tid] = y[idx];
    }
    __syncthreads();
    
    if (idx < n) {
        y[idx] = a * sdata[tid] + y[idx] + fdata[idx][idx];
    }
}
```
**JSON**:
```
{
"kernel_name": "shared_fun",
"cuda_logical_threads": "n",
"arrays": ["x", "y"],
"execute_blocks": [
    {
    "execution_count": "n",
    "flops": 2,
    "memory_operations": {
        "x": {"loads": 1, "stores": 0, "data_type": "vector", "access_type": "stride(0)"},
        "y": {"loads": 2, "stores": 1, "data_type": "vector", "access_type": "stride(0)"},
        "sdata": {"loads": 1, "stores": 1, "data_type": "vector", "access_type": "stride(0), shared"},
        "fdata": {"loads": 1, "stores": 1, "data_type": "matrix", "access_type": "stride(0), shared"}
    }
    }
]
}
```
## Example 2: 
**CUDA**: 
```
__global__ void row_accumulate_example(double* a, double* b, double* c, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double sum = 0.0;
        for (size_t j = 0; j < n; j++) {
            sum += a[i * n + j] * b[j];
        }
        c[i] = sum;
    }
}
```
**JSON**:
```
{
"kernel_name": "row_accumulate_example",
"cuda_logical_threads": "n",
"arrays": ["a", "b", "c"],
"execute_blocks": [
    {
    "execution_count": "n*n",
    "flops": 2,
    "memory_operations": {
        "a": {"loads": 1, "stores": 0, "data_type": "matrix", "access_type": "stride(1)"},
        "b": {"loads": 1, "stores": 0, "data_type": "vector", "access_type": "stride(0)"}
    },
    "calls": []
    },
    {
    "execution_count": "n",
    "flops": 0,
    "memory_operations": {
        "c": {"loads": 0, "stores": 1, "data_type": "vector", "access_type": "stride(0)"}
    },
    "calls": []
    }
]
}
```
## Example 3: 
**CUDA**:
```
__global__ void grid_accumulate_example(double* a, double* b, double* c, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < n && j < n) {
        double sum = 0.0;
        for (int k = 0; k < n; k++) {
            sum += a[i*n+k] * b[k*n+j];
        }
        c[i*n+j] = sum;
    }
}
```
**JSON**:
```
{
"kernel_name": "grid_accumulate_example",
"cuda_logical_threads": "n*n",
"arrays": ["a", "b", "c"],
"execute_blocks": [
    {
    "execution_count": "n*n*n",
    "flops": 2,
    "memory_operations": {
        "a": {"loads": 1, "stores": 0, "data_type": "matrix", "access_type": "stride(1)"},
        "b": {"loads": 1, "stores": 0, "data_type": "matrix", "access_type": "stride(n)"}
    },
    "calls": []
    },
    {
    "execution_count": "n*n",
    "flops": 0,
    "memory_operations": {
        "c": {"loads": 0, "stores": 1, "data_type": "matrix", "access_type": "stride(0)"}
    },
    "calls": []
    }
]
}
```
## Example 4A: CUDA 3-D stencil with an explicit boundary write

**CUDA**:
```
__global__ void neighbor_update_3d_example(double* u, double* u_new, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    size_t j = blockIdx.y * blockDim.y + threadIdx.y;
    size_t k = blockIdx.z * blockDim.z + threadIdx.z;

    if (i >= 1 && i < n-1 && j >= 1 && j < n-1 && k >= 1 && k < n-1) {
        size_t idx = i * n * n + j * n + k;
        u_new[idx] = 0.3 * u[idx] +
                     0.15 * (u[(i-1) * n * n + j * n + k] + u[(i+1) * n * n + j * n + k]) +
                     0.12 * (u[i * n * n + (j-1) * n + k] + u[i * n * n + (j+1) * n + k]) +
                     0.08 * (u[i * n * n + j * n + (k-1)] + u[i * n * n + j * n + (k+1)]);
    }
    else if (i < n && j < n && k < n) {
        u_new[i * n * n + j * n + k] = 0.0;
    }
}
```
**JSON**:
```
{
"kernel_name": "neighbor_update_3d_example",
"cuda_logical_threads": "n*n*n",
"arrays": ["u", "u_new"],
"execute_blocks": [
    {
    "execution_count": "(n-2)*(n-2)*(n-2)",
    "flops": 10,
    "memory_operations": {
        "u": {"loads": 7, "stores": 0, "data_type": "matrix", "access_type": "stencil(3)"},
        "u_new": {"loads": 0, "stores": 1, "data_type": "matrix", "access_type": "stride(0)"}
    },
    "calls": []
    },
    {
    "execution_count": "n*n*n-(n-2)*(n-2)*(n-2)",
    "flops": 0,
    "memory_operations": {
        "u_new": {"loads": 0, "stores": 1, "data_type": "matrix", "access_type": "stride(0)"}
    },
    "calls": []
    }
]
}
```

## Example 4B: Julia 3-D stencil with shifted 1-based GPU coordinates

**Julia**:

```julia
function neighbor_update_3d_example!(u, u_new, n)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x + 1
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y + 1
    k = (blockIdx().z - 1) * blockDim().z + threadIdx().z + 1

    if i < n && j < n && k < n
        u_new[i, j, k] =
            0.3 * u[i, j, k] +
            0.15 * (u[i - 1, j, k] + u[i + 1, j, k]) +
            0.12 * (u[i, j - 1, k] + u[i, j + 1, k]) +
            0.08 * (u[i, j, k - 1] + u[i, j, k + 1])
    end

    return nothing
end
```

**JSON**:

```json
{
  "kernel_name": "neighbor_update_3d_example",
  "cuda_logical_threads": "n*n*n",
  "arrays": ["u", "u_new"],
  "execute_blocks": [
    {
      "execution_count": "(n-2)*(n-2)*(n-2)",
      "flops": 10,
      "memory_operations": {
        "u": {
          "loads": 7,
          "stores": 0,
          "data_type": "matrix",
          "access_type": "stencil(3)"
        },
        "u_new": {
          "loads": 0,
          "stores": 1,
          "data_type": "matrix",
          "access_type": "stride(0)"
        }
      },
      "calls": []
    }
  ]
}
```

The CUDA example has a second execute block because its `else if` branch explicitly writes the boundary, while the Julia example has no boundary operation and therefore has only the interior execute block. In the Julia example, the unshifted CUDA.jl coordinate already starts at 1 and the final `+ 1` shifts its lower bound to 2. Keep the full three-axis logical launch in `cuda_logical_threads`; apply the interior restriction only to `execution_count`.

The boundary count is derived from the complete affine coordinate domain, not from the kernel name, stencil dimensionality, coefficients, or neighbor pattern. Apply the same interval propagation to Julia GPU coordinates of any dimensionality.

## Example 5:
**CUDA**:
```
__global__ void indirect_update_example(int* row, int* col, double* vals, int nnz, double* vec, double* res) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nnz) {
    double tmp = vals[i] * vec[col[i] - 1];
    res[row[i] - 1] +=  tmp;
    }
}
```
**JSON**:
```
{
"kernel_name": "indirect_update_example",
"cuda_logical_threads": "n",
"arrays": ["row", "col", "vals", "vec", "res"],
"execute_blocks": [
    {
    "execution_count": "n",
    "flops": 2,
    "memory_operations": {
        "row": {"loads": 1, "stores": 0, "data_type": "vector", "access_type": "stride(0)"},
        "col": {"loads": 1, "stores": 0, "data_type": "vector", "access_type": "stride(0)"},
        "vals": {"loads": 1, "stores": 0, "data_type": "vector", "access_type": "stride(0)"},
        "vec": {"loads": 1, "stores": 0, "data_type": "vector", "access_type": "stride(sparse)"},
        "res": {"loads": 1, "stores": 1, "data_type": "vector", "access_type": "stride(sparse)"}
    }
    }
]
}
```
## Example 6: Julia triangular row update

Apply the Section 2.7 row-wise mapping to this ordinary Julia loop structure. Match source structure rather than the function name. The assumed roles are `i = parallel-output` and `j = sequential`; the inner updates are not assigned their own logical threads.

**Julia**

```julia
function triangular_update_example!(a, b, n)
    for i in 1:n
        for j in 1:i
            a[(i-1)*n+j] += b[i]*b[j]
        end
    end
end
```

**JSON**

```json
{
  "kernel_name": "triangular_update_example",
  "cuda_logical_threads": "n",
  "arrays": ["a", "b"],
  "execute_blocks": [
    {
      "execution_count": "n*(n+1)/2",
      "flops": 2,
      "memory_operations": {
        "a": {
          "loads": 1,
          "stores": 1,
          "data_type": "matrix",
          "access_type": "stride(1)"
        },
        "b": {
          "loads": 2,
          "stores": 0,
          "data_type": "vector",
          "access_type": "stride(0)"
        }
      },
      "calls": []
    }
  ]
}
```

For this source, check these fields together before emitting JSON: threads `n`, update executions `n*(n+1)/2`, and matrix `a` load/store `stride(1)`. A draft with threads `n*n` or `n*(n+1)/2`, or with `a` as `stride(0)`, contradicts the selected mapping; correct the draft before output.

Equivalent ordinary-loop syntax or ordinary sequential rectangular loops guarded by `j <= i`, with no other work, use the same mapping only when `j` is not an explicit GPU coordinate. Preserve variable renaming and scalar index aliases. If both `i` and `j` are independently derived from GPU axes, keep the rectangular logical launch (`n*n` for two size-`n` axes) and use the triangular count only for the guarded execute block. This example does not authorize changing an explicit GPU mapping, native multidimensional layout, additional output dimensions, arithmetic, or source load scopes. In particular, only count two inner-loop loads from `b` when both array reads occur there; an actual scalar load before the loop remains in its own outer-frequency block.

## Final access-regularity audit

Classify memory accesses from the source index expression, independently of
application or function names.  An address that is an affine function of the
logical work-item indices and constants is a regular stride access.  When a
value loaded from an index or connectivity array determines another array's
address, that second access is `stride(sparse)`.  Do not infer irregularity
merely from helper calls, the number of arrays, or multidimensional indexing.
Before emitting JSON, apply this distinction consistently to every load and
store; downstream runtime routing uses the resulting access semantics.
