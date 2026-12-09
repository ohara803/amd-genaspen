# Translating JSON to ASPEN DSL

## Introduction

Your task is to translate a JSON specification into ASPEN DSL (Aspen Performance Modeling Suite) for performance modeling. The JSON contains all the information needed to construct the ASPEN model, including kernel name, arrays, execution blocks, FLOPs, and memory operations.

## JSON Structure

The input JSON has the following structure:

```json
{
   "kernel_name": "<name>",
   "cuda_logical_threads": "<expression>",
   "arrays": ["array1", "array2", ...],
   "execute_blocks": [
     {
       "execution_count": "<count_expression>",
       "flops": <number>,
       "memory_operations": {
         "<array_name>": {
           "loads": <count>,
           "stores": <count>,
           "data_type": "vector|matrix",
           "access_type": "stride(0)|stride(1)|stride(n)|stride(sparse)|stencil(<n>)"
         },
         ...
       },
       "calls": ["func1", "func2", ...]
     },
     ...
   ]
}
```

### Optional Device Function Models

The JSON structure above is the **default** for ordinary kernels and microbenchmarks. When the optional top-level `helpers` array is absent or empty, keep the original single-`kernel main` ASPEN output format unchanged.

Only when `helpers` is present and nonempty, generate one additional ASPEN `kernel` for each helper. Helpers reuse the existing `execute_blocks` format. Existing `execute_blocks[].calls` arrays name the helper functions; do not introduce `call_sites`, `array_specs`, or other mandatory JSON fields.

Only emit an active ASPEN `call` when its callee has a corresponding definition in `helpers`. Device-helper kernels are model components, **not** additional GPU launches.

## Translation Rules

### 1. Model Declaration

Use the `kernel_name` from JSON:

```
model <kernel_name> {
   ...
}
```

### 2. Parameters

Always include these standard parameters:

```
param sizeof_double = 8
param n = $SIZE
param cuda_logical_threads = <cuda_logical_threads_expression>
```

Copy `cuda_logical_threads` exactly from the top-level JSON field. Do not derive it from `execution_count`.

### 3. Data Arrays

For each array in the `arrays` list, use its `data_type` and access pattern in `memory_operations`; do not infer dimensionality from the array name. Before writing declarations, identify 3-D companion fields: if an execute block contains a `stencil(3)` memory operation, every `matrix` array loaded or stored in that same execute block is a 3-D companion field, including a `stride(0)` destination. This inference is local to that execute block and does not make unrelated matrix arrays 3-D.

```
data <array_name> as Array(n, sizeof_double)
for arrays defined as vectors
or
data <array_name> as Array(n*n*n, sizeof_double)
for 3-D companion fields
or
data <array_name> as Array(n*n, sizeof_double)
for other arrays defined as matrices
```

### 4. Kernel Main Block

Create the kernel with:

```
kernel main {
   ...
}
```

### 4.1 Optional Helper Kernels

When and only when the JSON contains a nonempty `helpers` array, generate one ASPEN `kernel` for each helper **before** `kernel main`. Use the same `execute_blocks` translation rules for these kernels. A helper may contain only nested calls, with no direct FLOPs or loads/stores.

Example:

```aspen
kernel VoluDer {
    execute [1] {
        flops [72] as dp
    }
}

kernel CalcElemVolumeDerivative {
    iterate [8] {
        call VoluDer
    }
}
```

For ordinary JSON without `helpers`, generate exactly the original single `kernel main` declaration; do not generate additional kernels.

### 5. Execute Blocks

For each object in the `execute_blocks` array containing FLOPs or loads/stores, create one execute block and preserve the block boundaries exactly. If a block has **only** defined helper calls, omit the otherwise-empty ASPEN `execute` and emit only the call control statements described below:

```
execute [<execution_count>] {
   ...
}
```

Do not merge execute blocks with different execution counts. Do not multiply `flops`, `loads`, or `stores` by `execution_count` again; those values are already per one execution of the block.

**Inside each execute block:**

#### a. FLOPs

If `flops` is present and non-zero:

```
flops [<flops_value>] as dp
```

#### b. Memory Operations

For each array in `memory_operations`:

**Loads** (if `loads` > 0):

```
loads [(<loads_count>*sizeof_double)] from <array_name> as <access_type>, <data_type>
```

**Stores** (if `stores` > 0):

```
stores [(<stores_count>*sizeof_double)] to <array_name> as <access_type>, <data_type>
```

**Calls**

Keep using the existing `calls` array in each JSON execute block. **Never** emit a live `call` inside an ASPEN `execute` and **never** emit `call FunctionName()` with parentheses.

1. First emit that block's `flops`, `loads`, and `stores` as before, then **close** its ASPEN `execute` block.
2. For each name in `calls` with a matching definition in `helpers`, emit one **separate** ASPEN control statement immediately after that execute block.
3. For an execute block belonging to `kernel main`, with `execution_count = N`, emit:

```aspen
map [N] {
    call FunctionName
}
```

4. For an execute block within a helper, where `execution_count = K` denotes sequential invocations per helper call, emit:

```aspen
iterate [K] {
    call FunctionName
}
```

5. A call-only JSON block (`flops: 0`, empty `memory_operations`, nonempty `calls`) produces **only** the `map`/`iterate` control block, never an empty ASPEN `execute`.
6. Do not double-count helper FLOPs or global-memory accesses in the caller. Do not emit active calls for functions missing from `helpers`.
7. If `calls` is empty, translate the original ordinary execute block **exactly as before**.

**Call ordering:** place the call control statement after the JSON execute block that carries its name. For the CUDA order `loads -> helper -> stores`, the JSON producer must put loads, call, and stores into consecutive separate execute blocks. Do not move stores before the call.

## Ordering Rules

1. **Within the model:** params → data declarations → optional helper kernels → kernel main
2. **Within execute blocks:** flops → loads → stores
3. **Multiple execute blocks:** Write them in the order they appear in the JSON array
4. **Multiple memory operations:** Process arrays in the order they appear in the JSON
5. **Helper calls:** When a callee is defined in `helpers`, emit its `map`/`iterate` control statement after closing the corresponding execute block.

## Complete Translation Example

**Input JSON:**

```json
{
   "kernel_name": "axpy",
   "cuda_logical_threads": "n",
   "arrays": ["x", "y"],
   "execute_blocks": [
     {
       "execution_count": "n",
       "flops": 2,
       "memory_operations": {
         "x": {
           "loads": 1,
           "stores": 0,
           "data_type": "vector",
           "access_type": "stride(0)"
         },
         "y": {
           "loads": 1,
           "stores": 1,
           "data_type": "vector",
           "access_type": "stride(0)"
         }
       },
       "calls": []
     }
   ]
}
```

**Output ASPEN DSL:**

```
model axpy {
   param sizeof_double = 8
   param n = $SIZE
   param cuda_logical_threads = n
   data x as Array(n, sizeof_double)
   data y as Array(n, sizeof_double)
   kernel main {
       execute [n] {
           flops [2] as dp
           loads [(1*sizeof_double)] from x as stride(0), vector
           loads [(1*sizeof_double)] from y as stride(0), vector
           stores [(1*sizeof_double)] to y as stride(0), vector
       }
   }
}
```

## Step-by-Step Translation Process

Follow these steps in order to translate JSON to ASPEN DSL:

### Step 1: Write the Model Declaration

- Extract `kernel_name` from JSON
- Write: `model <kernel_name> {`

### Step 2: Write Parameters

Always write exactly these three lines:

```
param sizeof_double = 8
param n = $SIZE
param cuda_logical_threads = <expression copied from JSON>
```

### Step 3: Write Data Array Declarations

For each string in the `arrays` list, inspect that array's `data_type` and access pattern in `memory_operations`. First identify 3-D companion fields: if an execute block contains a `stencil(3)` operation, all `matrix` arrays loaded or stored in that same execute block are 3-D companion fields, including `stride(0)` destinations. Do not propagate this classification to arrays that do not occur in that execute block.

- If the array is a 3-D companion field: write `data <array_name> as Array((n*n*n), sizeof_double)`
- Otherwise, if `data_type` is `vector`: write `data <array_name> as Array(n, sizeof_double)`
- Otherwise, if `data_type` is `matrix`: write `data <array_name> as Array((n*n), sizeof_double)`

### Step 4: Write the Kernel Main Declaration

Write: `kernel main {`

### Step 5: Process Each Execute Block

For each object in the `execute_blocks` array:

**5a. Write the execute statement:**

- Extract `execution_count` value
- Write: `execute [<execution_count>] {` unless this is a call-only block, in which case skip the empty execute and proceed to **5f**.

**5b. Write FLOPs (if present):**

- If `flops` field exists AND `flops` > 0:
  - Write: `flops [<flops_value>] as dp`

**5c. Write Loads:**

- For each array in `memory_operations`:
  - If `loads` > 0:
    - Extract: `loads` count, `access_type`, `data_type`
    - Write: `loads [(<loads_count>*sizeof_double)] from <array> as <access_type>, <data_type>`

**5d. Write Stores:**

- For each array in `memory_operations`:
  - If `stores` > 0:
    - Extract: `stores` count, `access_type`, `data_type`
    - Write: `stores [(<stores_count>*sizeof_double)] to <array> as <access_type>, <data_type>`

**5e. Close the execute block:**

- Write: `}` only if the execute block was opened.

**5f. Process helper calls (only when present):**

- After the execute block, use `map [execution_count] { call Callee }` for a defined helper called from `main`.
- For a defined helper called inside another helper, use `iterate [execution_count] { call Callee }`.
- Call-only blocks do not create an empty ASPEN `execute`.
- If there are no defined helper calls, do nothing; keep the original ordinary-kernel output.

### Step 6: Close All Blocks

- Write: `}` to close kernel main
- Write: `}` to close model

## Critical Rules to Remember

1. **Parameter values are fixed:** Always use `sizeof_double = 8`, `n = $SIZE`, and copy `cuda_logical_threads` exactly from JSON
2. **FLOPs precision is fixed:** Always use `as dp` (never `as sp`)
3. **Memory format is fixed:** Always use `(<count>*sizeof_double)`
4. **Order matters:**
   - Model level: params first, then data arrays, then optional helper kernels, then kernel main
   - Execute block: flops first, then all loads, then all stores
5. **Conditional inclusion:**
   - Only write flops line if `flops` field exists and is > 0
   - Only write loads line if `loads` > 0
   - Only write stores line if `stores` > 0
6. **Exact copying:** Copy `cuda_logical_threads`, `execution_count`, `access_type`, and `data_type` exactly as they appear in JSON
7. **Execute-block preservation:** Preserve all ordinary JSON execute block boundaries; omit the ASPEN `execute` only for a call-only JSON block. Never multiply per-execution counts by `execution_count` again.
8. **Optional helpers:** Only when `helpers` is present, generate additional helper kernels and defined calls; otherwise preserve the original single-main-kernel format.
9. **Call syntax:** Use `call FunctionName` (without parentheses) inside `map` or `iterate`, never inside `execute`.

## Quick Reference Template

```
model <kernel_name> {
   param sizeof_double = 8
   param n = $SIZE
   param cuda_logical_threads = <expression copied from JSON>
   data <array1> as Array(n, sizeof_double)
   data <array2> as Array(n, sizeof_double)
   kernel main {
       execute [<execution_count>] {
           flops [<value>] as dp
           loads [(<count>*sizeof_double)] from <array> as <access_type>, <data_type>
           stores [(<count>*sizeof_double)] to <array> as <access_type>, <data_type>
       }
   }
}
```

## Optional Device Function Example (LULESH hgc)

Use this form **only** when the JSON has a nonempty `helpers` array. The example below shows the control structure; the actual output must also include the original global data declarations, loads, and stores:

```aspen
model hgc {
    param sizeof_double = 8
    param n = $SIZE
    param cuda_logical_threads = n
    data x as Array(n, sizeof_double)

    kernel VoluDer {
        execute [1] {
            flops [72] as dp
        }
    }

    kernel CalcElemVolumeDerivative {
        iterate [8] {
            call VoluDer
        }
    }

    kernel main {
        execute [n] {
            loads [(8*sizeof_double)] from x as stride(sparse), vector
        }

        map [n] {
            call CalcElemVolumeDerivative
        }

        execute [n] {
            flops [1] as dp
        }
    }
}
```

For a complete model, declare `x` and all other arrays before the kernels and preserve their actual loads/stores. The example is about function structure only. Expected FLOPs: `577*n`, or `36,928,000,000` when `n = 64,000,000`.

For ordinary kernels **without** `helpers`, use the original Quick Reference Template above with **only** `kernel main`.


### Helper Call Execution Semantics

A helper kernel describes the work performed by
ONE invocation of the corresponding device function.

The caller's map or iterate block accounts for
how often the helper is invoked.

Do not multiply the caller's execution count into
the helper's internal execute, map, or iterate counts.

For example, if a helper is called once by each of
n threads and performs 6 local iterations:

kernel H {
    iterate [6] {
        call Inner
    }
}

kernel main {
    map [n] {
        call H
    }
}

Never emit iterate [6*n] inside H in this example.

Do not translate thread-local scratch-array accesses
into global-memory operations.


### Application Context and Global Array Declarations

If Application Context is provided, use its
array_layouts metadata when generating data declarations.

For each global array:
- Match the array name to its array_layouts entry.
- Use the specified length expression.
- Use the specified element type and byte size.
- Do not use n as the array length by default.
- Do not confuse the number of logical CUDA threads
  with the length of a global array.

Type sizes:
- Real_t: 8 bytes (sizeof_double)
- Index_t: 4 bytes (sizeof_int)
- Int_t: 4 bytes (sizeof_int)

Declare param sizeof_int = 4 when needed.

The same element byte size must be used in load/store
byte expressions for that array.

Only declare global arrays. Do not generate global data
declarations or global memory accesses for thread-local
temporary arrays.

Every global array referenced in an ASPEN load/store
operation must have a corresponding data declaration.

When Application Context is absent, preserve the
existing array declaration conventions.
## MI300A v2 translation correction

The application context is authoritative for symbolic launch domains and array
element widths. Use 4 bytes for `Int32`, `Int_t`, and `Index_t`, and 8 bytes for
`Float64`, `double`, and `Real_t`. Preserve atomic read-modify-write as both a
load and a store. Before returning the model, compare aggregate FLOPs, load
bytes, and store bytes with the context's source-audit totals. If a deterministic
JLIR helper expansion disagrees with an explicit source-audit total, use the
source-audit total because it was derived from the complete Julia source and
reachable helpers. Keep all problem-size dependence symbolic in `n`.
For the source-audited cases, the completed ASPEN model must evaluate to
the context totals exactly: SpMM `(2,32,8) * n*1024`, integrateStress
`(401,416,200) * n*n*n`, and calcMonotonicQGradientsForElems
`(216,432,48) * n*n*n`, in `(FLOPs,load bytes,store bytes)` order.
Also enforce calcKinematicsForElems `(542,432,48) * n*n*n` and fb
`(798,632,192) * n*n*n` in the same order.
Do not double-count a fixed helper or corner-loop factor.

