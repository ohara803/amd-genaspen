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

### 5. Execute Blocks

For each object in the `execute_blocks` array, create one execute block and preserve the block boundaries exactly:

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
For each function name called in the `calls` list, add a call() to that function

```
call FunctionName()
```

## Ordering Rules

1. **Within the model:** params → data declarations → kernel main
2. **Within execute blocks:** flops → loads → stores
3. **Multiple execute blocks:** Write them in the order they appear in the JSON array
4. **Multiple memory operations:** Process arrays in the order they appear in the JSON

## Complete Translation Example

**Input JSON:**

```json
{
    "kernel_name": "elementwise_update_example",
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
        "calls": ["Foo", "Bar"]
      }
    ]
}
```

**Output ASPEN DSL:**

```
model elementwise_update_example {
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
            call Foo()
            call Bar()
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
- Write: `execute [<execution_count>] {`

**5b. Write FLOPs (if present):**

- If `flops` field exists AND `flops` > 0:
  - Write: `flops [<flops_value>] as dp`

**5c. Write Loads:**

- For each array in `memory_operations`:
  - If `loads` > 0:
    - Extract: `loads` count, `access_type`, `data_type`
    - Write: `loads [(<loads_count>*sizeof_double)] from <array_name> as <access_type>, <data_type>`

**5d. Write Stores:**

- For each array in `memory_operations`:
  - If `stores` > 0:
    - Extract: `stores` count, `access_type`, `data_type`
    - Write: `stores [(<stores_count>*sizeof_double)] to <array_name> as <access_type>, <data_type>`

**5e. Close the execute block:**

- Write: `}`

### Step 6: Close All Blocks

- Write: `}` to close kernel main
- Write: `}` to close model

## Critical Rules to Remember

1. **Parameter values are fixed:** Always use `sizeof_double = 8`, `n = $SIZE`, and copy `cuda_logical_threads` exactly from JSON
2. **FLOPs precision is fixed:** Always use `as dp` (never `as sp`)
3. **Memory format is fixed:** Always use `(<count>*sizeof_double)`
4. **Order matters:**
   - Model level: params first, then data arrays, then kernel
   - Execute block: flops first, then all loads, then all stores
5. **Conditional inclusion:**
   - Only write flops line if `flops` field exists and is > 0
   - Only write loads line if `loads` > 0
   - Only write stores line if `stores` > 0
6. **Exact copying:** Copy `cuda_logical_threads`, `execution_count`, `access_type`, and `data_type` exactly as they appear in JSON
7. **Execute-block preservation:** Preserve every JSON execute block separately; do not merge blocks or multiply per-execution counts by `execution_count` again

## AMD/HIP portability checks

- MI300A/ROCm changes machine parameters, not JSON-IR operation counts. Copy source-derived counts and execution domains without architecture-specific rescaling.
- Use an element width supplied by JSON or application context when available. Otherwise keep the documented default; never infer a width from a kernel or array name.
- Preserve read-modify-write operations as both a load and a store when they are present in JSON.
- Sanitize only syntax that ASPEN cannot parse, such as a trailing Julia `!` in an identifier. Do not change model semantics while sanitizing names.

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
            call Function()
        }
    }
}
```
