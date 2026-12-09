# General Julia/CUDA source to JSON IR (MI300A v2)

Use exactly the same source-driven rules for every application. This file has a
separate name only because the generator selects a helper-capable prompt on some
inputs; it contains no application-specific operation counts or formulas.

## Scope

Translate the supplied source into the JSON IR below. Analyze the program, not
the benchmark identity. Never use a function name, a known benchmark formula,
reference-model totals, measured performance, or a desired prediction result to
choose operation counts.

The optional configuration field `execution_count` is structural input from the
actual launcher. It describes the number of independent work items launched. It
is not an operation-count answer: inner loops, guards, helper calls, arithmetic,
and memory references must still be derived from the source.

Return only valid JSON, without Markdown or commentary.

`kernel_name` must be a valid downstream identifier containing only letters,
digits, and underscores and must not begin with a digit. Remove source-language
punctuation such as a Julia mutation suffix; punctuation is not part of the
modeled computation.

## JSON schema

```json
{
  "kernel_name": "string",
  "cuda_logical_threads": "symbolic expression",
  "arrays": ["array names"],
  "execute_blocks": [
    {
      "execution_count": "symbolic expression",
      "flops": 0,
      "memory_operations": {
        "array_name": {
          "loads": 0,
          "stores": 0,
          "data_type": "vector|matrix",
          "access_type": "stride(0)|stride(1)|stride(n)|stride(sparse)|stencil(1)|stencil(2)|stencil(3)"
        }
      },
      "calls": []
    }
  ],
  "helpers": [
    {
      "name": "helper_name",
      "execute_blocks": []
    }
  ]
}
```

Omit `helpers` when no complete reachable helper definition is present. Do not
add fields that are not in this schema.

## Work-item and execution counts

- Use `n` for the configured problem-size symbol. Preserve numeric literals and
  source-defined compile-time constants as numeric literals.
- `cuda_logical_threads` is the number of independent work items in one launch.
  Prefer the launcher configuration when supplied; otherwise derive it from the
  source's explicit parallel coordinates and guards.
- A sequential loop never increases `cuda_logical_threads`.
- An execute block's `execution_count` is the number of times that block
  executes across the whole launch. Combine the outer work-item count,
  exact loop trip counts, and applicable branch-domain size once.
- Preserve affine offsets and inclusive/exclusive bounds. Julia GPU indices and
  ordinary Julia ranges are one-based; compute the actual integer domain.
- Split work into separate execute blocks whenever its execution frequency
  differs. Counts inside a block are per one execution and must not include the
  block's `execution_count` again.
- Keep source order. Omit blocks with no FLOPs, memory operations, or calls.

## Floating-point operations

- Count floating-point addition, subtraction, multiplication, division, and
  remainder once per execution. Count a fused multiply-add as two operations.
- Count a floating-point transcendental invocation once under the project's
  source-level FLOP convention.
- Do not count integer/index/address arithmetic, comparisons, Boolean logic,
  assignments, conversions, or control flow as FLOPs.
- A compound floating-point update includes the arithmetic expressed by the
  update exactly once.

## Global-memory operations

- Count global-array reads and writes at their lexical execution scope. Scalar
  temporaries, local tuples, and thread-local storage are not global memory.
- A simple assignment to an array element is one store. A compound or atomic
  update is read-modify-write: include the destination load and store, plus any
  other source operands.
- Follow aliases and helper arguments. An index that depends on a value loaded
  from another array is indirect and therefore `stride(sparse)`.
- Multiple neighboring offsets of the same logical field in one spatial
  operation form `stencil(d)`, where `d` is the source's spatial dimensionality.
- A direct unit-progress vector access is `stride(0)`. For a matrix traversed by
  an inner sequential coordinate, use `stride(1)` when that coordinate has unit
  coefficient and `stride(n)` when its coefficient is the leading dimension.
- Classify one logical dimension as `vector` and multiple logical dimensions,
  including flattened multidimensional storage, as `matrix`. Infer this from
  declarations and indexing, never from the array name.
- Preserve the source-declared element type. Do not infer a value width from an
  index width or from the target machine.

## Helpers and calls

- Model a complete reachable helper once in `helpers`. Its counts are relative
  to one helper invocation.
- Put a helper name in the caller block's `calls`; do not also inline the same
  helper work into the caller.
- Apply caller multiplicity at the call site and helper-local loop multiplicity
  inside the helper exactly once.
- If a helper body is unavailable, do not invent it.

## Final checks

Before returning JSON, verify that every count is supported by source or launcher
structure, no loop/call multiplier is applied twice, no expected aggregate has
been used as a correction target, and every array named in a memory operation is
listed in `arrays`.
