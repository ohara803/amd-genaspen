# General JSON IR to ASPEN translation (MI300A v2)

This helper-capable prompt is application-independent. Translate the supplied
JSON mechanically. Do not infer work from a kernel name, alter a count to match
a reference, or add target-specific formulas. Return only ASPEN DSL.

Emit no Markdown fence, language label, or prose. The model name must be a valid
ASPEN identifier containing only letters, digits, and underscores and must not
begin with a digit.

## Model skeleton

```aspen
model <kernel_name> {
    param sizeof_double = 8
    param n = $SIZE
    param cuda_logical_threads = <JSON cuda_logical_threads>
    <data declarations>
    <optional helper kernels>
    kernel main {
        <translated blocks>
    }
}
```

Copy symbolic expressions exactly. Never derive `cuda_logical_threads` from an
execute-block count.

## Data declarations

Declare each entry in JSON `arrays` once. Use the JSON memory-operation metadata,
not the array name, to choose its shape:

- `vector`: `data A as Array(n, sizeof_double)`
- `matrix`: `data A as Array(n*n, sizeof_double)`
- a matrix participating in a `stencil(3)` operation:
  `data A as Array(n*n*n, sizeof_double)`

If metadata from several blocks differs, use the most dimensional declaration
that is supported by those blocks. Do not invent application layout metadata.

## Execute blocks

For every JSON execute block that has FLOPs or memory operations, emit one ASPEN
block and preserve order and boundaries:

```aspen
execute [<execution_count>] {
    flops [<flops>] as dp
    loads [(<loads>*sizeof_double)] from A as <access_type>, <data_type>
    stores [(<stores>*sizeof_double)] to A as <access_type>, <data_type>
}
```

Omit zero FLOPs, zero loads, and zero stores. Emit FLOPs before loads and loads
before stores. JSON counts are per execution; do not multiply them by
`execution_count` a second time. Do not merge blocks.

## Optional helpers

When JSON has `helpers`, emit one ASPEN `kernel <helper-name>` per helper before
`kernel main`. Translate the helper's execute blocks using the same rules. A
helper's counts remain relative to one invocation.

For a call in a main-kernel block, close any execute block and emit:

```aspen
map [<call-site execution_count>] {
    call <helper-name>
}
```

For a call inside a helper, use `iterate` instead of `map`. A call-only JSON
block produces only the control block, never an empty execute. Emit calls only
when the named helper is defined, and never duplicate helper work in its caller.

## Validation

The output must contain the JSON kernel name, parameters `sizeof_double`, `n`,
and `cuda_logical_threads`, every declared array, every nonempty execute block,
and every defined reachable helper exactly once. Preserve all JSON counts and
access labels verbatim.
