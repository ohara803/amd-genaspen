# Generic Aspen model-parameter propagation

If the supplied application context contains a top-level `model_parameters`
object, emit each entry exactly once as a top-level Aspen `param` inside the
generated model and before the kernel declaration.

- Copy only parameter names and numeric values explicitly present in that
  object.
- Do not infer a model selector from an application or kernel name.
- Do not add, remove, or change memory-access traits to agree with a selector.
- Do not use selector metadata to infer FLOPs, loads, stores, execution counts,
  or array shapes.
- If `model_parameters` is absent, do not invent model-selector parameters.

This is metadata propagation only.  All computational and memory semantics
must still be derived from the source and the ordinary application context.
