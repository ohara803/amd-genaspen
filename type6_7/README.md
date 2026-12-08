# MI300A Type6/Type7 calibration

This workflow measures and validates SpMV, SpMM, and thirteen LULESH kernels on
Sirius MI300A. It keeps the canonical staged GenASPEN tree and canonical machine
model unchanged.

- SpMV/SpMM runtime and power use shared Type6 nine-feature models.
- Eight irregular LULESH runtime kernels use a shared Type7 nine-feature model.
- Five regular LULESH runtime kernels keep the calibrated Type0 equation and use
  one shared `lulesh_regular_multiplier`.
- All thirteen LULESH power predictions use one shared Type7 nine-feature model.
- Coefficients are selected using training sizes only. Validation sizes are held
  out until the final native prediction pass.
- `hip_kernels/lulesh_replay.hip` includes exactly one extracted kernel-only HIP
  file per build and provides long, power-measurable replay intervals.

The Sirius payload compiles the full applications and every extracted source,
performs small correctness smoke runs, measures the disjoint grids, patches a
job-local GenASPEN copy, calibrates it, and archives all inputs and outputs.

