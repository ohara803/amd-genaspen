# OpenFMO static-mixed low-only pipeline

The two `(ss|ss)` kernels retain metadata-derived primitive-pair bounds and
kernel-side symmetry logic. The Boys high-T formula remains in
`common_mixed.jl` only as commented provenance; the active helper is the low-T
table path. Before any GPU launch, the runner evaluates every fixed primitive
product on the host and rejects an input if `T > 36`.

Run the complete six-kernel Julia pipeline with the existing CUDA environment:

```bash
julia --startup-file=no \
  --project=/home/k43012/20260630_genaspen/0_julia/julia_kernels/ver2.0 \
  /home/k43012/20260630_genaspen/0_julia/openfmo_genaspen/julia/static_mixed/run_static_mixed_pipeline.jl \
  DIRECT_EVENT_DIR
```

`DIRECT_EVENT_DIR` must contain the saved H2/STO-3G `direct_stage` metadata
and binary arrays. The runner executes, in order:

1. `gpu_Gmat_clr!`
2. `gpu_twoint_direct_ssss_static_mixed!`
3. `gpu_Gmat_add!`
4. `gpu_ifc4c_ClearVfrg!`
5. `gpu_ifc4c_os_ssss_static_mixed!`
6. `gpu_ifc4c_PsumVfrg!`

## Readable Int indices and non-batched capacity characterization

The executable kernels now widen sizes and address arithmetic to `Int` at
their boundaries (64 bits on the tested GH200 system). Integer metadata
arrays remain `Int32`; floating-point arrays remain `Float64`. Integral
formulas, quartet ownership, private G matrices, atomics, barriers, grid-stride
loops, and the 128-thread launch geometry have not been redesigned.

The original H2 command above remains supported. To run one larger,
non-batched six-kernel characterization pipeline:

```bash
julia --startup-file=no \
  --project=/home/k43012/20260630_genaspen/0_julia/julia_kernels/ver2.0 \
  run_nonbatch_pipeline.jl DIRECT_EVENT_DIR 64
```

Here N=64 means 64 distinct H/STO-3G s basis centers, not 64 copies of H2.
All s-pair combinations are included. The deterministic Halton coordinates
lie in a fixed 1.5-bohr cube; this gives an analytic Boys-T bound below 23.13.
Primitive-pair coefficients are reconstructed from the saved coincident-center
seed using OpenFMO's Gaussian distance factor. The density is explicitly
synthetic, symmetric and nonzero, not a converged SCF density. This highly
compressed geometry is a low-only characterization input, not a realistic
molecule or an end-to-end molecular OpenFMO benchmark.

`nonbatch_workload.jl` provides prefix preparation and restoration for isolated
kernel replay. The large private G array is re-zeroed when necessary rather
than duplicated. In particular, Psum restores both its V input and initial VP.
All restoration must stay outside the target's timed events.

Before-change sources, validation logs, capacity pilots, and their source
hashes are retained under `../../../20261206_openfmo_nonbatch_capacity/`.
Historical JLIR and Aspen artifacts describe their saved input sources; they
have NOT been regenerated for the new N-dependent workload yet.
