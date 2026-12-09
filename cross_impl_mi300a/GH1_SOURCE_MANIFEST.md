# Read-only GH1 source manifest

The local `gh1_reference/` tree was copied without modifying GH1. Its SHA-256
manifest is generated again inside the Sirius result archive.

Principal GH1 paths:

- FMO report: `/home/k43012/20260630_genaspen/0_julia/0_isc/result/fmo/README.md`
- XSBench/CG report: `/home/k43012/20260630_genaspen/0_julia/0_isc/result/xsbench_cg/README.md`
- FMO CUDA snapshot: `/home/k43012/20260630_genaspen/0_julia/20261207_openfmo_cuda_static_mixed_runtime/snapshot/cuda`
- FMO Julia snapshot: `/home/k43012/20260630_genaspen/0_julia/20261206_openfmo_nonbatch_runtime/snapshot`
- FMO seed capture: `/home/k43012/20260630_genaspen/0_julia/openfmo_genaspen/julia/full_cuda/captures/.../event_0026_direct_stage`
- FMO JLIR: `/home/k43012/20260630_genaspen/0_julia/20261206_openfmo_nonbatch_runtime/inputs/jlir_raw`
- XSBench Julia: `/home/k43012/20260630_genaspen/0_julia/julia_kernels/ver2.0/xsbench.jl`
- CG Julia: `/home/k43012/20260630_genaspen/0_julia/julia_kernels/ver2.0/cg.jl`
- Julia kernel-only sources: `/home/k43012/20260630_genaspen/0_julia/julia_kernel_only`
- JLIR sources: `/home/k43012/20260630_genaspen/0_julia/JLIR`
- CUDA XSBench: the `genaspen/kernels/xsbench` tree named by the report
- CUDA CG: `genaspen/kernels/cg/cuda.cu` and `single_kernels/` named by the report

The copied generation-case metadata retains every original absolute path, so
the provenance of each GH1 saved model is available in the archive and repo.
