# Sirius MI300A Julia / JLIR+LLM execution log

## 2026-12-09 source staging

- GH1 source root: `/home/k43012/20260630_genaspen/0_julia`
- Sirius stage: `/work/CSPP/ohara_803/20261120_amd_genaspen/julia_stage_20261209`
- Copied unchanged: `julia_kernels`, `julia_kernel_only`, `JLIR`, `jlir_run_configs`
- Source archive SHA-256: `21e6ab0b5cbddbc2250e380561aac38e75f21a001de75c3526d291e448cbb53d`
- 1,605-file content manifest SHA-256 on both GH1 and Sirius:
  `5aec2547715d9f0827c9da1101b77645a7031e9f20a0e32ef5aafcc5d48bdf1d`
- Julia 1.12.7 Linux x86_64 archive SHA-256:
  `4e7e9e776634d24835250de67cde39b0d4af15bc432eb20697e6be6c28ea69e8`

GH1 itself is AArch64, while Sirius is x86_64.  Therefore the GH1 Julia
binary cannot be reused.  The official x86_64 Julia distribution was staged.
The existing `.jlir` files are textual, target-independent operation/count
IR rather than PTX or executable compiler IR.  They can be reused as
GenASPEN input.  The CUDA.jl full applications cannot execute unchanged on
MI300A, so unchanged originals are retained and separate AMDGPU.jl
measurement ports are used.

## Job 53501.pbs (pilot attempt; prediction result invalid)

- GitHub commit: `6c5d6f9504d1939f5189b0fe0fed02ab077d0d67`
- Queue/walltime: `debug`, `00:30:00`
- Julia: 1.12.7
- AMDGPU.jl: 2.13.1
- Device: AMD Instinct MI300A, `gfx942`, wavefront 64, 128 GiB
- ROCm provider: local ROCm 7.2.0

The Julia AMDGPU axpy kernel and AMD SMI sampling succeeded at four training
and four held-out sizes.  Model generation failed because the copied agents
connect explicitly to Ollama on port 11434 while the pilot started the server
on 11435.  The wrapper reported `JOB_STATUS=SUCCESS` even though no model or
MAPE existed; this is treated as a failed attempt.  The retry uses port 11434,
requires model/prediction files explicitly, and copies only the required
GenASPEN tree.

| phase | n | runtime ms | power W |
|---|---:|---:|---:|
| train | 16,777,216 | 0.128313774 | 647.966667 |
| train | 67,108,864 | 0.447039004 | 750.066667 |
| train | 268,435,456 | 1.719673633 | 751.181818 |
| train | 1,073,741,824 | 6.753363912 | 755.062500 |
| target | 23,726,566 | 0.182210007 | 705.458333 |
| target | 94,906,266 | 0.623694938 | 750.419355 |
| target | 379,625,062 | 2.418294848 | 751.333333 |
| target | 759,250,125 | 4.791226022 | 754.937500 |

## Job 53507.pbs (model generation succeeded; native prediction failed)

- Julia and JLIR+LLM model generation both succeeded. They independently
  produced the same axpy structure: 2 DP FLOPs, two 8-byte loads, and one
  8-byte store per element.
- Generation elapsed time was 148.735 s for Julia and 88.151 s for JLIR+LLM.
  The JLIR generation log reported 1,199 input tokens and 201 output tokens
  for JSON IR, and 5,711 input tokens and 1,015 output tokens for the full
  prediction workflow.
- The first native held-out prediction failed before MAPE evaluation. The
  calibrated file was named `amd_mi300a_julia_axpy.aspen` but still declared
  `socket amd_mi300a`. `WrapperCollection` therefore emitted a wrapper that
  requested the nonexistent type `amd_mi300a_julia_axpy`; the native runtime
  predictor terminated with SIGSEGV while traversing that invalid machine
  hierarchy.
- Retry fix: preserve the internal socket name and install the calibrated file
  as `amd_mi300a.aspen` only in the per-job isolated GenASPEN tree. Prediction
  now requests `-mach amd_mi300a`. The shared Sirius GenASPEN tree remains
  unchanged.
