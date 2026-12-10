# MI300A Type1--5 calibration

This workflow calibrates and validates the remaining ten dense/stencil HIP
kernels on Sirius:

- Type1: `gemv`, `syr`, `trmv`
- Type2: `gemm`, `symm`, `trmm` (four shared coefficients; the existing
  stream-pressure coefficient covers extra streams and structure-derived
  triangular access)
- Type3: `stencil_1d`
- Type4: `stencil_2d`, `laplace`
- Type5: `stencil_3d`

The November 2026 `run_all.sh` measurements are reused only at stable training
points.  New, disjoint validation sizes are measured by
`job/payload-type1-5-calibration-sirius.sh`.  Type5 uses non-power-of-two sizes
because the power-of-two 3-D leading dimensions showed severe MI300A memory
partition/stride effects that a size-only machine model cannot represent.

The canonical `/work/CSPP/ohara_803/genaspen` tree is never modified.  The job
uses an isolated copy, applies `runtime_type3_multiplier.patch`, builds a
job-local predictor, and writes a job-local calibrated machine model.

The calibration objective is balanced by kernel: runtime coefficients minimize
mean absolute percentage error without using validation points, and power uses
a non-negative minimax-per-kernel linear program over the native rate features.
All final numbers are re-run through the native GenASPEN runtime, power, and
energy prediction path.
