# Sirius cross-implementation MI300A comparison

This experiment compares the CUDA-source lineage (HIP on Sirius), Julia
(AMDGPU.jl), and JLIR+LLM models described by the two read-only GH1 reports:

- `/home/k43012/20260630_genaspen/0_julia/0_isc/result/fmo/README.md`
- `/home/k43012/20260630_genaspen/0_julia/0_isc/result/xsbench_cg/README.md`

No GH1 file is modified. `gh1_reference/` is a hash-audited snapshot of the
source, saved models, measurement drivers, and reference CSVs named by those
reports. The PBS job clones this repository, makes disposable HIP/AMDGPU ports
inside `$PBSWRAP_WORK`, and runs GPU work only on an allocated MI300A node.

The experiment has two intentionally separate model-generation panels:

1. The full 12-kernel panel evaluates the already saved GH1 models at new
   Sirius measurements. Missing GH1 models remain missing and reduce coverage.
2. A Sirius regeneration audit generates FMO `direct` and XSBench `lookup`
   from HIP, AMDGPU.jl, and JLIR. These are the complex/context-heavy
   representatives that test whether all three pipelines work on the AMD node.

Runtime and power coefficients are fitted only on training sizes. Target sizes
are held out. JLIR+LLM uses the Julia measurements and coefficients, isolating
the application-model generation method. Static accuracy reports FLOP, load,
store, and MOP (`load_bytes + store_bytes`) MAPE.

Run through PBS (maximum walltime 30 minutes):

```bash
ssh sirius-agent \
  'qsub -N cross-impl-mi300a -A CSPP -q mcrp -l select=1 -l walltime=00:30:00 -j oe' \
  < job/payload-cross-impl-mi300a-sirius.sh
```

The result archive is `summary/cross_impl_mi300a_<job>.tar.gz` in the pbswrap
job directory. `EXECUTION_LOG.md`, the generated-model token/time summary,
measurement CSV, coefficient JSON, per-size predictions, and MAPE summaries
are included.
