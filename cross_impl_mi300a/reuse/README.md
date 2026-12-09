# Reused MI300A measurement set

`measurements_53615.csv` is the complete measurement output recovered from
Sirius PBS job `53615.pbs`.  That job completed every HIP and AMDGPU.jl
measurement, then stopped before model generation because a logging patch did
not match the Julia generator source.

- Rows: 162 (plus one header row)
- Unique implementation/family/kernel/phase/N keys: 162
- HIP rows: 81; Julia rows: 81
- FMO rows: 84; XSBench/CG rows: 78
- Minimum power samples in any row: 9
- SHA-256: `a6aaf1881e368a78890860f9e435890cedc0198e89c9f2c443f13fae60f0f80a`
- Job source commit: `910448c41a3de8074ad645289d97f1cf28f1b63a`

The follow-up job audits all of these invariants before reusing the CSV and
copies the exact input into its result archive.  No GH1 file was modified.
