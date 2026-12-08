# MI300A Type6/Type7 calibration execution log

- Status: COMPLETE
- Completed (UTC): 2026-12-08T22:34:29.958000+00:00
- Repository commit: da1306dc88f539e769aa98a269cfa2eb7501bd20
- Training rows: 60
- Held-out validation rows: 45
- Sparse sizes (train/target): [1000000, 4000000, 8000000, 16000000] / [2000000, 6000000, 12000000]
- LULESH sizes (train/target): [96, 128, 160, 192] / [112, 144, 176]
- Validation runtime/power/energy MAPE: 20.8135207% / 4.80817387% / 19.1687099%
- Native routes: Type6 SpMV/SpMM; Type7 LULESH irregular; Type0 plus one shared multiplier for five regular LULESH runtime kernels; Type7 all-13 LULESH power
- LLM prompt/completion tokens: 0 / 0

The canonical GenASPEN source and canonical MI300A machine model were not modified.
Both prediction patches and the calibrated machine were applied only to the job-local copy.
