# MI300A power-rise sweep

This campaign extends the measured-power data below the previously used problem
sizes so that the idle-to-saturated transition is represented rather than
sampling mostly the saturated plateau.

The HIP and Julia jobs use the same problem-size grids. Each point repeats the
same kernel for roughly two seconds while sampling MI300A power. Existing
measurements and figures are not overwritten.

Size grids:

- Type 0 (`axpy`, `copy`, `dot`, `softmax`, `gelu`, `relu`):
  262144 through 16777216, powers of two
- `stencil_1d`: 262144 through 67108864, powers of two
- `stencil_2d` and `laplace`: 256, 384, 512, 768, 1024, 1536, 2048,
  3072, 4096
- `stencil_3d`: 32, 48, 64, 80, 96, 128, 160, 192, 256, 300
- `spmv` and `spmm`: 16384 through 1048576, powers of two

The largest point in each new grid overlaps the earlier MI300A campaign, making
it possible to check continuity before combining the datasets.
