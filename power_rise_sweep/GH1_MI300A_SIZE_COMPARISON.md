# Mercury GH1 and MI300A power-measurement sizes

The Mercury GH1 values below were read from the measurement summaries under
`/home/k43012/20260630_genaspen`. The MI300A prior values are the points used in
`results/power_flatness_plots_20261212/actual_power_points.csv`. The new MI300A
grid is the lower-size sweep introduced in commit
`9a5434c369bc1822b0721fdd5acc57a252463e70`.

All lists are actual `n` arguments. For 2-D and 3-D kernels, `n` is a side
length, not the total number of elements.

| Kernels | Mercury GH1 measured `n` | Prior MI300A measured `n` | New MI300A lower sweep |
|---|---|---|---|
| `axpy`, `copy`, `dot` | 4,194,304; 8,388,608; 16,777,216; 67,108,864; 268,435,456; 270,000,000; 1,000,000,000; 1,073,741,824; 4,000,000,000; 4,100,000,000 | 16,777,216; 23,726,566; 33,554,432; 47,453,133; 67,108,864; 94,906,266; 134,217,728; 189,812,531; 268,435,456; 379,625,062; 536,870,912; 759,250,125; 1,073,741,824; 1,518,500,250; 2,147,483,648 | 262,144; 524,288; 1,048,576; 2,097,152; 4,194,304; 8,388,608; 16,777,216 |
| `softmax`, `gelu`, `relu` | 1,048,576; 4,194,304; 16,777,216; 67,108,864; 268,435,456; 270,000,000; 1,000,000,000; 1,073,741,824; 4,294,967,296; 5,900,000,000; 6,000,000,000 | same 15-point MI300A grid as the three kernels above | 262,144; 524,288; 1,048,576; 2,097,152; 4,194,304; 8,388,608; 16,777,216 |
| `stencil_1d` | 270,000,000; 1,000,000,000; 5,900,000,000 | 67,108,864; 94,906,266; 189,812,531; 268,435,456; 379,625,062; 759,250,125; 1,073,741,824; 1,518,500,250; 2,147,483,648 | 262,144; 524,288; 1,048,576; 2,097,152; 4,194,304; 8,388,608; 16,777,216; 33,554,432; 67,108,864 |
| `stencil_2d`, `laplace` | 8,000; 32,000; 64,000 | 4,096; 6,144; 8,192; 12,288; 16,384; 24,576 | 256; 384; 512; 768; 1,024; 1,536; 2,048; 3,072; 4,096 |
| `stencil_3d` | 500; 1,024; 1,760 | 300; 350; 400; 450; 500; 550; 600; 650; 700 | 32; 48; 64; 80; 96; 128; 160; 192; 256; 300 |
| `spmv`, `spmm` | 16,384; 32,768; 65,536; 131,072; 262,144; 524,288; 800,000; 1,048,576; 1,500,000; 2,000,000; 2,097,152 | 1,000,000; 2,000,000; 4,000,000; 6,000,000; 8,000,000; 12,000,000; 16,000,000 | 16,384; 32,768; 65,536; 131,072; 262,144; 524,288; 1,048,576 |

The earlier MI300A Type 0 grid starts four to sixteen times above the lower GH1
training points. The earlier sparse grid is the clearest mismatch: it starts at
1,000,000 while the GH1 power-of-two sweep starts at 16,384, a factor of about
61. The new sweep therefore concentrates on the unsaturated transition and
uses one overlap point per series to connect it to the earlier dataset.
