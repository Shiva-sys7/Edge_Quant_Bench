| variant | size KB | size vs base | accuracy | p50 ms | p95 ms | speedup (p50) |
|---|---|---|---|---|---|---|
| base_fp32 | 4481.8 | 1.00x smaller | 98.33% | 0.3728 | 0.4401 | 1.00x |
| base_int8_dynamic | 1129.0 | 3.97x smaller | 98.33% | 1.926 | 2.4861 | 0.19x |
| base_int8_static | 1130.4 | 3.96x smaller | 98.33% | 0.2005 | 0.3106 | 1.86x |
| pruned_fp32 | 1393.3 | 3.22x smaller | 98.52% | 0.2121 | 0.2892 | 1.76x |
| pruned_int8_dynamic | 355.8 | 12.60x smaller | 98.52% | 1.6448 | 2.0548 | 0.23x |
| pruned_int8_static | 357.2 | 12.55x smaller | 98.52% | 0.1141 | 0.1934 | 3.27x |
