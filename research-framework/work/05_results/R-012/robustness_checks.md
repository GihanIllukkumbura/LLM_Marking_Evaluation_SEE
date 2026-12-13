# Robustness checks (R-012)

N = 360 responses; 81 questions; 12 papers.

## Positive controls

| Comparison | ICC(2,1) [95% CI] | QWK [95% CI] | Bias |
|---|---|---|---|
| leave_one_marker_out_m1_vs_m2 | 0.482 [0.340, 0.592] | 0.479 [0.388, 0.570] | 0.510 |
| leave_one_marker_out_m2_vs_m1 | 0.482 [0.340, 0.592] | 0.479 [0.383, 0.567] | -0.510 |
| human_upper_bound_m1_vs_consensus | 0.789 [0.689, 0.851] | 0.796 [0.721, 0.854] | 0.255 |
| human_upper_bound_m2_vs_consensus | 0.877 [0.810, 0.915] | 0.824 [0.792, 0.853] | -0.255 |
| llm_run1_vs_run2 | 0.956 [0.946, 0.964] | 0.956 [0.942, 0.967] | -0.028 |
| llm_run1_vs_run3 | 0.958 [0.948, 0.965] | 0.957 [0.944, 0.969] | 0.028 |
| llm_run2_vs_run3 | 0.961 [0.953, 0.969] | 0.961 [0.949, 0.971] | 0.056 |

## Cluster bootstrap (95% percentile intervals)

| Statistic | Observed | Question clusters | Paper clusters |
|---|---|---|---|
| icc | 0.624 | [0.546, 0.700] | [0.565, 0.684] |
| qwk | 0.560 | [0.480, 0.641] | [0.504, 0.610] |
| ni | 0.072 | [-0.007, 0.147] | [0.015, 0.136] |
| bias | -0.765 | [-0.909, -0.621] | [-0.857, -0.648] |
| loa_lo | -2.789 | [-3.067, -2.481] | [-2.959, -2.567] |
| loa_hi | 1.260 | [1.092, 1.403] | [1.102, 1.407] |
