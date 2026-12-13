# Collective motion under a noise intervention

10 paired runs · 80 agents · 40 steps · 72 training paths per policy

![Learning curves and calibration](benchmark.png)

## Final budget

| Test | Model | Path MAE | Last step MAE | Whole path covered | Mean band width |
|---|---|---:|---:|---:|---:|
| iid | active | 0.1315 | 0.1094 | 92.8% | 0.801 |
| iid | persistence | 0.4349 | 0.5550 | 89.4% | 0.969 |
| iid | random | 0.1312 | 0.1134 | 91.4% | 0.799 |
| iid | recursive | 0.1161 | 0.0973 | 91.8% | 0.774 |
| shift | active | 0.2104 | 0.2758 | 74.9% | 0.833 |
| shift | persistence | 0.2075 | 0.0649 | 96.2% | 0.970 |
| shift | random | 0.2071 | 0.2876 | 80.6% | 0.835 |
| shift | recursive | 0.1112 | 0.0948 | 90.9% | 0.674 |

## Does active sampling help?

**iid** · Random minus active MAE averaged -0.00028. Active won 4 of 10 repeats. Observed range [-0.00642, +0.01556].

**shift** · Random minus active MAE averaged -0.00329. Active won 6 of 10 repeats. Observed range [-0.03760, +0.03566].

## Cost and interpretation

The benchmark ran 3213 unique simulations in 115.83 s of simulator time including both policies and evaluation. Shared calls count once.

Mean simulation 36.051 ms per path. Active forest batch prediction 1.412 ms per path. Estimated setup 7.06 s including fitting, selection and 49 calibration runs. Estimated break-even 204 new paths. This compares serial simulation with batched point prediction, excludes test audits and I/O, and assumes the observed error is acceptable.

Bands target 90.0% simultaneous coverage over all forecast steps for one exchangeable new path. Shift changes second-half noise beyond the training range and has no coverage guarantee. Width 1 spans all possible orders.

Both forests know the planned noise schedule. Recursive ridge also sees initial polarization, as does persistence. Baselines use the random budget grid. The experiment forecasts collective order, not individual positions. Tree disagreement is a sampling heuristic. A win count is descriptive.