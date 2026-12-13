# Forecasting collective motion

Can a small number of simulations predict how strongly a flock will align after a planned change in noise? The target is polarization, the length of the mean unit heading vector. Values near one indicate alignment. A single case is a random realization, so even perfect knowledge of the mean response leaves some prediction error.

## Protocol

The oracle is a [Vicsek-style model](https://doi.org/10.1103/PhysRevLett.75.1226). Uniform random positions and headings initialize a periodic square of side √(agents / density). At each tick agents move along their old headings and simultaneously adopt the circular mean of neighbors within unit distance, including themselves, plus independent uniform noise in [−width/2, width/2]. The implementation computes all pair distances, with quadratic time and memory per step. Timing results depend on that choice.

Each repeat samples four independent uniform inputs. Density ranges from 0.4 to 3, speed from 0.05 to 0.5 and each noise width from 0 to 4 radians. After floor(steps / 2) updates the second width takes effect. The shifted test instead draws this width from 4.5 to 6.2. Independent simulation seeds are assigned before selection.

Following the broader idea of [surrogate screening for ABMs](https://www.sciencedirect.com/science/article/pii/S0165188918301088), the experiment separates parameter selection from exact evaluation. Both forests fit the entire polarization trajectory from the four planned inputs. These are prospective scenario forecasts with a known schedule. They do not enforce identical pre-intervention predictions across schedules or estimate causal effects.

* Random sampling follows a shuffled pool without replacement.
* Active sampling starts with the same cases. After each fit it ranks remaining cases by variance across trees averaged over time, then queries the highest scoring batch. This can select redundant cases. The variance does not measure total predictive uncertainty.
* Recursive quadratic ridge learns one-step polarization from current polarization, density, speed, current noise and normalized time. It feeds predictions back after initialization. Persistence repeats initial polarization. Both have access to the exact initial order. Persistence requires no training.

Calibration and both test sets stay outside fitting and selection. Each budget is specified in advance. Choosing the best budget after inspecting the curves would require a fresh evaluation. Repeats resample the entire design. Compare policies within repeats, since trajectories, budgets and time points are dependent.

## Reliability and cost

The [simultaneous conformal band](https://www.sciencedirect.com/science/article/pii/S0047259X21001573) uses the maximum absolute error over each calibration path. At requested coverage p and calibration size n, take the ceil((n+1)p)-th smallest score, falling back to the full unit interval if the rank exceeds n. Clip to [0,1]. Coverage is marginal for a new exchangeable trajectory at a fixed budget and model. It need not hold for each parameter setting, for the shifted sample, or simultaneously across a search. Inspect band width alongside coverage.

With defaults each policy trains on 24, 36, 48, 60 and 72 trajectories. The 49 calibration cases cost extra. The 160 test paths per repeat are audits. Break-even divides estimated setup time by the difference between mean simulation and batched prediction time per path. It is hardware dependent and ignores the cost of wrong predictions. For deployment, benchmark against an optimized simulator on the intended workload.

## Budgeted forecasting

The `dispatch` command addresses a different decision from training-set acquisition. Given a fitted surrogate and a new batch, which forecasts should be replaced by exact trajectories? Each trajectory costs one call and the objective is mean absolute polarization error averaged over the batch and forecast steps.

The command reconstructs the recursive model from one repeat's random training paths. A second forest learns the absolute path error on that repeat's calibration paths from the planned inputs, initial order and forecast mean, standard deviation and endpoint. This reuses calibration for supervised learning. No conformal guarantee applies to these scores. Original test labels are excluded. Under equal costs and exact replacement, selecting the largest expected errors maximizes expected error removed. Estimated scores can misrank cases, especially under drift.

### Supply scenarios

Save a CSV like this as `cases.csv`. Each seed identifies a full stochastic realization, including initial conditions. Preserve integer seeds when editing. The command initializes all scenarios and advances only the selected ones.

```csv
density,speed,noise_before,noise_after,seed
1.2,0.1,1.0,2.1,123
2.0,0.3,3.4,5.0,456
```

```powershell
python -m surrogate_abm dispatch --study runs/flock-study --repeat 0 --input cases.csv --budget 1 --outdir runs/custom
```

Without `--input`, generated batches use the original parameter ranges with half the rows rounded down receiving shifted noise. Use `--cases` to set batch size. The default is 100. `--budget` is an integer number of paths, including zero. A tied score favors the earlier row.

* `batch-0.csv` records input order, expected error estimates, rank, exact selection and extrapolation flags for repeat zero.
* `forecast-0.npz` contains arrays `predicted` and `delivered` in matching row order, with columns for steps 1 through T. The latter uses exact results wherever selected.
* `summary.json` records the source, budget and actual calls. The source study supplies 72 training and 49 calibration paths per model at default settings. These are prior costs.

### Audit a policy

Use `--audit` with generated cases to evaluate all source repeats. Each repeat has an independent new batch. The ranking is frozen before scoring. Audit simulates every case once and stores `truth` alongside the predictions. The normal command with matching seed, repeat, budget and batch size gives the same delivered predictions without the extra audit calls.

For a budget k among n cases, uniform selection leaves (1 − k/n) times the original batch MAE in expectation. Perfect hindsight replaces the k largest realized errors. Both are evaluated on exactly the same batch. `frontier.csv` includes subgroup errors and allocation counts. `report.md` shows the paired gain and a percentile bootstrap interval resampling whole repeats. This comparison measures a fixed workload mixture and uses a simulator-specific cost unit. It does not establish wall-clock speedup or performance on other ABMs.

## Replay

Use a fresh output directory for each study. Run `python -m surrogate_abm flock --help` for settings. Reproduce a saved design with the same package versions and code.

```python
import json
from pathlib import Path
import numpy as np
import pandas as pd
from surrogate_abm.flocking import COLUMNS, Study, simulate

root = Path("runs/flock-study")
cfg = Study(**json.loads((root / "config.json").read_text()))
design = pd.read_csv(root / "design-0.csv", index_col="id", float_precision="round_trip")
with np.load(root / "paths-0.npz") as data:
    i = data["ids"][0]
    x = design.loc[i, COLUMNS].to_numpy(dtype=float)
    path = simulate(x, int(design.at[i, "seed"]), cfg)
    np.testing.assert_allclose(path, data["exact"][0])
```

Each design lists only evaluated cases. Archive rows in `exact` correspond to `ids` and include time zero. Final forecasts correspond to `eval_ids` and start at step one. Join `queries.csv` by repeat and ID to inspect selections in order. In `metrics.csv`, timing columns repeat across test splits. Oracle seconds describe the associated training design, including for baseline rows. Use `summary.json` for unique simulation totals.
