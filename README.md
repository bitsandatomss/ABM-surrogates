# Predictability-Aware Surrogates for ABMs

A runnable research platform for asking a narrow, testable question:

> Given exact trajectories from a family of dynamical systems, what can be learned, at what level of abstraction, for how long, and at what oracle cost?

The cellular automata atlas compares prediction at microscopic and collective scales. The [flocking benchmark](FLOCKING.md) extends the project to stochastic, interacting mobile agents. It measures the cost of learning, compares active sampling with a matched random control, and tests uncertainty bands under a change in conditions.

## Status

- Python 3.10+ (tested on 3.13).
- Run the regression suite with `python -m pytest`.
- `python -m surrogate_abm demo --fast` runs end-to-end on CPU in roughly 1-2 minutes and writes a report, plots, CSVs, and model checkpoints.
- Results describe synthetic systems. Use repeated runs before interpreting policy differences.

## Run the agent-based benchmark

```powershell
python -m surrogate_abm flock --repeats 10 --outdir runs/flock-study
```

Open `runs/flock-study/report.md` for learning curves, paired differences, simultaneous coverage, and a measured cost estimate. See [experiment design and replay instructions](FLOCKING.md) for assumptions and raw outputs.

## Decide which forecasts to simulate exactly

After the flock study, run a batch with a hard limit of 20 new simulations, or audit the scheduler on fresh batches. Choose empty output directories.

```powershell
python -m surrogate_abm dispatch --cases 100 --budget 20 --outdir runs/my-batch
python -m surrogate_abm dispatch --cases 100 --budget 20 --audit --outdir runs/my-audit
```

The first command returns 100 polarization forecasts with 20 exact replacements. The second spends 100 simulations per study repeat to measure performance at many budgets. On ten fresh batches with seed 2026 the scheduler reduced mean absolute error by 4.1% compared with uniform selection at the same 20-call budget. See [routing assumptions, custom inputs and limitations](FLOCKING.md#budgeted-forecasting).

## Install

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest
```

Or, if dependencies are already present:

```powershell
python -m pytest
python -m surrogate_abm demo --fast --outdir runs\demo-fast
```

The package exposes both `python -m surrogate_abm ...` and the `surrogate-abm` console script.

## What the atlas measures

For a configured set of ECA rules, the pipeline:

1. Computes rule-level features: output bias (`lambda`), Boolean sensitivity, ANF degree, nonlinearity, damage-spreading rate, spacetime compressibility, and a coarse dynamical-regime proxy.
2. Generates exact trajectories from held-out initial conditions.
3. Trains rule-conditioned local surrogates under two observation regimes:
   - `context=1`: the full three-cell ECA neighbourhood. The rule is identifiable in principle.
   - `context=0`: only the centre cell. This is a deliberately partial-observation regime.
4. Evaluates cellwise rollout accuracy, `h50`, `h90`, and one-step accuracy for seen and held-out rules.
5. Fits per-rule and global macroscopic surrogates over density, activity, block entropy, and domain walls.
6. Sweeps threshold-gated policies and budgeted exact-trajectory allocation, including uncertainty-ranked and random controls, and reports the accuracy/oracle-cost trade-off.
7. Writes a self-contained markdown report with plots.

Two surrogates are compared:

- **Bilinear scorer**: `logit(pattern) = sum_j W[pattern, j] * rule_bit[j] + b[pattern]`. This is a strong inductive-bias baseline. Exact ECA is a special case, so it is an existence proof for zero-shot rule generalisation, not a generic deep-learning result.
- **MLP scorer**: a small MLP over the one-hot neighbourhood and the 8-bit rule truth table.

A learned local model compiles to a rule table, so ECA rollout is not faster than the exact ECA. The interesting comparison is information efficiency, abstraction level, and oracle allocation, not raw FLOPs on this toy system.

## Demo results

The following numbers come from:

```powershell
python -m surrogate_abm demo --fast --outdir runs\demo-fast
```

Setup: 64 ECA rules, 48 seen / 16 held out, width 48, 60 steps, periodic boundaries, 10 training / 4 validation / 4 test initial conditions per rule.

Key outcomes:

| Experiment | Result |
| --- | --- |
| Full neighbourhood, held-out rules | Bilinear and MLP both reach exact one-step accuracy and do not fall below 90% cellwise accuracy during the 60-step rollout. |
| Centre-only observation | Median `h90` is 1 step; one-step accuracy is roughly 0.62-0.71 versus 0.52 for persistence. |
| Macro vs micro | The per-rule macro surrogate has a median horizon of 60 steps versus 1 step for the centre-only micro-surrogate, and wins on 96% of seen rules. |
| Adaptive fidelity | Budgeted exact trajectories reach median accuracy 0.580 at or below a 10% oracle budget, versus 0.534 for threshold gating. Uncertainty ranking (0.580) is indistinguishable from random selection (0.579). Reaching 99% still needs the full oracle. |

The fidelity result is **mixed**. Budgeting helps at a fixed 10% oracle cost, but the gain comes from spending the budget at all, not from where it is spent: uncertainty-ranked and random subsets perform the same. A threshold policy is weak here because uncertainty is diffuse, so it queries almost everything or almost nothing. That is useful information about when uncertainty gating is likely to help.

The report also contains rule-feature correlations. With 16 held-out rules they are exploratory only and are not statistically strong. They should not be read as causal claims.

## Commands

Run the fast atlas demo:

```powershell
python -m surrogate_abm demo --fast --outdir runs\demo-fast
```

Run the default quick atlas (all 256 rules, larger grids):

```powershell
python -m surrogate_abm atlas --quick --outdir runs\quick
```

Run a larger configured atlas:

```powershell
python -m surrogate_abm atlas --full --outdir runs\full
```

Re-run a saved configuration:

```powershell
python -m surrogate_abm atlas --config runs\demo-fast\config.json
```

Fidelity settings are configurable in JSON via `fidelity_ics`, `fidelity_budgets`, `fidelity_budget_selectors`, and `fidelity_budget_mode`.

Run a custom subset:

```powershell
python -m surrogate_abm atlas --rules 30,54,90,110 --width 64 --steps 100 --epochs 30 --outdir runs\subset
```

Inspect rule features only:

```powershell
python -m surrogate_abm features --rules 30,90,110,184
```

Run exact 2-D Life-like automata, optionally with a learned patch surrogate:

```powershell
python -m surrogate_abm lifelike --size 48 --steps 80 --surrogate --outdir runs\lifelike
```

## Outputs

A run directory contains:

- `report.md`: human-readable report and headline findings.
- `summary.json`: machine-readable metrics and summary.
- `config.json`: exact configuration for reproducibility.
- `micro.csv`: per-rule microscopic rollout metrics.
- `macro.csv`: per-rule macroscopic forecast metrics.
- `fidelity.csv` and `fidelity_summary.csv`: oracle-budget sweep.
- `rule_features.csv`: complexity and damage-spreading features.
- `damage_curves.npz`: raw damage curves.
- `models/`: saved scorer checkpoints.
- `plots/`: predictability, complexity, macro-vs-micro, error-growth, and fidelity plots.

## Repository layout

```text
surrogate_abm/
  ca/
    elementary.py       exact ECA oracle and batched rule tables
    lifelike.py         exact 2-D Life-like automata
    metrics.py          macro observables, damage curves, rule features
  models/
    scorer.py           bilinear and MLP local scorers
    table.py            compiled rule tables, uncertainty, rollouts
    macro.py            ridge macro forecaster and metrics
  config.py             dataclass configuration and presets
  data.py               trajectory and transition datasets
  evaluation.py         accuracy curves and rollout metrics
  fidelity.py           threshold and budgeted oracle policies
  atlas.py              experiment orchestration
  report.py             plots and markdown report
  cli.py                command-line interface
  lifelike_demo.py      exact 2-D demo
  lifelike_surrogate.py patch-MLP 2-D surrogate
tests/
```

## Scientific scope and limits

- **No ECA speedup is claimed.** A learned local table costs about the same as the exact table. Surrogate value becomes substantive for expensive agent-based or biological simulations.
- **Partial observation is the informative regime.** With the full neighbourhood, recovering an ECA rule is close to a lookup problem. With only the centre cell, the model must learn a marginal transition law and predictability collapses quickly.
- **Macro prediction is a different task.** A macro model can track collective variables after cellwise prediction fails, but it can miss rare structure-dependent transitions. It is not a substitute for exact validation.
- **Chaos is not abolished.** A surrogate inherits the sensitivity of the system it approximates. The atlas measures where that inheritance matters.
- **The 2-D surrogate is a bridge, not a Life benchmark.** It demonstrates the same rule-conditioned local-surrogate pattern on 3x3 patches. Larger-scale, long-horizon Life experiments remain future work.

## Roadmap

1. Value-of-information allocation: move beyond fixed budgets and uncertainty rank to decide which trajectories, cells, or interventions are worth exact computation.
2. Compare the flocking benchmark's disagreement policy with expected error reduction per oracle call.
3. Rule-conditioned transformers over richer rule descriptions, evaluated on held-out rule families.
4. Hierarchical coarse-graining that preserves rare transitions, not just average density.
5. Genuinely expensive ABM or biological simulators, where oracle calls dominate cost.
6. Surrogate-guided search for self-reproducing or evolvable automata, with exact validation of every claimed discovery.

## Background

- Wolfram, S. (2002). *A New Kind of Science*.
- Langton, C. G. (1990). Computation at the edge of chaos: phase transitions and emergent computation. *Physica D*.
- Mitchell, M., Hraber, P., & Crutchfield, J. P. (1993). Revisiting the edge of chaos: evolving cellular automata to perform computations. *Complex Systems*.
- Gilpin, W. (2023). Model scale versus domain knowledge in statistical forecasting of chaotic systems. *Physical Review Research*.

## License

Apache License 2.0. See `LICENSE` and `pyproject.toml`.
