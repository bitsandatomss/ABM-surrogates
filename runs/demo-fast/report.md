# Predictability Atlas: `demo-fast`

Generated 2026-10-23T15:57:02 by `surrogate_abm demo-fast`.

This run asks a narrow, testable version of the surrogate question: given exact trajectories from a family of cellular automata, what can be learned, at what level of abstraction, for how long, and at what oracle cost?

## Headline findings

- Full local observation (radius 1) reaches median h90 = 60.0 steps for the learned MLP; elementary-CA rules are recoverable from a complete neighbourhood.
- Centre-only observation (radius 0) reaches median h90 = 1.0 steps; partial observability, not rule complexity alone, is the dominant limit in this testbed.
- A per-rule macro surrogate beats the partial micro-surrogate's h90 on 96% of seen rules (median macro horizon 60.0 vs micro h90 1.0 steps).
- Budgeted exact trajectories reach median accuracy 0.580 at or below a 10% oracle budget, versus 0.534 for threshold gating. Uncertainty ranking (0.580) is indistinguishable from random selection (0.579); the budget, not where it is spent, is the main lever in this partial-observation regime.

## Experimental setup

- Rules: 64 ECA rules, 48 seen during training and 16 held out.
- Grid: width 48, 60 steps, `periodic` boundaries, initial density 0.5.
- Observation budgets: 10 training ICs, 4 validation ICs, 4 test ICs per rule.
- Contexts (neighbourhood radius): [1, 0]. Radius 1 is the full elementary-CA neighbourhood; radius 0 observes only the centre cell.
- Surrogates: bilinear rule-conditioned selector, MLP over (neighbourhood, rule truth table), and a per-rule ridge macro forecaster.

## Microscopic predictability

`h90` is the first step at which cellwise accuracy falls below 0.90 (capped at the rollout length). `one_step` is next-state accuracy.

| context | model | seen | n | median_h90 | median_h50 | mean_one_step_accuracy | median_final_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | bilinear | no | 16 | 1.000 | 60.000 | 0.697 | 0.766 |
| 0 | bilinear | yes | 48 | 1.000 | 11.000 | 0.615 | 0.552 |
| 0 | mlp | no | 16 | 1.000 | 60.000 | 0.714 | 0.766 |
| 0 | mlp | yes | 48 | 1.000 | 11.000 | 0.619 | 0.552 |
| 0 | persistence | no | 16 | 1.000 | 1.000 | 0.503 | 0.523 |
| 0 | persistence | yes | 48 | 1.000 | 1.000 | 0.520 | 0.505 |
| 1 | bilinear | no | 16 | 60.000 | 60.000 | 1.000 | 1.000 |
| 1 | bilinear | yes | 48 | 60.000 | 60.000 | 1.000 | 1.000 |
| 1 | mlp | no | 16 | 60.000 | 60.000 | 1.000 | 1.000 |
| 1 | mlp | yes | 48 | 60.000 | 60.000 | 1.000 | 1.000 |
| 1 | persistence | no | 16 | 1.000 | 1.000 | 0.503 | 0.523 |
| 1 | persistence | yes | 48 | 1.000 | 1.000 | 0.520 | 0.505 |

![Predictability by regime](plots/horizon_by_regime.png)

![Damage vs horizon](plots/horizon_vs_damage.png)

![Complexity landscape](plots/complexity_landscape.png)

### What predicts partial-observation predictability?

| feature | spearman_rho | p_value | n |
| --- | --- | --- | --- |
| anf_degree | 0.421 | 0.104 | 16 |
| compressibility | -0.108 | 0.691 | 16 |
| damage_final | -0.195 | 0.470 | 16 |
| damage_rate | -0.228 | 0.396 | 16 |
| lambda | -0.421 | 0.105 | 16 |
| nonlinearity | -0.421 | 0.104 | 16 |
| sensitivity | -0.454 | 0.077 | 16 |

These are associations across 16 rules, not causal claims. The useful result is the sign and the mechanism: damage growth and compressibility are proxies for how quickly local uncertainty becomes global disagreement.

## Macro (effective-dynamics) predictability

| model | seen | n | median_macro_horizon | median_density_horizon | median_macro_rmse | median_persistence_horizon |
| --- | --- | --- | --- | --- | --- | --- |
| macro_global | no | 16 | 60.000 | 60.000 | 0.024 | 7.000 |
| macro_global | yes | 48 | 60.000 | 52.000 | 0.035 | 7.000 |
| macro_rule | yes | 48 | 60.000 | 60.000 | 0.026 | 7.000 |

On seen rules, the macro model beats the centre-only micro-surrogate on 95.8% of rules. Median macro horizon: 60.0 steps; median micro h90: 1.0 steps.

![Macro vs micro](plots/macro_vs_micro.png)

## Adaptive fidelity

| strategy | n_rules | median_min_exact_fraction_for_99pct | median_accuracy_at_10pct_budget |
| --- | --- | --- | --- |
| budget: random subset | 6 | 1.000 | 0.579 |
| budget: uncertainty-ranked | 6 | 1.000 | 0.580 |
| threshold gating | 6 | 1.000 | 0.534 |

Budgeted exact trajectories reach median accuracy 0.580 at or below a 10% oracle budget, versus 0.534 for threshold gating. Uncertainty ranking (0.580) is indistinguishable from random selection (0.579); the budget, not where it is spent, is the main lever in this partial-observation regime.

Threshold gating is limited here because uncertainty is diffuse: a threshold either queries almost everything or almost nothing. A budgeted policy can spend a fixed fraction of exact calls without needing a well-calibrated probability threshold.

![Fidelity Pareto](plots/fidelity_pareto.png)

## Error growth

![Error growth](plots/error_growth.png)

## Interpretation and limits

- **Rule recovery is not the hard part when the neighbourhood is fully observed.** The bilinear selector is an existence proof that a rule-conditioned surrogate can generalise the exact lookup to held-out rules. This is a designed upper bound, not a generic deep-learning result.
- **Partial observation is the informative regime.** The centre-only surrogate cannot identify the rule; its horizon varies systematically with damage spreading and effective complexity.
- **Macro prediction is a different task.** A macro model can track collective variables after cellwise prediction has failed, but it can also miss rare, structure-dependent transitions. It is not a substitute for exact validation.
- **No speedup is claimed for ECA.** A learned local table costs about the same as the exact ECA table. Surrogate value here is epistemic (what is learnable, what is predictable) and methodological (how to budget oracle calls). The cost argument becomes substantive for expensive agent-based or biological simulations.
- **Chaos and computational irreducibility are not abolished.** A surrogate inherits the sensitivity of the system it approximates. The atlas measures where that inheritance bites.

## Reproduce

```powershell
python -m surrogate_abm atlas --config runs\demo-fast\config.json
python -m surrogate_abm demo
python -m surrogate_abm lifelike
```

Outputs: `micro.csv`, `macro.csv`, `fidelity.csv`, `rule_features.csv`, `damage_curves.npz`, `summary.json`, `plots/`.

## Next experiments

1. Cross-rule meta-learning with a transformer over rule descriptions, not just an 8-bit truth table.
2. Active querying: choose which initial conditions or interventions maximise information per exact oracle call.
3. Surrogate-guided search for self-reproducing and evolvable automata, with exact validation of every claimed discovery.
4. Hierarchical coarse-graining: learn which macroscopic variables preserve the rare transitions that matter.
5. Extend the same scheduler to two-dimensional Life-like automata and to genuinely expensive agent-based models.
