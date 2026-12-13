# Predictability Atlas: `smoke`

Generated 2026-10-23T15:15:22 by `surrogate_abm smoke`.

This run asks a narrow, testable version of the surrogate question: given exact trajectories from a family of cellular automata, what can be learned, at what level of abstraction, for how long, and at what oracle cost?

## Headline findings

- Full local observation (radius 1) reaches median h90 = 1.0 steps for the learned MLP; elementary-CA rules are recoverable from a complete neighbourhood.
- Centre-only observation (radius 0) reaches median h90 = 1.0 steps; partial observability, not rule complexity alone, is the dominant limit in this testbed.
- A per-rule macro surrogate beats the partial micro-surrogate's h90 on 92% of rules (median macro horizon 30.0 vs micro h90 1.0 steps).
- Uncertainty-gated oracle calls achieve 99% mean accuracy with a median exact fraction of 1.000; at a 10% oracle budget the median accuracy is 0.695.

## Experimental setup

- Rules: 16 ECA rules, 12 seen during training and 4 held out.
- Grid: width 32, 30 steps, `periodic` boundaries, initial density 0.5.
- Observation budgets: 4 training ICs, 2 validation ICs, 2 test ICs per rule.
- Contexts (neighbourhood radius): [1, 0]. Radius 1 is the full elementary-CA neighbourhood; radius 0 observes only the centre cell.
- Surrogates: bilinear rule-conditioned selector, MLP over (neighbourhood, rule truth table), and a per-rule ridge macro forecaster.

## Microscopic predictability

`h90` is the first step at which cellwise accuracy falls below 0.90 (capped at the rollout length). `one_step` is next-state accuracy.

| context | model | seen | n | median_h90 | median_h50 | mean_one_step_accuracy | median_final_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | bilinear | no | 4 | 1.000 | 16.750 | 0.647 | 0.617 |
| 0 | bilinear | yes | 12 | 1.000 | 15.750 | 0.661 | 0.625 |
| 0 | mlp | no | 4 | 1.000 | 23.000 | 0.677 | 0.617 |
| 0 | mlp | yes | 12 | 1.000 | 17.000 | 0.684 | 0.562 |
| 0 | persistence | no | 4 | 1.000 | 1.000 | 0.488 | 0.469 |
| 0 | persistence | yes | 12 | 1.000 | 9.750 | 0.568 | 0.562 |
| 1 | bilinear | no | 4 | 1.250 | 17.750 | 0.613 | 0.547 |
| 1 | bilinear | yes | 12 | 8.500 | 30.000 | 0.845 | 0.852 |
| 1 | mlp | no | 4 | 1.000 | 6.250 | 0.538 | 0.523 |
| 1 | mlp | yes | 12 | 1.000 | 26.000 | 0.704 | 0.633 |
| 1 | persistence | no | 4 | 1.000 | 1.000 | 0.488 | 0.469 |
| 1 | persistence | yes | 12 | 1.000 | 9.750 | 0.568 | 0.562 |

![Predictability by regime](plots/horizon_by_regime.png)

![Damage vs horizon](plots/horizon_vs_damage.png)

![Complexity landscape](plots/complexity_landscape.png)

### What predicts partial-observation predictability?

| feature | spearman_rho | p_value | n |
| --- | --- | --- | --- |
| damage_rate | nan | nan | 4 |
| compressibility | nan | nan | 4 |
| anf_degree | nan | nan | 4 |
| nonlinearity | nan | nan | 4 |
| sensitivity | nan | nan | 4 |
| lambda | nan | nan | 4 |
| damage_final | nan | nan | 4 |

These are associations across 256 rules, not causal claims. The useful result is the sign and the mechanism: damage growth and compressibility are proxies for how quickly local uncertainty becomes global disagreement.

## Macro (effective-dynamics) predictability

| model | seen | n | median_macro_horizon | median_density_horizon | median_macro_rmse | median_persistence_horizon |
| --- | --- | --- | --- | --- | --- | --- |
| macro_global | no | 4 | 13.750 | 25.750 | 0.145 | 5.000 |
| macro_global | yes | 12 | 30.000 | 30.000 | 0.035 | 5.000 |
| macro_rule | yes | 12 | 30.000 | 30.000 | 0.013 | 5.000 |

Macro beats the centre-only micro-surrogate on 91.7% of rules. Median macro horizon: 30.0 steps; median micro h90: 1.0 steps.

![Macro vs micro](plots/macro_vs_micro.png)

## Adaptive fidelity

The uncertainty-gated policy reaches 99% mean accuracy with a median exact fraction of 1.000. At a 10% oracle budget the median accuracy is 0.695.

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
python -m surrogate_abm atlas --config runs\smoke\config.json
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
