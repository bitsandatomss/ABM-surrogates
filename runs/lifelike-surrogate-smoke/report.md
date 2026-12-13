# Life-like automata demo

Grid 16x16, 8 steps, 1 samples per rule, periodic boundaries, initial density 0.3.

| rule | spec | final_density | mean_activity | final_components | final_block_entropy |
| --- | --- | --- | --- | --- | --- |
| life | B3/S23 | 0.2188 | 0.2769 | 0.0820 | 0.5409 |
| highlife | B36/S23 | 0.2422 | 0.3354 | 0.0859 | 0.5573 |
| seeds | B2/S | 0.2266 | 0.4448 | 0.1094 | 0.5342 |
| daynight | B3678/S34678 | 0.3672 | 0.3018 | 0.0664 | 0.6581 |
| maze | B3/S12345 | 0.5664 | 0.0879 | 0.0352 | 0.4387 |

## Plots

### life (B3/S23)

![macro](plots/macro_life.png)

![final](plots/final_life.png)

### highlife (B36/S23)

![macro](plots/macro_highlife.png)

![final](plots/final_highlife.png)

### seeds (B2/S)

![macro](plots/macro_seeds.png)

![final](plots/final_seeds.png)

### daynight (B3678/S34678)

![macro](plots/macro_daynight.png)

![final](plots/final_daynight.png)

### maze (B3/S12345)

![macro](plots/macro_maze.png)

![final](plots/final_maze.png)

## Learned 2-D patch surrogate

A small MLP over 3x3 patches, conditioned on the birth/survival vector, is trained on named rules and evaluated zero-shot on held-out rules. `h90` is the first step below 90% cellwise accuracy.

| rule | one_step_accuracy | h90 | final_accuracy | density_horizon | density_error |
| --- | --- | --- | --- | --- | --- |
| anneal | 0.7803 | 1.0000 | 0.9902 | 8.0000 | 0.0236 |
| move | 0.8506 | 1.0000 | 0.5908 | 3.0000 | 0.0732 |
| replicator | 0.4922 | 1.0000 | 0.9482 | 1.0000 | 0.3757 |

![2-D surrogate](plots/surrogate_2d_accuracy.png)
