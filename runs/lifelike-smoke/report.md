# Life-like automata demo

Grid 24x24, 12 steps, 2 samples per rule, periodic boundaries, initial density 0.3.

| rule | spec | final_density | mean_activity | final_components | final_block_entropy |
| --- | --- | --- | --- | --- | --- |
| life | B3/S23 | 0.2283 | 0.2477 | 0.0720 | 0.5506 |
| highlife | B36/S23 | 0.2891 | 0.3047 | 0.0851 | 0.6015 |
| seeds | B2/S | 0.2023 | 0.4228 | 0.0972 | 0.5023 |
| daynight | B3678/S34678 | 0.3021 | 0.2705 | 0.0616 | 0.6186 |
| maze | B3/S12345 | 0.5521 | 0.0608 | 0.0495 | 0.4295 |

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
