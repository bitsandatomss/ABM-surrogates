# Which forecasts merit an exact simulation?

At **20 of 100** calls, routing reduced mean absolute error by **+0.00381** versus uniform selection. Positive values favor routing. It beat the uniform expectation in 9 of 10 batches.

Paired bootstrap 95% interval [+0.00171, +0.00669]. Repeats are resampled as whole batches. Small samples limit precision.

![Budget and gain curves](routing.png)

| Exact calls | Learned MAE | Uniform MAE | Hindsight minimum | Mean shifted calls |
|---:|---:|---:|---:|---:|
| 0 | 0.11611 | 0.11611 | 0.11611 | 0.0 |
| 5 | 0.10806 | 0.11030 | 0.10149 | 1.1 |
| 10 | 0.10118 | 0.10450 | 0.09152 | 3.8 |
| 15 | 0.09506 | 0.09869 | 0.08312 | 6.3 |
| 20 | 0.08908 | 0.09289 | 0.07554 | 9.6 |
| 25 | 0.08317 | 0.08708 | 0.06856 | 12.2 |
| 30 | 0.07754 | 0.08128 | 0.06203 | 15.1 |
| 35 | 0.07182 | 0.07547 | 0.05585 | 18.1 |
| 40 | 0.06604 | 0.06967 | 0.05002 | 21.4 |
| 45 | 0.05978 | 0.06386 | 0.04456 | 24.3 |
| 50 | 0.05387 | 0.05806 | 0.03935 | 27.5 |
| 55 | 0.04768 | 0.05225 | 0.03438 | 30.3 |
| 60 | 0.04166 | 0.04644 | 0.02961 | 33.2 |
| 65 | 0.03631 | 0.04064 | 0.02504 | 36.1 |
| 70 | 0.03023 | 0.03483 | 0.02066 | 39.0 |
| 75 | 0.02435 | 0.02903 | 0.01650 | 41.8 |
| 80 | 0.01937 | 0.02322 | 0.01255 | 43.6 |
| 85 | 0.01393 | 0.01742 | 0.00881 | 46.0 |
| 90 | 0.00917 | 0.01161 | 0.00535 | 47.9 |
| 95 | 0.00466 | 0.00581 | 0.00231 | 49.2 |
| 100 | 0.00000 | 0.00000 | 0.00000 | 50.0 |

The audit used 1000 new exact paths across all repeats. Each ranking was fixed before any audit outcomes were observed. Exact replacement removes the selected seeded forecast's error. Uniform selection uses its analytic expectation. Hindsight uses the true errors and cannot be deployed.

Each batch mixes ordinary conditions with higher second-half noise. The risk model learned errors only from ordinary calibration cases. Its scores are ranking estimates without a coverage guarantee. Training and calibration paths came from the source study and are outside the new batch budget. These curves measure calls, not elapsed time.