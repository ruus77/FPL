# Experiment results

Test-set performance (season 2026/27, GW 1–12, 7,945 player-matches) of four
base models and four meta-models. Every model is trained twice: with plain **MSE** and with **FPLLoss**,
a weighted MSE that gives more weight to expensive players and players with more expected minutes.

## Key findings

- **Best model:** context Ridge meta-model (MSE training) with test MSE **4.359**, 2.0% lower than the best base model, Conv1D (MSE training), with 4.448.
- **Meta-models help:** the context Ridge beats every base model on MSE (MSE and FPLLoss training).
- **FPLLoss on premium players:** lower premium-tier MSE than plain MSE training for 3 of 4 base models.

## Test results

Lower is better for MSE and MAE, higher for R². **Bold** marks the best value in each column.
Price tiers: **budget** < £4.5m ≤ **mid** < £6.925m ≤ **premium**.

### Trained with MSE

| Model | MSE | MAE | R² | MSE budget | MSE mid | MSE premium |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM | 4.590 | 1.182 | 0.275 | 3.699 | 4.507 | 12.291 |
| XGBoost | 4.485 | **1.158** | 0.292 | 3.514 | 4.457 | **11.752** |
| MLP | 4.511 | 1.195 | 0.288 | 3.429 | 4.505 | 12.128 |
| Conv1D | 4.448 | 1.201 | 0.298 | 3.410 | 4.429 | 11.993 |
| Meta: NNLS | 4.369 | 1.196 | 0.310 | 3.300 | 4.363 | 11.892 |
| Meta: context Ridge | **4.359** | 1.191 | **0.312** | **3.292** | **4.359** | 11.764 |
| Meta: mean ensemble | 4.422 | 1.166 | 0.302 | 3.355 | 4.418 | 11.894 |
| Meta: best single model (XGBoost) | 4.485 | **1.158** | 0.292 | 3.514 | 4.457 | **11.752** |

### Trained with FPLLoss

| Model | MSE | MAE | R² | MSE budget | MSE mid | MSE premium |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GLM | 4.777 | 1.251 | 0.246 | 4.285 | 4.560 | 12.170 |
| XGBoost | 4.537 | 1.208 | 0.284 | 3.655 | 4.480 | 11.724 |
| MLP | 4.554 | 1.197 | 0.281 | 3.533 | 4.553 | **11.648** |
| Conv1D | 4.459 | 1.200 | 0.296 | **3.285** | 4.482 | 12.196 |
| Meta: NNLS | 4.395 | 1.224 | 0.306 | 3.309 | 4.400 | 11.853 |
| Meta: context Ridge | **4.378** | 1.204 | **0.309** | 3.332 | **4.375** | 11.697 |
| Meta: mean ensemble | 4.484 | **1.187** | 0.292 | 3.485 | 4.465 | 11.771 |
| Meta: best single model (XGBoost) | 4.537 | 1.208 | 0.284 | 3.655 | 4.480 | 11.724 |

MAE per price tier and validation-set metrics are in `metrics_test.csv` and `metrics_valid.csv`.

## Models

- **Base models:** GLM (`glum`), XGBoost and MLP on lagged tabular features; Conv1D on the last
  8 gameweeks.
- **Meta-models**, fitted on validation-set predictions of the four base models:
  - *NNLS* – non-negative linear combination,
  - *context Ridge* – Ridge on predictions, position, price tier, minutes and their interactions,
  - *mean ensemble* – simple average,
  - *best single model* – the base model with the lowest validation error.

## Data

| Split | Seasons | Rows | Budget | Mid | Premium |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `train` | 2022/23 – 2024/25 | 80,618 | 29,611 | 47,376 | 3,631 |
| `valid` | 2025/26 | 29,338 | 10,748 | 17,154 | 1,436 |
| `test` | 2026/27 (GW 1–12) | 7,945 | 2,096 | 5,547 | 302 |

- Price tiers are the 50% and 95.5% quantiles of player price in the training set.
- Neural networks train on 74,533 rows; the last gameweeks of 2024/25 (GW ≥ 31,
  6,085 rows) are held out for early stopping.
- Conv1D skips the first 19,031 training rows, which lack a full 8-gameweek history.
- Rows dropped when joining predictions of all models: 0 (valid), 0 (test).

## FPLLoss

Each observation is weighted by price tier and expected minutes:

```
w = w_tier * (ln(1 + m) + eps_min),   m = clip(minutes_ema_3 / 90, 0, 1)
```

| Constant | Value |
| :--- | ---: |
| `w_tier` budget | 1.0 |
| `w_tier` mid (`W_MID`) | 1.25 |
| `w_tier` premium (`W_PREMIUM`) | 2.0 |
| `eps_min` (`EPS_MIN`) | 0.1 |

Weights are not normalised, so FPLLoss values are on a different scale than MSE.

## Hyperparameters

Tuned with `RandomizedSearchCV` (20 candidates, 5-fold `TimeSeriesSplit` with folds split
between gameweeks). Search spaces: `GLM_PARAM_GRID` and `XGB_PARAM_GRID` in `scripts/config.py`.

<details>
<summary><b>GLM</b></summary>

| Parameter | MSE | FPLLoss |
| :--- | ---: | ---: |
| `alpha` | 0.001842 | 0.001842 |
| `family` | `normal` | `normal` |
| `l1_ratio` | 0.2962 | 0.2962 |

</details>

<details>
<summary><b>XGBoost</b></summary>

| Parameter | MSE | FPLLoss |
| :--- | ---: | ---: |
| `colsample_bytree` | 0.6658 | 0.629 |
| `gamma` | 0.6578 | 4.857 |
| `learning_rate` | 0.03804 | 0.01752 |
| `max_depth` | 3 | 3 |
| `min_child_weight` | 9 | 2 |
| `n_estimators` | 159 | 220 |
| `reg_alpha` | 1.94 | 1.146 |
| `reg_lambda` | 1.915 | 2.736 |
| `subsample` | 0.92 | 0.8802 |

</details>

<details>
<summary><b>Neural networks</b></summary>

| Parameter | MLP | Conv1D |
| :--- | ---: | ---: |
| hidden layers | `[128, 64]` | – |
| conv channels | – | `[128, 64]` |
| kernel size | – | 3 |
| window length (gameweeks) | – | 8 |
| dropout | 0.2 | 0.2 |
| learning rate | 0.001 | 0.001 |
| weight decay | 0.005 | 0.005 |
| batch size | 128 | 128 |
| epochs trained (MSE) | 13 | 15 |
| epochs trained (FPLLoss) | 14 | 13 |

</details>

## Files

| File | Content |
| :--- | :--- |
| `metrics_test.csv`, `metrics_valid.csv` | all metrics on the test and validation sets |
| `table_tiers.csv` | MSE and MAE per price tier (2 decimals) |
| `tier_counts.csv` | number of rows per price tier and split |
| `meta_weights.csv` | coefficients and intercepts of the meta-models |
| `preds_valid.parquet`, `preds_test.parquet` | predictions of all models |
| `preds_predict.parquet` | predictions for unplayed fixtures (once betting odds are available) |
| `../trained_models/` | fitted base models and preprocessing |

Reproduce with `PYTHONPATH=src python -m fpl_project.models.run_experiments` (seed `77`).
This file is generated by `scripts/model_utils/pipeline/results_readme.py`.

## Statistical tests

Generated by `PYTHONPATH=src python -m fpl_project.scripts.make_significance_tests` without modifying models or predictions (`statsmodels==0.15.0`).

- `dm_tests.csv`: Diebold–Mariano tests with the Harvey–Leybourne–Newbold small-sample adjustment (`horizon=1`, `lags=0` in `statsmodels.tsa.stattools.diebold_mariano_test`) computed on gameweek-averaged squared-error loss differentials ($T=12$ for all rows; $T=11$ for `premium`, skipping GW 1 which has no premium rows). Group A compares `meta_nnls` against each base model and `mean_ensemble` (with 5-test Bonferroni adjustment); Group B compares `FPLLoss` vs `MSE` training for each model on all rows and on `premium` (`value_ema_3 >= 6.925`). Auxiliary `t_klaster` and `p_klaster` come from an intercept-only OLS on observation-level loss differentials with standard errors clustered by player `code` ($G-1$ degrees of freedom).
- `stationarity_tests.csv` and `stationarity_summary.csv`: KPSS (`regression="c"`, `nlags="auto"`) and ADF (`regression="c"`, `autolag="AIC"`) stationarity tests on clipped `total_points` series for all `639` player-seasons in `2022/23`–`2025/26` with at least 30 played gameweeks (`minutes > 0`). KPSS rejects stationarity ($p < 0.05$) in `10.95%` of series (with `520` series having p-values truncated to `[0.01, 0.1]`), while ADF rejects a unit root ($p < 0.05$) in `85.76%` of series.
- `autocorrelation.csv` and `autocorrelation_summary.csv`: Sample autocorrelation $r(h)$ for lags $h = 1, \dots, 5$ computed with `statsmodels.tsa.stattools.acf(x, nlags=5, adjusted=False, fft=False)` on the same `639` clipped `total_points` series (`0` zero-variance series skipped, leaving `639` series). `autocorrelation.csv` stores per-series `acf_1`..`acf_5` and series length `n`; `autocorrelation_summary.csv` aggregates per season and overall (`season="all"`) with `mean`, `median`, `median_abs`, `q90_abs`, `q95_abs`, `max_abs` of $|r(h)|$, and `pct_significant` (share of series with $|r(h)| > 1.96 / \sqrt{n}$).
