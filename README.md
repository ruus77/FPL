# FPL Points Prediction

Engineering thesis project: predicting Fantasy Premier League (FPL) player points with machine
learning and combining the base models into a meta-model.

## Models

| Level | Models | Training |
| :--- | :--- | :--- |
| Base | GLM (glum), XGBoost, MLP, Conv1D | each with **MSE** and **FPLLoss** (price- and minutes-weighted MSE) |
| Meta | NNLS, Ridge with context features, mean ensemble, best single model | fitted on validation predictions |

Conv1D uses a window of the last 8 gameweeks; the other models use lagged tabular features.

## Data

| Source | Content |
| :--- | :--- |
| Public FPL dataset (GitHub) | gameweek data, seasons 2022/23 – 2025/26 |
| FPL-Core-Insights | current season 2026/27 |
| football-data.co.uk | betting odds |

- **Chronological split:** train = 2022/23 – 2024/25, validation = 2025/26, test = 2026/27.
- **No leakage:** match features are shifted by one gameweek (`shift(1)`).

## Project structure

```
src/fpl_project/
├── data_processing/        data import, EDA and feature engineering notebooks
├── models/
│   ├── run_experiments.py  entry point of the experiment
│   └── meta_model.ipynb    meta-model analysis
└── scripts/
    ├── config.py           paths, seed, hyperparameters
    ├── data_utils/         feature configuration and engineering
    └── model_utils/        data, datasets, models, losses, evaluation, trainer, selector
        └── pipeline/       data_preparation → tabular / neural → meta → reporting,
                            persistence (saved models), forecast (unplayed fixtures)
```

## Getting started

```bash
pip install -r requirements.txt

# run from the repository root
export PYTHONPATH=src
python -m fpl_project.data_processing.data_import   # download data to Data/
python -m fpl_project.models.run_experiments        # full experiment (~70 min)
```

## Results

Metrics of all models on the chronological splits (full CSVs in esults/\). Test = played gameweeks 1-12 of 2026/27 (data cut at the last gameweek played in November, GW12); the models then predict GW13.

### Validation set (2025/26) - esults/metrics_valid.csv\n
| Model | Loss | Level | MSE | MAE | R² | FPLLoss | MSE budget | MSE mid | MSE premium |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| glm | mse | base | 3.812 | 1.006 | 0.309 | 2.920 | 2.048 | 4.312 | 11.047 |
| xgboost | mse | base | 3.708 | 0.974 | 0.328 | 2.860 | 1.964 | 4.212 | 10.750 |
| mlp | mse | base | 3.755 | 0.975 | 0.320 | 2.894 | 1.978 | 4.273 | 10.851 |
| conv1d | mse | base | 3.754 | 0.980 | 0.320 | 2.902 | 1.964 | 4.285 | 10.804 |
| meta_nnls | mse | meta | 3.654 | 0.989 | 0.338 | 2.829 | 1.900 | 4.166 | 10.669 |
| meta_context | mse | meta | 3.642 | 0.985 | 0.340 | 2.817 | 1.895 | 4.152 | 10.625 |
| mean_ensemble | mse | meta | 3.703 | 0.972 | 0.329 | 2.864 | 1.935 | 4.222 | 10.728 |
| best_single(xgboost) | mse | meta | 3.708 | 0.974 | 0.328 | 2.860 | 1.964 | 4.212 | 10.750 |
| glm | fplloss | base | 3.890 | 1.080 | 0.295 | 2.908 | 2.211 | 4.353 | 10.922 |
| xgboost | fplloss | base | 3.736 | 1.042 | 0.323 | 2.866 | 2.003 | 4.234 | 10.771 |
| mlp | fplloss | base | 3.782 | 0.994 | 0.315 | 2.912 | 2.003 | 4.302 | 10.887 |
| conv1d | fplloss | base | 3.752 | 0.978 | 0.320 | 2.901 | 1.947 | 4.282 | 10.939 |
| meta_nnls | fplloss | meta | 3.672 | 1.031 | 0.335 | 2.834 | 1.909 | 4.184 | 10.743 |
| meta_context | fplloss | meta | 3.657 | 1.008 | 0.337 | 2.821 | 1.909 | 4.164 | 10.688 |
| mean_ensemble | fplloss | meta | 3.731 | 1.005 | 0.324 | 2.873 | 1.969 | 4.246 | 10.755 |
| best_single(xgboost) | fplloss | meta | 3.736 | 1.042 | 0.323 | 2.866 | 2.003 | 4.234 | 10.771 |

### Test set (2026/27, GW1-12) - esults/metrics_test.csv\n
| Model | Loss | Level | MSE | MAE | R² | FPLLoss | MSE budget | MSE mid | MSE premium |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| glm | mse | base | 4.590 | 1.182 | 0.275 | 3.262 | 3.699 | 4.507 | 12.291 |
| xgboost | mse | base | 4.485 | 1.158 | 0.292 | 3.214 | 3.514 | 4.457 | 11.752 |
| mlp | mse | base | 4.511 | 1.195 | 0.288 | 3.252 | 3.429 | 4.505 | 12.128 |
| conv1d | mse | base | 4.448 | 1.201 | 0.298 | 3.213 | 3.410 | 4.429 | 11.993 |
| meta_nnls | mse | meta | 4.369 | 1.196 | 0.310 | 3.161 | 3.300 | 4.363 | 11.892 |
| meta_context | mse | meta | 4.359 | 1.191 | 0.312 | 3.153 | 3.292 | 4.359 | 11.764 |
| mean_ensemble | mse | meta | 4.422 | 1.166 | 0.302 | 3.198 | 3.355 | 4.418 | 11.894 |
| best_single(xgboost) | mse | meta | 4.485 | 1.158 | 0.292 | 3.214 | 3.514 | 4.457 | 11.752 |
| glm | fplloss | base | 4.777 | 1.251 | 0.246 | 3.272 | 4.285 | 4.560 | 12.170 |
| xgboost | fplloss | base | 4.537 | 1.208 | 0.284 | 3.221 | 3.655 | 4.480 | 11.724 |
| mlp | fplloss | base | 4.554 | 1.197 | 0.281 | 3.262 | 3.533 | 4.553 | 11.648 |
| conv1d | fplloss | base | 4.459 | 1.200 | 0.296 | 3.232 | 3.285 | 4.482 | 12.196 |
| meta_nnls | fplloss | meta | 4.395 | 1.224 | 0.306 | 3.167 | 3.309 | 4.400 | 11.853 |
| meta_context | fplloss | meta | 4.378 | 1.204 | 0.309 | 3.149 | 3.332 | 4.375 | 11.697 |
| mean_ensemble | fplloss | meta | 4.484 | 1.187 | 0.292 | 3.214 | 3.485 | 4.465 | 11.771 |
| best_single(xgboost) | fplloss | meta | 4.537 | 1.208 | 0.284 | 3.221 | 3.655 | 4.480 | 11.724 |

GW13 predictions: esults/preds_predict.parquet\ / esults/preds_predict_gw13.csv\.

## Outputs

| Path | Content |
| :--- | :--- |
| [`results/`](results/README.md) | metrics, price-tier tables, meta-model weights, predictions |
| `trained_models/` | fitted base models and preprocessing (`pipeline.persistence.load_trained_models`) |
| `mlflow.db` | MLflow experiment tracking |

Predictions for the next gameweek (`results/preds_predict.parquet`) are produced once betting
odds for its fixtures are published.

## Notes

- Code, comments and `results/README.md` are in English; plot titles and labels in the notebooks
  are in Polish (thesis figures).
