# Binary Classification with DVC and MinIO

## Run

1. Copy `.env.example` to `.env`.
2. Start MinIO: `docker compose up -d`.
3. Install dependencies: `pip install -r requirements.txt`.
4. Configure the local DVC credentials: `.\scripts\setup_dvc_remote.ps1`.
5. Run the pipeline: `.\scripts\dvc.ps1 repro`.
6. Push DVC-tracked artifacts to MinIO: `.\scripts\dvc.ps1 push`.

## Outputs

- `artifacts/best_model.joblib` - fitted best estimator
- `artifacts/best_model.json` - model metadata
- `reports/metrics.json` - best-model metrics for DVC
- `reports/leaderboard.csv` - per-model cross-validation leaderboard
- `predictions/predictions.csv` - `id`, `y_pred`, `y_score`

## Experiments

Results from `dvc exp show`:

| Experiment | Created | Best model | Best CV ROC AUC | Test ROC AUC | Random search n_iter | Search jobs |
|---|---:|---|---:|---:|---:|---:|
| workspace | - | catboost | 0.96575 | 0.96630 | 5 | 2 |
| experiment-dummy | Jul 02, 2026 | logistic_regression | 0.94267 | 0.94327 | 12 | 1 |
| ef13f42 [jural-pith] | 11:18 AM | catboost | 0.96575 | 0.96630 | 5 | 2 |
| c40b8e1 [dowie-flea] | 10:55 AM | xgboost | 0.96779 | 0.96810 | 5 | 2 |
| 87792c6 [folio-digs] | 10:51 AM | lightgbm | 0.96845 | 0.96881 | 5 | 2 |

## Notes

- `train.csv` is used for `StratifiedKFold` model selection with `ROC AUC`.
- `test.csv` is used only for final inference.
- All training and search parameters live in `params.yaml`.
- `.\scripts\dvc.ps1` sets `DVC_SITE_CACHE_DIR` inside the repo to avoid the Windows/OneDrive SQLite cache error.
