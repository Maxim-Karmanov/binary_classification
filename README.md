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

## Notes

- `train.csv` is used for `StratifiedKFold` model selection with `ROC AUC`.
- `test.csv` is used only for final inference.
- All training and search parameters live in `params.yaml`.
- `.\scripts\dvc.ps1` sets `DVC_SITE_CACHE_DIR` inside the repo to avoid the Windows/OneDrive SQLite cache error.
