# MLOps & Model Lifecycle Management

This document describes the MLOps layer: self-hosted MLflow experiment tracking and model registry, explicit production lifecycle management with promotion gates and rollback, statistical data-drift monitoring, ground-truth performance tracking, and the automated retraining pipeline.

---

## 1. Architecture Overview

```
ml/artifacts/registry/<task>/
├── <version>/               immutable model bundle + SHA-256 manifest
├── LATEST                   most recently trained bundle
├── lifecycle.json           production pointer, history, and per-version stage
└── evaluations/             held-out benchmark comparison reports (<evaluation_id>.json)

ml/artifacts/drift/<task>/
└── <dataset_version>.json   training-split reference quantiles, histograms, and categories

ml/artifacts/labels/<snapshot_id>/
├── labels.parquet           validated supplementary ground-truth outcomes
└── manifest.json            SHA-256 digest and class-balance metadata
```

- **Local registry is the source of truth for serving:** Inference (`predmaint.inference`) always resolves `production_version(settings, task)` from `lifecycle.json` (falling back to `LATEST` only for unmanaged legacy registries).
- **Self-hosted MLflow mirrors every run, bundle, and stage transition:** When `PDM_MLFLOW_TRACKING_URI` is set (default `http://127.0.0.1:5000`), training runs, candidate evaluations, model versions, `@production` aliases, and `lifecycle_stage` tags are logged to MLflow backed by PostgreSQL (`mlflow` database) and a persistent Docker volume (`mlflow_artifacts`).

---

## 2. Self-Hosted MLflow Setup

Start the MLflow container alongside PostgreSQL using the `mlops` Docker Compose profile:

```bash
docker compose --profile mlops up -d --wait
```

- **UI & API URL:** `http://127.0.0.1:5000`
- **Backend store:** PostgreSQL (`postgresql+psycopg://pdm:***@postgres:5432/mlflow`, created automatically by `infrastructure/mlflow/entrypoint.py`).
- **Artifact root:** `/mlflow/artifacts` (persisted in the `mlflow_artifacts` named volume and served via `--serve-artifacts`).

### Experiments & Registered Models

| Experiment | Contents |
|---|---|
| `predmaint-failure-classification` | Logistic Regression, Random Forest, and XGBoost runs on AI4I |
| `predmaint-anomaly-detection` | Isolation Forest runs on AI4I |
| `predmaint-rul-regression` | Random Forest and XGBoost RUL regressors on C-MAPSS `FD001`–`FD004` |
| `predmaint-lstm-forecasting` | PyTorch LSTM sequence models on C-MAPSS `FD001`–`FD004` |
| `predmaint-model-evaluation` | Candidate-vs-production held-out acceptance evaluations |

| Registered Model | Task |
|---|---|
| `predmaint-ai4i` | `ai4i` |
| `predmaint-cmapss-fd001` | `cmapss_fd001` |
| `predmaint-cmapss-fd002` | `cmapss_fd002` |
| `predmaint-cmapss-fd003` | `cmapss_fd003` |
| `predmaint-cmapss-fd004` | `cmapss_fd004` |

---

## 3. Model Lifecycle, Promotion Gate & Rollback

### Lifecycle Stages

Every registered model bundle for a task has one of four stages in `lifecycle.json` (mirrored to `model_versions.stage` in PostgreSQL):

- `production` — currently serving live and batch predictions (`is_active = true`).
- `retired` — previously served in production; kept intact with protected artifacts for instant rollback.
- `candidate` — newly trained bundle that has not yet been promoted (either awaiting evaluation or passed evaluation awaiting human approval).
- `rejected` — candidate that failed one or more acceptance checks against the current production model.

### Acceptance Criteria (`PDM_MLOPS_ACCEPTANCE`)

Training a new model (`predmaint-train` or the retraining pipeline) **never** automatically replaces the production model unless `PDM_MLOPS_AUTO_PROMOTE=true` *and* the candidate passes every check in `predmaint.mlops.gate.evaluate_candidate` on a shared held-out benchmark:

1. **Artifact verification & serving smoke test:** All bundle files verify against `metadata.json` SHA-256 digests and execute end-to-end inference on real held-out inputs.
2. **Failure Classification (`ai4i`):**
   - Absolute floors: `pr_auc >= 0.70`, `recall >= 0.60`, `precision >= 0.50` on at least `20` positive failure samples.
   - Relative to current production: `pr_auc` drop `<= 0.01`, `recall` drop `<= 0.03`, `f1` drop `<= 0.02`, anomaly `auroc` drop `<= 0.03`.
3. **Remaining Useful Life (`cmapss_fd001`..`cmapss_fd004`):**
   - Absolute ceiling: `rmse <= 25.0` cycles across at least `50` held-out test engines.
   - Relative to current production: relative `rmse` increase `<= 2%` (`0.02`), relative `mae` increase `<= 3%` (`0.03`), and critical-horizon (`true_rul <= 30`) `rmse` increase `<= 10%` (`0.10`).

### Rollback Protection

- `ModelArtifactWriter` refuses to overwrite any version that is currently in `production` or appears in `lifecycle.json` history (`was_production`), even with `overwrite=True`.
- Rolling back (`predmaint-mlops rollback <task>` or `POST /api/v1/mlops/tasks/{task}/rollback`) verifies artifact SHA-256 checksums and runs the serving smoke test on the target version before switching traffic.

---

## 4. Data Drift Monitoring vs. Ground-Truth Performance

### Data Drift (`predmaint.mlops.drift`)

Training references (`ml/artifacts/drift/<task>/<dataset_version>.json`) store 10-decile histograms, 101-point quantiles, means, standard deviations, and categorical frequencies from the training split only.

For each monitored feature in a time window (default `24h`, minimum `30` samples):
- **Population Stability Index (PSI):**
  $$\mathrm{PSI} = \sum_{i=1}^{B} (p_i - q_i) \ln\left(\frac{p_i}{q_i}\right)$$
  Warning at $\mathrm{PSI} \ge 0.10$, drift at $\mathrm{PSI} \ge 0.25$.
- **Two-sample Kolmogorov–Smirnov statistic ($D$) and two-sided $p$-value:**
  Drift when $p < 0.01$ and $D \ge 0.20$ (warning when $p < 0.01$ and $D \ge 0.10$).
- **Standardized mean shift:** $|\mu_{\text{cur}} - \mu_{\text{ref}}| / \sigma_{\text{ref}}$.
- **Categorical features (`type`):** Total variation distance (TVD) and Pearson $\chi^2$ goodness-of-fit test.
- **Auxiliary channels (`vibration_mm_s`, `pressure_bar`):** Not part of the AI4I training dataset; compared against an operator-captured production baseline (`POST /api/v1/mlops/drift/baseline`).

### Ground-Truth Performance (`prediction_outcomes`)

Data drift measures *input distribution shift*; it never fabricates accuracy or F1 degradation when labels are absent:
- **Failure classification:** Engineers record actual shop-floor outcomes via `POST /api/v1/mlops/outcomes`. Until at least `min_labels` (`30`) and `min_failures` (`5`) outcomes exist for the active model version, `/api/v1/mlops/performance` reports `status: "insufficient_ground_truth"` and `degraded: null`. Once sufficient ground truth is recorded, live precision, recall, and F1 are compared against the model's held-out test metrics.
- **Remaining Useful Life:** Evaluated strictly on held-out validation/test engine units whose true RUL is known in replay context, preventing training-unit memorization from masking error increases.

---

## 5. CLI & API Reference

### `predmaint-mlops` CLI

```bash
uv run predmaint-mlops init                       # bootstrap lifecycle.json for all trained tasks
uv run predmaint-mlops reference                  # build training-split drift reference files
uv run predmaint-mlops track                      # log all local registry bundles & stages to MLflow
uv run predmaint-mlops verify-mlflow ai4i <ver>   # download bundle from MLflow and verify SHA-256 digests
uv run predmaint-mlops status                     # print production versions, candidates, and MLflow status
uv run predmaint-mlops evaluate ai4i <ver>        # run candidate acceptance gate against production
uv run predmaint-mlops promote ai4i <ver> --reason "Passed held-out benchmark"
uv run predmaint-mlops rollback ai4i --reason "Revert to previous production model"
uv run predmaint-mlops drift ai4i --hours 24      # check drift from JSONL/CSV readings
uv run predmaint-mlops retrain ai4i --reason "Scheduled retrain"
```

### `/api/v1/mlops` Endpoints

| Method & Path | Role | Purpose |
|---|---|---|
| `GET /api/v1/mlops/overview` | `viewer` | Fleet MLOps summary: active models, drift, MLflow, retraining policy |
| `GET /api/v1/mlops/mlflow/status` | `viewer` | MLflow configuration and reachability |
| `GET /api/v1/mlops/mlflow/experiments` | `viewer` | Recent MLflow experiment runs (`?task=...`) |
| `GET /api/v1/mlops/tasks/{task}/lifecycle` | `viewer` | Versions, stages, rollback target, and lifecycle history |
| `GET /api/v1/mlops/tasks/{task}/evaluations` | `viewer` | Held-out candidate evaluation reports |
| `GET /api/v1/mlops/tasks/{task}/evaluations/{id}` | `viewer` | Single candidate evaluation report |
| `POST /api/v1/mlops/tasks/{task}/evaluate` | `engineer` | Run acceptance gate on a candidate version |
| `POST /api/v1/mlops/tasks/{task}/promote` | `admin` | Promote a passing candidate to production |
| `POST /api/v1/mlops/tasks/{task}/rollback` | `admin` | Roll back production to a verified prior version |
| `GET /api/v1/mlops/drift` | `viewer` | Paginated drift report history |
| `GET /api/v1/mlops/drift/latest` | `viewer` | Latest fleet-wide drift report per task |
| `GET /api/v1/mlops/drift/{id}` | `viewer` | Full per-feature PSI, KS, and mean-shift report |
| `POST /api/v1/mlops/drift/check` | `engineer` | Run a drift check over recent PostgreSQL sensor readings |
| `POST /api/v1/mlops/drift/baseline` | `admin` | Capture a production baseline for auxiliary channels |
| `GET /api/v1/mlops/outcomes` | `viewer` | Paginated ground-truth prediction outcomes |
| `POST /api/v1/mlops/outcomes` | `engineer` | Record a ground-truth failure outcome for a prediction |
| `GET /api/v1/mlops/performance` | `viewer` | Live ground-truth classification & held-out RUL performance |
| `GET /api/v1/mlops/retraining` | `viewer` | Paginated retraining runs |
| `GET /api/v1/mlops/retraining/{id}` | `viewer` | Single retraining run with validation, evaluation, and logs |
| `POST /api/v1/mlops/retraining` | `admin` | Queue or execute (`run_now: true`) a retraining pipeline run |
