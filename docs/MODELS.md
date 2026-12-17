# Machine Learning Engine, Evaluation, Explainability & Inference

This document specifies the design, validation methodology, measured performance, explainability, and artifact registry of the Machine Learning Engine (`ml/src/predmaint/`).

---

## 1. Design Principles & Anti-Leakage Guarantees

1. **Strict Separation of Training, Validation, and Test Splits:**
   - **AI4I 2020:** Stratified 70% / 15% / 15% split (`7,000` train / `1,500` val / `1,500` test rows) stratified jointly on `machine_failure × type`.
   - **NASA C-MAPSS (`FD001`–`FD004`):** Engine-level 80% / 20% train/validation split of run-to-failure training engines (`split_units`), plus the official NASA held-out test engine trajectories (`test_FD00x.txt` + `RUL_FD00x.txt`).
   - All preprocessors (`Ai4iPreprocessor`, `CmapssPreprocessor`), scalers (`StandardScaler`, `ConditionScaler`), correlation/variance filters, and oversamplers are fitted **exclusively on the training split**.
2. **Validation-Driven Model & Threshold Selection:**
   - Probability thresholds for failure classification are tuned on the **validation Precision–Recall curve** (`optimize_probability_threshold`) and transferred unchanged to the held-out test set.
   - Winning models are selected strictly on **validation metrics** (`PR-AUC` for imbalanced failure classification; `RMSE` for RUL regression). Accuracy is never used to select a classifier because the `3.39%` minority failure rate makes accuracy (`96.60%` majority-class baseline) uninformative.
3. **Distinct Physical Quantities in Inference:**
   - **Failure Probability** ($\in [0, 1]$) measures instantaneous breakdown likelihood under current operating stress (AI4I).
   - **Anomaly Score** ($\in [0, 1]$) measures multi-sensor departure from typical operating envelopes (Isolation Forest).
   - **Remaining Useful Life (RUL)** ($\in [0, 125]$ cycles) measures cumulative turbofan degradation distance to exhaustion (C-MAPSS).
   - The inference engine (`predict_machine_health`) never equates failure probability with RUL cycles.

---

## 2. AI4I 2020 — Machine Failure Classification

### 2.1 Compared Models & Imbalance Strategies
Implemented in [`ml/src/predmaint/models/classification.py`](../ml/src/predmaint/models/classification.py):
- **Classifier Families:**
  - `logistic_regression` ($L_2$-regularized linear baseline)
  - `random_forest` (300 trees, `max_depth=12`, `min_samples_leaf=2`)
  - `xgboost` (250 histogram-binned trees, `max_depth=5`, `learning_rate=0.05`, `eval_metric="aucpr"`)
- **Imbalance Strategies Compared on Validation:**
  - `unweighted`: Uniform sample weights.
  - `class_weighted`: Inverse class frequency (`class_weight="balanced"` / `"balanced_subsample"` / `scale_pos_weight = N_neg / N_pos`).
  - `minority_oversampled`: Random minority-class oversampling applied strictly inside the training fold (`target_ratio=0.25`).

### 2.2 Measured Classification Results (Dataset `2a9f192b0abc`, Model `a68f9aa2a4f1`)

#### Held-Out Test Split (`n = 1,500`, `51` Failures, Majority Baseline Accuracy = `96.60%`)

| Model Family | Imbalance Strategy | Val-Tuned Threshold ($\tau$) | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Test Precision | Test Recall | Test F1 | Brier Score | Test Accuracy | Confusion Matrix `(TN, FP, FN, TP)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `logistic_regression` | `class_weighted` | `0.8752` | `0.4727` | `0.5938` | `0.9574` | `0.4366` | `0.6078` | `0.5082` | `0.0948` | `0.9600` | `(1409, 40, 20, 31)` |
| **`random_forest` (Selected)** | `class_weighted` | **`0.5099`** | **`0.9226`** | **`0.8577`** | `0.9708` | **`0.9268`** | **`0.7451`** | **`0.8261`** | **`0.0108`** | **`0.9893`** | **`(1446, 3, 13, 38)`** |
| `xgboost` | `class_weighted` | `0.8507` | `0.9125` | `0.8333` | **`0.9736`** | `0.8043` | `0.7255` | `0.7629` | `0.0136` | `0.9847` | `(1440, 9, 14, 37)` |

- **Selection Justification:** `random_forest` achieved the highest validation PR-AUC (`0.9226`) and validation F1 (`0.8866`). On the held-out test set, it catches `38 / 51` failures (`74.51%` recall) with only `3` false alarms out of `1,449` healthy machines (`92.68%` precision, Brier score `0.0108`). Of the `13` missed failures, `10` are tool-wear failures (`TWF`), `2` heat-dissipation (`HDF`) and `1` power (`PWF`); none is a random failure (`RNF`). Tool-wear failures happen at a high but variable tool wear, so a snapshot model with a single threshold misses part of them (verified by re-scoring the test split with `a68f9aa2a4f1`).

---

## 3. Unsupervised Anomaly Detection (Isolation Forest)

Implemented in [`ml/src/predmaint/models/anomaly.py`](../ml/src/predmaint/models/anomaly.py):
- Fitted on normal (non-failure) training telemetry (`n_estimators=250`, `contamination=0.05`) and calibrated to a normalized `[0, 1]` severity scale (`threshold = 0.7504` at the 95th training quantile).
- **Test Split Comparison vs. Failure Labels:**
  - Mean anomaly score on normal machines: `0.3503` vs. failed machines: `0.6817` (**AUROC vs. failure = `0.8566`**, **failure rate enrichment = `6.38x`**).
  - Overlap at default threshold (`0.7504`): `TP = 18`, `FP = 65` (anomalous non-failures), `FN = 33` (normal-envelope failures), `TN = 1,384`.
  - **Why False Positives Occur (`65` cases):** Machines operating at high spindle speed (`rotational_speed_rpm`) with low torque or elevated ambient temperature while cutting tools are fresh occupy the outer 5% of sensor space without crossing a physical breakdown threshold.
  - **Why False Negatives Occur (`33` cases):** Gradual tool-wear (`TWF`), heat-dissipation (`HDF`), and random (`RNF`) failures frequently occur when individual sensors remain within 1–1.5 standard deviations of their marginal means, demonstrating why supervised classifiers and unsupervised anomaly detectors are complementary.

---

## 4. NASA C-MAPSS — Remaining Useful Life (RUL) & PyTorch LSTM

Implemented in [`ml/src/predmaint/models/regression.py`](../ml/src/predmaint/models/regression.py) and [`ml/src/predmaint/models/lstm.py`](../ml/src/predmaint/models/lstm.py):
- **Tabular Regressors:** `random_forest` (`n_estimators=200`, `max_depth=14`) and `xgboost` (`n_estimators=350`, `max_depth=6`, `learning_rate=0.04`) trained on condition-normalized sensors, 5- and 20-cycle rolling means/standard deviations, and 20-cycle linear degradation slopes.
- **Sequential PyTorch LSTM (`RulLstmNetwork`):** 2-layer LSTM (`hidden_size=64`, `dropout=0.2`) with length-aware masking for left-padded short trajectories + `LayerNorm` + 2-layer `SiLU` regression head, trained with `AdamW`, gradient clipping (`1.0`), `ReduceLROnPlateau`, and validation-RMSE early stopping on 30-cycle sliding windows.

### 4.1 Measured C-MAPSS Official Test Engine Benchmark Results

All test metrics are evaluated strictly on the **final observed cycle** of each official test engine (`100`, `259`, `100`, and `248` test engines respectively) against NASA's ground-truth `RUL_FD00x.txt` targets (capped at `125` cycles):

| Subset | Operating Conditions / Fault Modes | Model Family | Validation RMSE | Official Test RMSE (cycles) | Official Test MAE (cycles) | Test $R^2$ | NASA PHM08 Asymmetric Score | Critical Horizon ($\text{RUL} \le 30$) RMSE | Registry Version |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **FD001** | 1 cond / 1 fault | `random_forest` | `15.847` | `16.249` | `11.699` | `0.8356` | `701.5` | `11.71` | `89b9ebbc221d` |
| **FD001** | 1 cond / 1 fault | `xgboost` | `15.474` | `15.858` | `11.559` | `0.8434` | `583.9` | `8.96` | `89b9ebbc221d` |
| **FD001** | 1 cond / 1 fault | **`lstm` (Selected)** | **`13.669`** | **`14.633`** | **`10.845`** | **`0.8667`** | **`404.2`** | **`3.94`** | `89b9ebbc221d` |
| **FD002** | 6 cond / 1 fault | `random_forest` | `17.293` | `15.394` | `11.398` | `0.8715` | `1210.7` | `7.68` | `9c0707cb55bb` |
| **FD002** | 6 cond / 1 fault | **`xgboost` (Selected)** | **`16.408`** | **`15.133`** | `10.960` | **`0.8758`** | **`1190.2`** | **`4.65`** | `9c0707cb55bb` |
| **FD002** | 6 cond / 1 fault | `lstm` | `16.687` | `15.662` | **`10.804`** | `0.8670` | `1823.3` | `5.65` | `9c0707cb55bb` |
| **FD003** | 1 cond / 2 faults | `random_forest` | `12.973` | `15.427` | `10.832` | `0.8449` | `594.4` | `8.13` | `96c305120006` |
| **FD003** | 1 cond / 2 faults | `xgboost` | `11.876` | **`14.327`** | **`10.727`** | **`0.8662`** | `419.5` | `6.02` | `96c305120006` |
| **FD003** | 1 cond / 2 faults | **`lstm` (Selected)** | **`11.661`** | `14.373` | `10.834` | `0.8653` | **`313.4`** | **`5.89`** | `96c305120006` |
| **FD004** | 6 cond / 2 faults | `random_forest` | `17.203` | `17.035` | `12.469` | `0.8429` | `2140.4` | `10.83` | `b90fcf994daf` |
| **FD004** | 6 cond / 2 faults | `xgboost` | `16.968` | `16.357` | `11.849` | `0.8552` | `1580.3` | `9.14` | `b90fcf994daf` |
| **FD004** | 6 cond / 2 faults | **`lstm` (Selected)** | **`16.652`** | **`15.333`** | **`11.045`** | **`0.8727`** | **`1358.6`** | **`8.69`** | `b90fcf994daf` |

---

## 5. Explainability & Attribution (`ml/src/predmaint/evaluation/explainability.py`)

- **Global Attributions:** Combines native model importances, model-agnostic permutation importance (`compute_permutation_feature_importance`), and exact SHAP values (`shap.TreeExplainer` / `shap.LinearExplainer` via `compute_global_shap_summary`).
  - **AI4I Top SHAP Drivers:** `mechanical_power_w` (`0.0894`), `rotational_speed_rpm` (`0.0833`), `torque_nm` (`0.0690`), `heat_dissipation_index` (`0.0578`), `tool_strain_min_nm` (`0.0556`), and `temperature_difference_k` (`0.0444`).
  - **C-MAPSS Top SHAP Drivers:** Short-window condition-normalized rolling means (`sensor_4_mean_5`, `sensor_11_mean_5`, `sensor_15_mean_5`, `sensor_9_mean_5`, `sensor_17_mean_5`) and 20-cycle linear degradation slopes (`sensor_11_slope_20`, `sensor_12_slope_20`, `sensor_8_slope_20`).
- **Local Per-Sample Explanations:** `explain_single_sample` attaches the top-$k$ contributing features, their raw sensor values, attribution magnitudes, and directional effects (`increases_failure_risk` / `decreases_predicted_rul`) to every inference response alongside `EXPLAINABILITY_DISCLAIMER`.

---

## 6. Model Artifact Registry & Inference Engine

### 6.1 Registry Layout (`ml/artifacts/registry/`)
```text
ml/artifacts/registry/
├── ai4i/
│   ├── LATEST                      # -> a68f9aa2a4f1
│   └── a68f9aa2a4f1/
│       ├── metadata.json           # SHA-256 digests, dataset fingerprint, config, metrics
│       ├── preprocessor.joblib     # Fitted Ai4iPreprocessor
│       ├── best_classifier.joblib  # Selected FittedClassifier + tuned threshold
│       ├── all_classifiers.joblib  # LR, RF, and XGBoost fitted models
│       ├── anomaly_detector.joblib # FittedAnomalyDetector (Isolation Forest)
│       ├── feature_names.json
│       ├── explainability.json
│       └── evaluation_report.json
└── cmapss_fd001/ ... cmapss_fd004/
    ├── LATEST
    └── <version>/
        ├── metadata.json
        ├── preprocessor.joblib     # Fitted CmapssPreprocessor
        ├── tabular_regressors.joblib
        ├── lstm_checkpoint.pt      # Loaded with weights_only=True
        ├── feature_names.json
        ├── explainability.json
        └── evaluation_report.json
```

### 6.2 CLI & Python Inference Usage

```bash
# Train all models or specific tasks
uv run predmaint-train ai4i
uv run predmaint-train cmapss --subset FD001 --subset FD002 --subset FD003 --subset FD004
uv run predmaint-train status
```

```python
from predmaint.inference import (
    detect_anomaly,
    predict_failure_probability,
    predict_machine_health,
    predict_remaining_useful_life,
)

# 1. AI4I Failure Probability & Anomaly Detection
reading = {
    "type": "L",
    "air_temperature_k": 302.4,
    "process_temperature_k": 310.1,
    "rotational_speed_rpm": 1320.0,
    "torque_nm": 62.5,
    "tool_wear_min": 210.0,
}
failure_res = predict_failure_probability(reading)
anomaly_res = detect_anomaly(reading)
health_res = predict_machine_health(sensor_input=reading)
```
