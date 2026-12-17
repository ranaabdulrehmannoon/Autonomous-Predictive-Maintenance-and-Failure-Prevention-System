# Machine learning methodology

How the models are built, evaluated, served and replaced, and what their
results do and do not mean. Every number below comes from the metadata of the
production bundles in `ml/artifacts/registry/` or from the processed-dataset
metadata; details of each step are in [FEATURES.md](FEATURES.md) (preprocessing),
[MODELS.md](MODELS.md) (models and explainability) and [MLOPS.md](MLOPS.md)
(lifecycle and monitoring).

```mermaid
flowchart LR
    raw["Raw files<br/>(checksummed, manifest)"] --> qc["Quality checks<br/>(blocking + warnings)"]
    qc --> split["Split<br/>AI4I: stratified rows<br/>C-MAPSS: by engine"]
    split --> fit["Preprocessor fitted<br/>on the training split only"]
    fit --> train["Train candidates<br/>(several families)"]
    train --> select["Select on validation<br/>(PR-AUC / RMSE)"]
    select --> test["Report on held-out test<br/>(never used for choices)"]
    test --> bundle["Versioned bundle<br/>(SHA-256 per file)"]
    bundle --> gate["Acceptance gate vs production<br/>(shared benchmark, serving path)"]
    gate -->|passed + promoted| prod["Production<br/>(lifecycle.json)"]
    gate -->|failed| keep["Production kept"]
    prod --> serve["Inference<br/>(same preprocessor)"]
    serve --> monitor["Drift (inputs) and<br/>ground-truth performance"]
```

## 1. Problems and data

| Task | Data | Target | Model families compared |
|---|---|---|---|
| Machine failure classification | AI4I 2020 (10,000 synthetic milling observations, CC BY 4.0) | `machine_failure` (3.39 % positive) | logistic regression, random forest, XGBoost; three imbalance strategies |
| Operating anomaly detection | AI4I 2020 | none (unsupervised); evaluated against failure labels | Isolation Forest |
| Remaining useful life | NASA C-MAPSS FD001-FD004 (simulated turbofan run-to-failure) | cycles to failure, capped at 125 | random forest, XGBoost, PyTorch LSTM |

Both datasets are **synthetic or simulated**: AI4I 2020 is generated from a
physical model of a milling process, C-MAPSS from an engine simulator. Results
describe performance on those datasets, not on real equipment. See
[DATASETS.md](DATASETS.md) for sources, licences and known peculiarities.

## 2. Leakage controls (verified in the pipeline, not assumed)

| Control | How it is enforced | Recorded evidence |
|---|---|---|
| Identifiers and labels are never features | `check_no_forbidden_features` fails the build if `udi`, `product_id`, the target or the failure-mode flags appear among the features | passes in the processed AI4I metadata |
| Splits are disjoint | `check_disjoint` on row ids (AI4I); engine-level split (C-MAPSS: every cycle of an engine is in exactly one split) | `split_disjoint` passes; FD001 80 train / 20 validation engines, FD002 208/52, FD003 80/20, FD004 199/50 |
| No duplicate inputs across splits | `cross_split_duplicate_inputs` | "no validation/test row repeats the inputs of a training row" |
| Preprocessing fitted on training data only | z-score scaling (AI4I) and per-operating-condition normalisation (C-MAPSS) are fitted on the training split / training engines and applied unchanged elsewhere | recorded in each dataset's `scaling` metadata |
| Test data never guides choices | model family, imbalance strategy and decision threshold are chosen on validation; test metrics are reported once | FD003: XGBoost scored 14.33 test RMSE vs the selected LSTM's 14.37, but the LSTM was chosen on validation (11.66 vs 11.88) and is served |
| C-MAPSS official test set | the published test trajectories are only used for final evaluation and the acceptance gate, never for training or retraining | replayed engines in production come from the training files and are flagged as in-training data in performance monitoring |
| Causal features | rolling and trend features of C-MAPSS use only past cycles of the same engine | see FEATURES.md |

## 3. Evaluation methodology

* **Classification**: the failure class is rare, so accuracy is not used for
  selection (the majority-class baseline is already 96.60 %). The primary
  metric is **PR-AUC**; precision, recall, F1, ROC-AUC and the Brier score are
  reported at a decision threshold tuned on validation (F-beta). The confusion
  matrix is stored with every bundle.
* **RUL**: RMSE (selection), MAE, R², the NASA PHM08 asymmetric score
  (late predictions cost more) and RMSE on engines with true RUL ≤ 30 cycles.
  Scored at the last observed cycle of each official test engine against the
  published true RUL, capped at 125 cycles like the training target.
* **Anomaly detection**: no labels exist for "anomalous", so the detector is
  evaluated by how well its score separates later failures (AUROC, failure-rate
  enrichment among flagged observations).

## 4. Results of the production models

### Failure classification (bundle `a68f9aa2a4f1`, dataset `2a9f192b0abc`, test n = 1,500, 51 failures)

| Model (imbalance strategy) | Val PR-AUC | Test PR-AUC | Test ROC-AUC | Precision | Recall | F1 | Threshold |
|---|---|---|---|---|---|---|---|
| Logistic regression (class weighted) | 0.4727 | 0.5938 | 0.9574 | 0.4366 | 0.6078 | 0.5082 | 0.875 |
| **Random forest (class weighted), selected** | **0.9226** | **0.8577** | 0.9708 | **0.9268** | **0.7451** | **0.8261** | 0.510 |
| XGBoost (class weighted) | 0.9125 | 0.8333 | 0.9736 | 0.8043 | 0.7255 | 0.7629 | 0.851 |

Selected model on test: 38 of 51 failures caught, 3 false alarms among 1,449
healthy observations (accuracy 0.9893 vs 0.9660 baseline, Brier 0.0108). Of
the 13 missed failures, 10 are tool-wear failures, 2 heat-dissipation and 1
power failure (re-scored from the test split).

### Anomaly detection (same bundle, test split)

AUROC against failure labels 0.8566; 5.5 % of observations flagged; failure
rate among flagged observations 6.38 times the rate among the rest. The
detector flags unusual operating states; 33 of 51 test failures happened
inside the normal operating envelope (mostly gradual wear), which is why
anomaly detection complements but does not replace the classifier.

### Remaining useful life (official test engines, last cycle, truth capped at 125)

| Subset | Bundle | Served family | Test RMSE (cycles) | Test MAE | R² | PHM08 score | Engines | RMSE of the other families |
|---|---|---|---|---|---|---|---|---|
| FD001 | `89b9ebbc221d` | LSTM | 14.63 | 10.84 | 0.867 | 404 | 100 | RF 16.25, XGBoost 15.86 |
| FD002 | `9c0707cb55bb` | XGBoost | 15.13 | 10.96 | 0.876 | 1190 | 259 | RF 15.39, LSTM 15.66 |
| FD003 | `96c305120006` | LSTM | 14.37 | 10.83 | 0.865 | 313 | 100 | RF 15.43, XGBoost 14.33 |
| FD004 | `b90fcf994daf` | LSTM | 15.33 | 11.05 | 0.873 | 1359 | 248 | RF 17.04, XGBoost 16.36 |

The LSTMs were trained on the CPU (each bundle records the device; the GPU
was not usable when they were trained).

## 5. Serving uses the training preprocessing

Every bundle contains the preprocessor fitted at training time and the exact
feature list. Inference loads both (after verifying every file's SHA-256) and
applies the same transformation to raw sensor input; a feature mismatch raises
an error instead of predicting. The acceptance gate scores candidates through
this same serving code path, so evaluated and served behaviour are identical.

## 6. Uncertainty and how results are reported

* Point predictions only: the models do not output calibrated intervals. The
  failure probability is the classifier's score (Brier 0.0108 on test shows it
  is reasonably calibrated on this dataset, not that it is on real machines).
* RUL is an estimate in cycles with an RMSE of roughly 14-15 cycles on the
  benchmark. The automation never treats it as a failure date (see
  AUTOMATION.md), and the API warns when inputs lie outside the training range.
* Explanations (SHAP, permutation importance) describe model associations,
  not physical causes; every explanation carries that disclaimer.
* Test sets are small in the rare class (51 AI4I failures), so single-digit
  differences in caught failures move recall by about 2 percentage points.

## 7. Reproducibility

* Every processed dataset and bundle is content-versioned: the version is a
  hash of the raw-file checksums, the configuration and the pipeline version.
  The same inputs always give the same version.
* Seeds are fixed for splits, models and oversampling. BLAS is limited to one
  thread while the classifiers train, so the result does not depend on the
  thread count other libraries set in the process. A test trains twice from
  the same raw files and requires identical versions and metrics.
* MLflow records parameters, metrics, per-epoch LSTM history, artifacts, the
  git commit and library versions for every bundle.

## 8. Drift monitoring and model updates

* **Drift** compares recent production inputs with the training split of the
  production model's dataset: Population Stability Index over training
  quantile bins plus a two-sample Kolmogorov-Smirnov test that only counts with
  an effect size (statistic ≥ 0.1 / 0.2). Thresholds are configurable. Drift
  is reported as a change of inputs, never as lower accuracy.
* **Performance** is measured only where ground truth exists (recorded
  outcomes; true RUL of replayed run-to-failure engines). Below a minimum
  number of labels the API answers "insufficient ground truth". RUL errors on
  engines the model trained on are kept apart from held-out engines.
* **Retraining** never labels unlabelled readings. New training data are
  observations with a recorded outcome that pass validation (physical ranges,
  no duplicates of training data, no conflicting labels, enough of each
  class); simulated labels are excluded unless explicitly allowed and marked.
  Original rows keep their split when new rows are added, so candidate and
  production can be compared on rows neither trained on.
* **Promotion** requires a stored, recent, passing evaluation of that exact
  bundle (by checksum) against the current production model. Rollback only
  returns to earlier production versions, whose bundles are protected from
  being overwritten. Nothing is promoted automatically unless configured, and
  only after passing.

## 9. Limitations

* Synthetic and simulated data only; no real plant data has been used.
* The simulated CNC machines in the live system are a separate generator
  modelled on AI4I's variables. A model trained on AI4I is applied to them, and
  drift reports on simulated streams describe the simulator, not a plant.
* Vibration and pressure are only produced by the simulator; no trained model
  uses them (they are monitored against a production baseline only).
* RUL models cover the four C-MAPSS operating regimes; engines outside them
  are extrapolations.
* No real ground truth flows back in the live system unless people record
  outcomes; the demonstrated performance monitoring uses replay truth and
  recorded test outcomes.
