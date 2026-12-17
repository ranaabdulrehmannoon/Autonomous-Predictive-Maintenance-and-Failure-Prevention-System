# Features and Preprocessing

This document records the preprocessing and feature engineering decisions implemented in the data pipelines (`predmaint.preprocessing`, `predmaint.features`, and `predmaint.pipelines`), along with the empirical evidence from exploratory data analysis (`predmaint.eda`).

All statistics reported below are measured directly from the downloaded datasets on disk.

---

## Core Design Principles

1. **No target or future leakage.**
   - Every fitted step (`CorrelationFilter`, `StandardScaler`, `OperatingConditionEncoder`, `select_informative_columns`, `ConditionScaler`) is fitted on the **training split only** and applied unchanged to validation and test splits.
   - Known leakage columns (`udi`, `product_id`, `machine_failure`, `twf`, `hdf`, `pwf`, `osf`, `rnf` in AI4I; `unit_number`, `time_cycles`, `operating_condition`, `rul`, `rul_target`, `is_last_cycle` in C-MAPSS) are structurally excluded from feature matrices and verified by automated quality checks (`check_no_forbidden_features`).
   - All C-MAPSS temporal features (rolling mean, rolling standard deviation, least-squares slope, and sliding windows) are strictly **causal** and computed **per engine**.
2. **Engine-level splitting for time series.**
   - In C-MAPSS, consecutive cycles and overlapping sliding windows from the same engine are strongly correlated. Train/validation splits are performed on unique `unit_number` IDs before any fitting, scaling, or windowing (`split_units`).
3. **Outliers are analysed and preserved, never blindly deleted.**
   - In predictive maintenance, extreme operating readings are often the physical cause or symptom of failure. Removing them would erase the exact failure regime models need to detect.
4. **Content-addressed versioned artifacts.**
   - Every processed dataset is written atomically under `datasets/processed/<dataset>/[<subset>/]<version>/`, where `<version>` is a 12-character SHA-256 digest of the pipeline version, configuration parameters, and raw file SHA-256 checksums.

---

## AI4I 2020 Predictive Maintenance Pipeline

### 1. Column Renaming and Typing

`predmaint.data.loaders.load_ai4i` renames the published header to clean `snake_case` names:

| Published Column | Pipeline Column | Dtype | Role |
|---|---|---|---|
| `UDI` | `udi` | `int64` | Row identifier (kept for tracking, excluded from features) |
| `Product ID` | `product_id` | `string` | Product identifier (excluded from features) |
| `Type` | `type` | `Categorical(L < M < H)` | Product quality variant |
| `Air temperature [K]` | `air_temperature_k` | `float64` | Raw sensor feature |
| `Process temperature [K]` | `process_temperature_k` | `float64` | Raw sensor feature |
| `Rotational speed [rpm]` | `rotational_speed_rpm` | `float64` | Raw sensor feature |
| `Torque [Nm]` | `torque_nm` | `float64` | Raw sensor feature |
| `Tool wear [min]` | `tool_wear_min` | `float64` | Raw sensor feature |
| `Machine failure` | `machine_failure` | `int64` | Binary target (`0` or `1`) |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | `twf`, `hdf`, `pwf`, `osf`, `rnf` | `int64` | Auxiliary failure-mode labels (`label_<mode>` in output; never features) |

### 2. Engineered Features

`predmaint.features.ai4i.engineer_features` computes seven physically motivated features from the five raw sensors:

| Feature | Formula | Physical Rationale | Single-Feature AUC |
|---|---|---|---:|
| `temperature_difference_k` | `process_temperature_k - air_temperature_k` | Thermal gradient between process and ambient air; small differences reduce heat transfer and drive heat-dissipation failures (`HDF`). | 0.662 |
| `mechanical_power_w` | `torque_nm * rotational_speed_rpm * 2 * pi / 60` | Shaft mechanical power in watts ($\tau \cdot \omega$). Power failures (`PWF`) occur below 3.5 kW or above 9.0 kW, which neither torque nor speed captures alone. | 0.772 |
| `tool_strain_min_nm` | `tool_wear_min * torque_nm` | Cumulative wear-load interaction. High torque on a worn tool causes overstrain failures (`OSF`). | 0.737 |
| `heat_dissipation_index` | `temperature_difference_k * rotational_speed_rpm` | Cooling capacity proxy combining thermal gradient and rotational airflow. | 0.729 |
| `torque_per_krpm` | `torque_nm / (rotational_speed_rpm / 1000)` | Load-to-speed ratio separating slow heavy cuts from fast light cuts. | 0.830 |
| `tool_wear_squared` | `tool_wear_min ** 2` | Captures late-life acceleration in tool wear risk (failure rate jumps above 200 min). | 0.664 |
| `tool_wear_log1p` | `log(1 + tool_wear_min)` | Compresses long run-in wear while distinguishing brand-new tools (`0 min`) from early wear. | 0.662 |

### 3. Product Quality Type (`type`)

EDA tested whether product quality (`L`, `M`, `H`) is independent of `machine_failure`:
- Failure rates: **L = 3.92%** (235 / 6,000), **M = 2.77%** (83 / 2,997), **H = 2.09%** (21 / 1,003).
- Contingency table test: $\chi^2 = 13.752$, $\text{dof} = 2$, $p = 0.00103$.
- Because product quality has a statistically significant relationship with failure (especially overstrain thresholds), `Ai4iPreprocessor` one-hot encodes `type` into `type_L`, `type_M`, and `type_H` (`include_type=True` by default, configurable via `Ai4iConfig`).

### 4. Feature Selection and Scaling

- `CorrelationFilter(threshold=0.98)` is fitted on the training split with raw sensors ordered before engineered features so raw measurements are preferred when two columns are near-duplicates.
- On the default training split (`seed=42`), `torque_per_krpm` has $|r| = 0.993$ with `torque_nm` and is dropped, while `mechanical_power_w` ($|r| = 0.979$ with `torque_nm`) and `tool_wear_squared` ($|r| = 0.966$ with `tool_wear_min`) are retained.
- The 11 kept numeric features are standardised (zero mean, unit variance) using `StandardScaler` fitted on the training split, followed by the 3 one-hot type columns (**14 features total**).

### 5. Outlier Policy

Using Tukey fences ($1.5 \times \text{IQR}$) per sensor:
- **459 rows** (4.59% of the dataset) fall outside the fences on at least one sensor (`rotational_speed_rpm` has 418 outliers; `torque_nm` has 69).
- The failure rate among flagged rows is **15.69%**, compared with **2.80%** for inlier rows (for `torque_nm` outliers alone, the failure rate is **89.86%**).
- Dropping Tukey outliers would discard **21.24% of all machine failures** (72 of 339). All rows are therefore retained and the outlier summary is recorded in `metadata.json`.

### 6. Stratified Splits

`stratified_three_way_split` splits the 10,000 rows into **70% train (7,000) / 15% val (1,500) / 15% test (1,500)** stratified jointly on `machine_failure x type`, preserving both the ~3.4% failure rate and the L/M/H product mix across all splits.

---

## NASA C-MAPSS Turbofan Degradation Pipeline

### 1. RUL Target Construction and Clipping

- **Training / Validation (run-to-failure):** `run_to_failure_rul` computes $\text{RUL} = \max(\text{cycle}_u) - \text{cycle}_{u,t}$, counting down to `0` at the final cycle of each engine.
- **Test (truncated before failure):** `truncated_rul` aligns `RUL_FD00x.txt` by explicit `unit_number` index and computes $\text{RUL} = \text{RUL}_{\text{end},u} + \max(\text{cycle}_u) - \text{cycle}_{u,t}$, so the final observed cycle of every test engine equals its published ground-truth RUL.
- **Piecewise-linear clipping (`clip_rul`):** By default `rul_clip = 125` cycles (`rul_target`). EDA shows sensor trajectories remain flat during healthy early life and begin drifting roughly 100–150 cycles before failure. Both unclipped `rul` and clipped `rul_target` are stored in the processed Parquet tables.

### 2. Operating-Condition Clustering and Per-Condition Normalisation

- `OperatingConditionEncoder` rounds `(op_setting_1, op_setting_2, op_setting_3)` to `(0, 2, 0)` decimal places, recovering the exact discrete flight regimes:
  - **1 regime** in `FD001` and `FD003`: `(0.0, 0.0, 100.0)`
  - **6 regimes** in `FD002` and `FD004`: `(0, 0, 100)`, `(10, 0.25, 100)`, `(20, 0.70, 100)`, `(25, 0.62, 60)`, `(35, 0.84, 100)`, `(42, 0.84, 100)`
- `select_informative_columns` inspects each sensor within each operating condition on the training engines and drops sensors with fewer than 3 distinct values:
  - `FD001` keeps **14 sensors** (drops `s1, s5, s6, s10, s16, s18, s19`).
  - `FD002` keeps **15 sensors** (drops `s1, s5, s10, s16, s18, s19`; `s6` varies across conditions).
  - `FD003` and `FD004` keep **16 sensors** (drop `s1, s5, s16, s18, s19`; `s10` becomes active under the second fault mode).
- `ConditionScaler` standardises each kept sensor using the mean and standard deviation of its operating condition learned from the training engines. In multi-condition subsets (`FD002`, `FD004`), raw sensor jumps across flight regimes are orders of magnitude larger than wear drift; per-condition z-scoring removes regime jumps and exposes the degradation trajectory.

### 3. Causal Time-Series Features (Tabular View)

For each kept condition-normalised sensor, `CmapssPreprocessor` computes per-engine trailing features:
- **Rolling means and standard deviations (`rolling_features`):** trailing windows of **5** and **20** cycles (`<sensor>_mean_5`, `<sensor>_std_5`, `<sensor>_mean_20`, `<sensor>_std_20`), using `min_periods=1` and population std (`ddof=0`, so cycle 1 has std `0.0`).
- **Closed-form linear trend (`trend_features`):** exact ordinary least-squares slope over the trailing **20** cycles (`<sensor>_slope_20`), computed vectorially from rolling sums of $x$ and $t \cdot x$ without per-row Python fitting loops.
- **Operating-condition indicators (`condition_indicators`):** one-hot columns `condition_0` … `condition_5` added for multi-condition subsets (`FD002`, `FD004`).

Total tabular features per subset:
- **FD001:** $14 \times 6 = 84$ features
- **FD002:** $15 \times 6 + 6 = 96$ features
- **FD003:** $16 \times 6 = 96$ features
- **FD004:** $16 \times 6 + 6 = 102$ features

### 4. Sliding-Window Sequence Generation (Sequence View)

`predmaint.features.sequences.make_windows` builds 3D tensors `(n_windows, window, n_features)` in `float32` (`window = 30` cycles by default) over the condition-normalised sensors (plus condition indicators in `FD002`/`FD004`):
- **Training and validation (`mode="all"`):** stride-1 sliding windows within each engine, yielding one window per cycle once the engine reaches 30 cycles.
- **Test (`mode="last"`):** one window per test engine ending at its final observed cycle (the evaluation point where ground-truth RUL is defined).
- **Short-engine left-padding (`pad_short=True`):** In `FD002` (6 test engines, shortest 21 cycles) and `FD004` (11 test engines, shortest 19 cycles), engines with fewer than 30 cycles are left-padded by repeating their first cycle, and the true unpadded cycle count is recorded in the companion `length` array.

---

## CLI Usage

```bash
# Generate EDA plots and JSON/Markdown summaries under reports/eda/
uv run predmaint-pipeline eda

# Build all processed datasets (idempotent; skips versions already on disk)
uv run predmaint-pipeline prepare

# Force a clean rebuild of all processed datasets
uv run predmaint-pipeline prepare --force

# Inspect built dataset versions and verify file SHA-256 checksums
uv run predmaint-pipeline status
```
