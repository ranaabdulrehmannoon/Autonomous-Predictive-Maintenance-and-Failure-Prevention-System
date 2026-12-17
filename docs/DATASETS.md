# Datasets

This project uses three public datasets. This document records where each one
comes from, the terms it is published under, what it contains, and how it is
intended to be used here.

All figures in the "Observed contents" sections were measured from the files
downloaded on **2026-11-10** by `predmaint-data`, not copied from the
publishers' descriptions. Where the two disagree, that is called out.

## Summary

| | AI4I 2020 | NASA C-MAPSS | FEMTO-ST PRONOSTIA |
|---|---|---|---|
| Registry key | `ai4i` | `nasa_cmapss` | `femto_st` |
| Required | Yes | Yes | No (optional extension) |
| Kind of data | **Synthetic** | **Simulated** | **Real measurements** (lab rig) |
| Task | Failure classification | Remaining useful life (RUL) | Bearing RUL |
| Shape | 10,000 rows × 14 columns | 265,256 rows × 26 columns, 4 subsets | 43,592 CSV files, 28 bearing recordings |
| Download | 522,170 bytes | 12,429,152 bytes | 1,157,035,288 bytes |
| Extracted | 522,048 bytes, 1 file | 45,349,906 bytes, 14 files | 3.18 GB (2.96 GiB), 43,592 files |
| License | CC BY 4.0 | None stated (NASA public data) | None stated |

### What kind of data this is

None of these datasets is field data from machines in production.

- **AI4I is synthetic.** It was generated from rules and random processes
  designed to resemble industrial data. Its failure labels follow known
  formulas, so high model accuracy on it shows a model can recover those
  rules, not that it would work on a real machine.
- **C-MAPSS is simulated.** It comes from a physics-based engine simulator with
  added sensor noise.
- **FEMTO is real.** It was measured on a physical test rig, but under
  accelerated laboratory conditions, with 17 bearings in total.

Anything the system later reports about these datasets should carry the same
distinction.

## Acquiring the datasets

```bash
uv run predmaint-data download              # ai4i and nasa_cmapss
uv run predmaint-data download femto_st     # optional; needs about 5 GB free
uv run predmaint-data verify                # check everything that is downloaded
uv run predmaint-data inventory             # write datasets/INVENTORY.md and inventory.json
```

What `download` guarantees:

- **Idempotent.** A dataset that already verifies is left untouched and nothing
  is fetched.
- **Resumable.** An interrupted download continues from the partial file using
  an HTTP `Range` request.
- **Verified.** The archive must match a SHA-256 pinned in
  `ml/src/predmaint/data/registry.py`; extracted files are checked too.
- **Self-repairing.** Missing or modified files are restored from the kept
  archive without downloading again.

### Layout on disk

```
datasets/raw/<key>/
├── archive/       the download exactly as published
├── extracted/     the original files (read-only; never edit these)
└── MANIFEST.json  source URL, license, UTC download time, checksums
```

Everything under `datasets/raw/` and `datasets/processed/` is git-ignored.
Derived data goes in `datasets/processed/`; the raw files are never modified.

---

## AI4I 2020 Predictive Maintenance Dataset

| | |
|---|---|
| Dataset page | https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset |
| Download URL | https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip |
| Publisher | UCI Machine Learning Repository |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| DOI | https://doi.org/10.24432/C5HS5C |
| Archive SHA-256 | `f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252` |
| Location | `datasets/raw/ai4i/extracted/ai4i2020.csv` |

**License terms.** Sharing and adaptation are allowed for any purpose, including
commercially, provided the dataset is credited. No registration is needed.

**Citation.** AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI
Machine Learning Repository. https://doi.org/10.24432/C5HS5C

### Description

Each row is one observation of a milling process for a product of a given
quality variant. The file is a UTF-8 CSV with a byte-order mark and CRLF line
endings.

### Columns

| Column | Role | Notes |
|---|---|---|
| `UDI` | Identifier | Row number 1 to 10,000. Not a feature. |
| `Product ID` | Identifier | Unique per row; begins with the `Type` letter. Not a feature. |
| `Type` | Categorical feature | Product quality: `L` (low), `M` (medium), `H` (high) |
| `Air temperature [K]` | Sensor feature | |
| `Process temperature [K]` | Sensor feature | |
| `Rotational speed [rpm]` | Sensor feature | |
| `Torque [Nm]` | Sensor feature | |
| `Tool wear [min]` | Sensor feature | |
| `Machine failure` | **Primary target** | 1 if the machine failed |
| `TWF` | Failure-mode label | Tool wear failure |
| `HDF` | Failure-mode label | Heat dissipation failure |
| `PWF` | Failure-mode label | Power failure |
| `OSF` | Failure-mode label | Overstrain failure |
| `RNF` | Failure-mode label | Random failure |

These roles are defined once in `predmaint.data.schemas` (`AI4I_SENSOR_FEATURES`,
`AI4I_TARGET`, `AI4I_FAILURE_MODES`, and so on).

### Observed contents

| Measure | Value |
|---|---:|
| Rows | 10,000 |
| Machine failures | 339 (3.39%) |
| TWF / HDF / PWF / OSF / RNF | 46 / 115 / 95 / 98 / 19 |
| Type L / M / H | 6,000 / 2,997 / 1,003 |
| Rows with more than one failure mode | 24 |

### Things to know before modelling

- **Severe class imbalance.** Only 3.39% of rows are failures. Accuracy is a
  misleading metric here: predicting "no failure" every time scores 96.6%.
- **Label leakage.** The five failure-mode columns are components of the target.
  They must not be used as features when predicting `Machine failure`.
- **The target and the modes are not perfectly consistent.** 9 rows have
  `Machine failure = 1` with no failure mode set, and 18 rows have `RNF = 1`
  with `Machine failure = 0`.
- **Rows are independent snapshots,** not a time series per machine. There is no
  machine identifier or timestamp.

### Intended use

Binary failure classification and multi-label failure-mode classification from
a single sensor snapshot. It is the fast, tabular baseline for the system.

---

## NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set

| | |
|---|---|
| Dataset page | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ |
| Download URL | https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip |
| Publisher | NASA Ames Prognostics Center of Excellence (PCoE) |
| License | No license file is included |
| Archive SHA-256 | `c9c5dec12a945a82e8bb4446589d7fb3cc057b5e5d81fa1a12e25ee9912ad3b2` |
| Location | `datasets/raw/nasa_cmapss/extracted/` |

**License terms.** The archive contains no license. NASA PCoE publishes it for
public use without registration and asks that publications cite the paper
below. Review NASA's terms before redistributing the data commercially.

**Citation.** A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation
Modeling for Aircraft Engine Run-to-Failure Simulation", Proceedings of the 1st
International Conference on Prognostics and Health Management (PHM08), Denver
CO, October 2008.

**Source verification.** The download URL is the one linked from the NASA PCoE
repository page. The older `data.nasa.gov/docs/legacy/CMAPSSData.zip` address
returned HTTP 403 on 2026-11-10. The archive's MD5 matched the ETag reported by
the server.

**Packaging.** The download is a ZIP containing `CMAPSSData.zip`, which contains
the data. The tool unwraps both levels.

### Files

Each subset has a training file, a test file, and a file of true RUL values.

| Subset | Train file | Test file | RUL target file | Operating conditions | Fault modes |
|---|---|---|---|---:|---:|
| FD001 | `train_FD001.txt` | `test_FD001.txt` | `RUL_FD001.txt` | 1 | 1 (HPC) |
| FD002 | `train_FD002.txt` | `test_FD002.txt` | `RUL_FD002.txt` | 6 | 1 (HPC) |
| FD003 | `train_FD003.txt` | `test_FD003.txt` | `RUL_FD003.txt` | 1 | 2 (HPC, fan) |
| FD004 | `train_FD004.txt` | `test_FD004.txt` | `RUL_FD004.txt` | 6 | 2 (HPC, fan) |

HPC is the high-pressure compressor. The archive also contains `readme.txt` and
`Damage Propagation Modeling.pdf`.

### Columns

The train and test files have no header row. Each line is 26
whitespace-separated numbers, one line per engine per operating cycle.

| Position | Name used in this project | Meaning |
|---:|---|---|
| 1 | `unit_number` | Engine identifier, 1 to N within a file |
| 2 | `time_cycles` | Operating cycle, starting at 1 for each engine |
| 3 to 5 | `op_setting_1` to `op_setting_3` | Operational settings |
| 6 to 26 | `sensor_1` to `sensor_21` | Sensor measurements |

Each `RUL_FDxxx.txt` file has one integer per line: the true remaining useful
life, in cycles, of the corresponding test engine at its last observed cycle.

### The target

**RUL is not a column in the training files.** Training engines run until
failure, so for a training row:

```
RUL = (last cycle of that engine) - (current cycle)
```

Test engines stop at some point before failure. The `RUL_FDxxx.txt` value is the
ground truth for each test engine's final row only.

### Observed contents

| Subset | Train rows | Train engines | Test rows | Test engines | RUL values |
|---|---:|---:|---:|---:|---:|
| FD001 | 20,631 | 100 | 13,096 | 100 | 100 |
| FD002 | 53,759 | 260 | 33,991 | 259 | 259 |
| FD003 | 24,720 | 100 | 16,596 | 100 | 100 |
| FD004 | 61,249 | 249 | 41,214 | 248 | 248 |

Verification also confirms that in every file the engines are numbered 1 to N
without gaps and that each engine's cycles count 1, 2, 3 and so on.

### Things to know before modelling

- **The bundled readme has two errors.** It lists the FD004 train and test
  engine counts the wrong way round (it says 248 and 249; the files contain 249
  and 248), and its column list ends at "sensor measurement 26" although there
  are 21 sensors. This project uses the counts measured from the files.
- **Split by engine, never by row.** Rows from one engine are strongly
  correlated. A random row split leaks the future of an engine into training.
- **FD002 and FD004 have six operating conditions.** Sensor values shift with
  the operating condition, so they need per-condition normalisation.
- **Some sensors are constant** in the single-condition subsets and carry no
  information there.

### Intended use

Remaining-useful-life regression from multivariate sensor time series, and
health-state modelling. It is the main time-series dataset for the system.

---

## FEMTO-ST PRONOSTIA Bearing Dataset (optional)

| | |
|---|---|
| Dataset page | https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/ |
| Download URL | https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip |
| Origin | FEMTO-ST Institute, Besançon, France; IEEE PHM 2012 Prognostic Challenge |
| License | No license file is included |
| Archive SHA-256 | `e21bb22bd8d54fd18ebe98b4b4e094c0c40469bda19811a2a642d5cc84ebd81f` |
| Location | `datasets/raw/femto_st/extracted/` |

**Why it is optional.** It is 1.1 GB to download and 3.18 GB extracted,
roughly 70 times larger than the other two datasets combined. The required
datasets cover the core system; this one adds real vibration data.
`predmaint-data download` skips it unless it is named explicitly.

**Access.** No registration was needed. The copy used is the one mirrored by the
NASA PCoE data repository.

**License terms.** The archive contains no license. The data was released by the
FEMTO-ST Institute for a public research challenge and is conventionally used
for research and education with citation. Confirm with FEMTO-ST before any
commercial use.

**Citation.** P. Nectoux, R. Gouriveau, K. Medjaher, E. Ramasso, B. Morello,
N. Zerhouni, and C. Varnier, "PRONOSTIA: An Experimental Platform for Bearings
Accelerated Life Test", IEEE International Conference on Prognostics and Health
Management, Denver CO, 2012.

**Packaging.** The data is three ZIP levels deep: the download contains
`FEMTOBearingDataSet.zip`, which contains `Test_set.zip`, `Training_set.zip`,
and `Validation_Set.zip`. `Test_set.zip` additionally embeds copies of the other
two archives. Those copies are byte-identical to the originals (same CRC-32 and
size), so the tool skips them rather than extracting the same data twice.

### Structure

```
extracted/
├── Learning_set/    6 bearings, run to failure (training)
├── Test_set/        11 bearings, recordings truncated before failure
└── Full_Test_Set/   the same 11 bearings, recorded to failure
```

Bearing directories are named `Bearing<condition>_<number>`.

| Condition | Shaft speed | Radial load |
|---:|---:|---:|
| 1 | 1,800 rpm | 4,000 N |
| 2 | 1,650 rpm | 4,200 N |
| 3 | 1,500 rpm | 5,000 N |

### Files

Files have no header row.

| File pattern | Columns | Sampling |
|---|---|---|
| `acc_NNNNN.csv` | hour, minute, second, microsecond, horizontal acceleration (g), vertical acceleration (g) | 25.6 kHz for 0.1 s (2,560 rows), one file every 10 s |
| `temp_NNNNN.csv` | hour, minute, second, tenth of a second, temperature (°C) | 10 Hz |

### Observed contents

| Set | Bearings | Vibration files | Temperature files | Total files |
|---|---:|---:|---:|---:|
| `Learning_set` | 6 | 7,534 | 850 | 8,384 |
| `Test_set` | 11 | 13,959 | 1,726 | 15,685 |
| `Full_Test_Set` | 11 | 17,355 | 2,168 | 19,523 |
| **Total** | 28 recordings of 17 bearings | 38,848 | 4,744 | 43,592 |

The exact per-bearing counts are pinned in
`predmaint.data.schemas.FEMTO_RECORDINGS` and checked by verification.

### The target

RUL is not stored in a file. For a learning-set bearing, the last recording is
the failure point. For a test bearing, the true RUL at the end of its truncated
recording is:

```
RUL in seconds = (vibration files in Full_Test_Set - vibration files in Test_set) × 10
```

For example, `Bearing1_3` has 2,375 and 1,802 files, giving 5,730 seconds.

### Things to know before modelling

- **Mixed delimiters.** Most files use commas; some use semicolons. Parsers must
  accept both (`predmaint.data.schemas.FEMTO_DELIMITERS`).
- **Temperature is not available for every bearing.** Seven recordings have no
  temperature files.
- **Very few run-to-failure examples.** There are 17 bearings in total and
  degradation behaviour varies widely between them, so results on this dataset
  have high variance.
- **Do not train on `Full_Test_Set`.** It contains the test bearings' futures.

### Intended use

Optional extension: bearing RUL estimation and health-indicator construction
from raw high-frequency vibration, on physically measured degradation.

---

## Verification

`predmaint-data verify` checks, for each dataset:

1. The manifest exists and is readable.
2. Every expected file is present with the expected size.
3. Every file's SHA-256 matches (skipped with `--quick`).
4. The content is valid: column counts, row counts, numeric values, label
   domains, engine and cycle ordering, per-bearing file counts.
5. The kept archive, if present, matches its pinned checksum.

It exits non-zero if a required dataset is missing or anything is invalid.
An optional dataset that was never downloaded is not an error.

| Message | Meaning | Fix |
|---|---|---|
| `dataset has not been downloaded` | Nothing on disk | `predmaint-data download <key>` |
| `missing file: X` | An extracted file was deleted | `predmaint-data download <key>` |
| `checksum mismatch (file was modified): X` | A raw file was edited | `predmaint-data download <key>` |
| `corrupted archive: X` | The kept download is damaged | `predmaint-data download <key>` (re-downloads) |
| `unexpected file: X` (warning) | An extra file is in `extracted/` | Remove it, or ignore |
| `original archive is not kept locally` (warning) | The archive was deleted to save space | None needed |

## Manual download

Use this only if the tool cannot reach the network (for example behind a proxy
that blocks it). No dataset here requires registration.

1. Download the archive in a browser from the **Download URL** listed for the
   dataset above.
2. Save it, without unpacking it, under exactly this name:

   | Key | Save as |
   |---|---|
   | `ai4i` | `datasets/raw/ai4i/archive/ai4i+2020+predictive+maintenance+dataset.zip` |
   | `nasa_cmapss` | `datasets/raw/nasa_cmapss/archive/6. Turbofan Engine Degradation Simulation Data Set.zip` |
   | `femto_st` | `datasets/raw/femto_st/archive/10. FEMTO Bearing.zip` |

3. Run `uv run predmaint-data download <key>`. The tool finds the archive,
   checks its SHA-256, and extracts and verifies it without using the network.

A partially downloaded file can be continued the same way: save it with `.part`
appended to the name above and run the command; the tool requests only the
missing bytes.

## When an upstream file changes

If a publisher replaces a file, `download` fails with `SHA-256 mismatch` and
nothing is extracted. That is deliberate: the project should not silently start
using different data.

To adopt the new version on purpose: inspect what changed, update the `sha256`
and `size_bytes` values (and the per-file records) for that dataset in
`ml/src/predmaint/data/registry.py`, update this document, and re-run the tests.

## Adding a dataset

1. Add column and layout constants to `predmaint/data/schemas.py`.
2. Add a validator function to `predmaint/data/validators.py`.
3. Add a `DatasetSpec` to `predmaint/data/registry.py` with the source, license,
   and pinned checksums from a download you have verified.
4. Add `datasets/raw/<key>/.gitkeep`.
5. Document it here and add tests.
