"""Column-level schemas of the raw datasets.

These constants are the single source of truth for which columns are
identifiers, features, and targets. Verification checks the raw files against
them, and later preprocessing code imports them instead of repeating strings.
"""

from __future__ import annotations

from dataclasses import dataclass

# --- AI4I 2020 ---------------------------------------------------------------

AI4I_FILENAME = "ai4i2020.csv"
AI4I_ROW_COUNT = 10_000

AI4I_ID_COLUMNS: tuple[str, ...] = ("UDI", "Product ID")
"""Row and product identifiers. They carry no physical signal and must not be
used as model features (``Product ID`` embeds the quality ``Type`` letter)."""

AI4I_CATEGORICAL_FEATURES: tuple[str, ...] = ("Type",)
AI4I_TYPE_VALUES: frozenset[str] = frozenset({"L", "M", "H"})
"""Product quality variant: Low, Medium, High."""

AI4I_SENSOR_FEATURES: tuple[str, ...] = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)

AI4I_TARGET: str = "Machine failure"
"""Binary label: 1 when the machine failed for any reason."""

AI4I_FAILURE_MODES: tuple[str, ...] = ("TWF", "HDF", "PWF", "OSF", "RNF")
"""Per-mode binary labels: tool wear, heat dissipation, power, overstrain and
random failure. They are components of the target, so using them as features
for predicting ``Machine failure`` would be label leakage."""

AI4I_COLUMNS: tuple[str, ...] = (
    *AI4I_ID_COLUMNS,
    *AI4I_CATEGORICAL_FEATURES,
    *AI4I_SENSOR_FEATURES,
    AI4I_TARGET,
    *AI4I_FAILURE_MODES,
)

# --- NASA C-MAPSS --------------------------------------------------------------

CMAPSS_INDEX_COLUMNS: tuple[str, ...] = ("unit_number", "time_cycles")
CMAPSS_SETTING_COLUMNS: tuple[str, ...] = tuple(f"op_setting_{i}" for i in range(1, 4))
CMAPSS_SENSOR_COLUMNS: tuple[str, ...] = tuple(f"sensor_{i}" for i in range(1, 22))
CMAPSS_COLUMNS: tuple[str, ...] = (
    *CMAPSS_INDEX_COLUMNS,
    *CMAPSS_SETTING_COLUMNS,
    *CMAPSS_SENSOR_COLUMNS,
)
"""The files have no header row; these names follow the dataset readme
(26 whitespace-separated columns: unit, cycle, 3 settings, 21 sensors)."""

CMAPSS_RUL_COLUMN = "RUL"
"""Remaining useful life in cycles. The ``RUL_*.txt`` files give the true RUL
at the last observed cycle of each test unit; for training units RUL is derived
as (last cycle of the unit) - (current cycle) because they run to failure."""


@dataclass(frozen=True)
class CmapssSubset:
    """One of the four C-MAPSS sub-datasets and the files that belong to it."""

    name: str
    train_units: int
    test_units: int
    operating_conditions: int
    fault_modes: int

    @property
    def train_file(self) -> str:
        return f"train_{self.name}.txt"

    @property
    def test_file(self) -> str:
        return f"test_{self.name}.txt"

    @property
    def rul_file(self) -> str:
        return f"RUL_{self.name}.txt"


# Unit counts are the values observed in the files. The bundled readme.txt
# swaps the FD004 train/test counts (it says 248/249; the data is 249/248).
CMAPSS_SUBSETS: tuple[CmapssSubset, ...] = (
    CmapssSubset("FD001", train_units=100, test_units=100, operating_conditions=1, fault_modes=1),
    CmapssSubset("FD002", train_units=260, test_units=259, operating_conditions=6, fault_modes=1),
    CmapssSubset("FD003", train_units=100, test_units=100, operating_conditions=1, fault_modes=2),
    CmapssSubset("FD004", train_units=249, test_units=248, operating_conditions=6, fault_modes=2),
)

# --- FEMTO-ST / PRONOSTIA ------------------------------------------------------

FEMTO_ACC_COLUMNS: tuple[str, ...] = (
    "hour",
    "minute",
    "second",
    "microsecond",
    "horizontal_acceleration_g",
    "vertical_acceleration_g",
)
"""Columns of every ``acc_*.csv`` file (no header row). Each file is one
0.1 s snapshot sampled at 25.6 kHz (2,560 rows), recorded every 10 s."""

FEMTO_ACC_ROWS_PER_FILE = 2_560
FEMTO_SAMPLING_RATE_HZ = 25_600
FEMTO_SECONDS_BETWEEN_RECORDINGS = 10

FEMTO_TEMP_COLUMNS: tuple[str, ...] = (
    "hour",
    "minute",
    "second",
    "decisecond",
    "temperature_celsius",
)
"""Columns of every ``temp_*.csv`` file (no header row), sampled at 10 Hz.
Not every bearing has temperature recordings."""

FEMTO_DELIMITERS: tuple[str, ...] = (",", ";")
"""The published files are inconsistent: most use commas, some semicolons."""

FEMTO_OPERATING_CONDITIONS: dict[int, tuple[int, int]] = {
    1: (1800, 4000),
    2: (1650, 4200),
    3: (1500, 5000),
}
"""Condition number (the first digit in ``Bearing<condition>_<n>``) mapped to
``(shaft speed in rpm, radial load in N)``."""

# Recording counts observed in the published archive, as
# {set directory: {bearing: (acc files, temp files)}}.
#   Learning_set   run-to-failure recordings for training.
#   Test_set       truncated recordings of the test bearings (challenge input).
#   Full_Test_Set  the same test bearings recorded to failure; the difference in
#                  length to Test_set gives each test bearing's true RUL.
FEMTO_RECORDINGS: dict[str, dict[str, tuple[int, int]]] = {
    "Learning_set": {
        "Bearing1_1": (2803, 466),
        "Bearing1_2": (871, 144),
        "Bearing2_1": (911, 151),
        "Bearing2_2": (797, 0),
        "Bearing3_1": (515, 89),
        "Bearing3_2": (1637, 0),
    },
    "Test_set": {
        "Bearing1_3": (1802, 0),
        "Bearing1_4": (1139, 188),
        "Bearing1_5": (2302, 383),
        "Bearing1_6": (2302, 383),
        "Bearing1_7": (1502, 250),
        "Bearing2_3": (1202, 0),
        "Bearing2_4": (612, 101),
        "Bearing2_5": (2002, 335),
        "Bearing2_6": (572, 0),
        "Bearing2_7": (172, 28),
        "Bearing3_3": (352, 58),
    },
    "Full_Test_Set": {
        "Bearing1_3": (2375, 0),
        "Bearing1_4": (1428, 237),
        "Bearing1_5": (2463, 410),
        "Bearing1_6": (2448, 408),
        "Bearing1_7": (2259, 376),
        "Bearing2_3": (1955, 0),
        "Bearing2_4": (751, 125),
        "Bearing2_5": (2311, 386),
        "Bearing2_6": (701, 116),
        "Bearing2_7": (230, 38),
        "Bearing3_3": (434, 72),
    },
}

# --- Analysis-friendly column names --------------------------------------------
#
# The raw AI4I header uses spaces, brackets and mixed case. Loaders rename the
# columns to the snake_case names below (units kept as suffixes), and every
# stage after loading uses only these names.

AI4I_RENAME: dict[str, str] = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}

AI4I_ID: tuple[str, ...] = ("udi", "product_id")
AI4I_TYPE = "type"
AI4I_TYPE_ORDER: tuple[str, ...] = ("L", "M", "H")
AI4I_SENSORS: tuple[str, ...] = (
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
)
AI4I_LABEL = "machine_failure"
AI4I_MODE_LABELS: tuple[str, ...] = ("twf", "hdf", "pwf", "osf", "rnf")
AI4I_MODE_NAMES: dict[str, str] = {
    "twf": "Tool wear",
    "hdf": "Heat dissipation",
    "pwf": "Power",
    "osf": "Overstrain",
    "rnf": "Random",
}

AI4I_LEAKAGE_COLUMNS: frozenset[str] = frozenset({*AI4I_ID, AI4I_LABEL, *AI4I_MODE_LABELS})
"""Columns that must never be model inputs when predicting ``machine_failure``:
the target itself, the failure-mode indicators that are components of it, and
the row/product identifiers."""

CMAPSS_UNIT = "unit_number"
CMAPSS_CYCLE = "time_cycles"
CMAPSS_CONDITION = "operating_condition"
CMAPSS_SUBSET_NAMES: tuple[str, ...] = tuple(subset.name for subset in CMAPSS_SUBSETS)
