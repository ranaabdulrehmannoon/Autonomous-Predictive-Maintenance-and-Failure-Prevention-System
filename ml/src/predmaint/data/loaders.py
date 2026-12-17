"""Typed loaders for the raw datasets.

Loaders are the only code that knows the raw file formats. They return pandas
DataFrames with stable snake_case column names and explicit dtypes, and they
never modify the files they read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from predmaint.data import schemas
from predmaint.data.errors import DatasetError

CmapssSplit = Literal["train", "test"]


class DataLoadError(DatasetError):
    """A raw file is missing or does not have the expected structure."""


def _require(path: Path) -> Path:
    if not path.is_file():
        raise DataLoadError(
            f"Raw file not found: {path}. Run `predmaint-data download` to fetch the datasets."
        )
    return path


def ai4i_path(raw_dir: Path) -> Path:
    return raw_dir / "ai4i" / "extracted" / schemas.AI4I_FILENAME


def cmapss_dir(raw_dir: Path) -> Path:
    return raw_dir / "nasa_cmapss" / "extracted"


def get_cmapss_subset(name: str) -> schemas.CmapssSubset:
    for subset in schemas.CMAPSS_SUBSETS:
        if subset.name == name:
            return subset
    known = ", ".join(schemas.CMAPSS_SUBSET_NAMES)
    raise DataLoadError(f"Unknown C-MAPSS subset {name!r}. Known subsets: {known}")


def load_ai4i(raw_dir: Path) -> pd.DataFrame:
    """Load AI4I 2020 with snake_case columns.

    Sensors are ``float64``, labels and ``udi`` are ``int64``, ``type`` is an
    ordered categorical (L < M < H), and ``product_id`` is a string.
    """
    path = _require(ai4i_path(raw_dir))
    # utf-8-sig: the published file starts with a byte-order mark.
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if tuple(frame.columns) != schemas.AI4I_COLUMNS:
        raise DataLoadError(f"{path.name}: unexpected columns {list(frame.columns)}")
    frame = frame.rename(columns=schemas.AI4I_RENAME)
    for column in schemas.AI4I_SENSORS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    for column in ("udi", schemas.AI4I_LABEL, *schemas.AI4I_MODE_LABELS):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("int64")
    frame["product_id"] = frame["product_id"].astype("string")
    frame[schemas.AI4I_TYPE] = pd.Categorical(
        frame[schemas.AI4I_TYPE], categories=list(schemas.AI4I_TYPE_ORDER), ordered=True
    )
    return frame


def load_cmapss(raw_dir: Path, subset: str, split: CmapssSplit) -> pd.DataFrame:
    """Load one C-MAPSS trajectory file.

    Returns one row per engine per cycle with the 26 columns named in
    ``schemas.CMAPSS_COLUMNS``; ``unit_number`` and ``time_cycles`` are
    ``int64``, everything else ``float64``. Rows keep the file order.
    """
    spec = get_cmapss_subset(subset)
    filename = spec.train_file if split == "train" else spec.test_file
    path = _require(cmapss_dir(raw_dir) / filename)
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(schemas.CMAPSS_COLUMNS):
        raise DataLoadError(
            f"{filename}: expected {len(schemas.CMAPSS_COLUMNS)} columns, found {frame.shape[1]}"
        )
    frame.columns = pd.Index(schemas.CMAPSS_COLUMNS)
    index_columns = list(schemas.CMAPSS_INDEX_COLUMNS)
    frame[index_columns] = frame[index_columns].astype("int64")
    value_columns = [c for c in schemas.CMAPSS_COLUMNS if c not in index_columns]
    frame[value_columns] = frame[value_columns].astype("float64")
    return frame


def load_cmapss_rul(raw_dir: Path, subset: str) -> pd.Series[int]:
    """Load the true RUL of each test engine at its last observed cycle.

    The file has one value per line and no engine column: line *n* belongs to
    test engine *n*. The returned series is indexed by ``unit_number``
    (starting at 1) so alignment is explicit rather than positional.
    """
    spec = get_cmapss_subset(subset)
    path = _require(cmapss_dir(raw_dir) / spec.rul_file)
    values = pd.read_csv(path, sep=r"\s+", header=None)
    if values.shape[1] != 1:
        raise DataLoadError(f"{spec.rul_file}: expected one value per line")
    series = values.iloc[:, 0].astype("int64")
    series.index = pd.RangeIndex(1, len(series) + 1, name=schemas.CMAPSS_UNIT)
    series.name = schemas.CMAPSS_RUL_COLUMN
    return series
