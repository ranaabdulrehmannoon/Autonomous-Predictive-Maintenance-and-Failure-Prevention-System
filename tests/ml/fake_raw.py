"""Small synthetic stand-ins for the raw datasets, in the real file formats.

These let pipeline tests run in seconds and control exactly what is in the
data (engine lengths, constant sensors, operating regimes). They are test
fixtures only: generated numbers with no physical meaning, never used outside
the test suite.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from predmaint.data import schemas
from predmaint.data.integrity import ArchiveRecord, Manifest, scan_directory

CONDITIONS = [
    (0.0, 0.0, 100.0),
    (10.0, 0.25, 100.0),
    (20.0, 0.7, 100.0),
    (25.0, 0.62, 60.0),
    (35.0, 0.84, 100.0),
    (42.0, 0.84, 100.0),
]
CONSTANT_SENSORS = (1, 5, 10, 16, 18, 19)
"""1-based sensor numbers that carry no signal, as in the real FD001."""


def write_manifest(dataset_dir: Path, key: str) -> None:
    Manifest(
        dataset_key=key,
        dataset_name=f"fake {key}",
        data_origin="synthetic",
        source_url="https://example.test/fake.zip",
        landing_page="https://example.test",
        license="CC0",
        acquired_at=datetime(2026, 1, 1, tzinfo=UTC),
        tool_version="test",
        archive=ArchiveRecord(filename="fake.zip", size_bytes=1, sha256="0" * 64),
        files=scan_directory(dataset_dir / "extracted"),
    ).write(dataset_dir / "MANIFEST.json")


def write_ai4i(raw_dir: Path, *, rows: int = 900, seed: int = 0) -> Path:
    """Write an AI4I-format CSV whose failures follow simple rules of the inputs."""
    rng = np.random.default_rng(seed)
    kind = rng.choice(["L", "M", "H"], size=rows, p=[0.6, 0.3, 0.1])
    air = np.round(300 + rng.normal(0, 2, rows), 1)
    process = np.round(air + 10 + rng.normal(0, 1, rows), 1)
    speed = np.round(1500 + rng.gamma(2.0, 90.0, rows)).astype(int)
    torque = np.round(np.clip(60 - (speed - 1300) * 0.035 + rng.normal(0, 6, rows), 4, 77), 1)
    wear = rng.integers(0, 250, rows)
    power = torque * speed * 2 * np.pi / 60
    twf = (wear > 225).astype(int)
    hdf = ((process - air < 8.9) & (speed < 1560)).astype(int)
    pwf = ((power < 5200) | (power > 9300)).astype(int)
    osf = (wear * torque > 11500).astype(int)
    rnf = (rng.random(rows) < 0.004).astype(int)
    failure = ((twf + hdf + pwf + osf) > 0).astype(int)

    lines = [",".join(schemas.AI4I_COLUMNS)]
    for i in range(rows):
        lines.append(
            f"{i + 1},{kind[i]}{10000 + i},{kind[i]},{air[i]},{process[i]},{speed[i]},"
            f"{torque[i]},{wear[i]},{failure[i]},{twf[i]},{hdf[i]},{pwf[i]},{osf[i]},{rnf[i]}"
        )
    directory = raw_dir / "ai4i"
    path = directory / "extracted" / schemas.AI4I_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xef\xbb\xbf" + "\r\n".join(lines).encode() + b"\r\n")
    write_manifest(directory, "ai4i")
    return path


def _engine_rows(
    rng: np.random.Generator, unit: int, cycles: int, life: int, conditions: int
) -> list[str]:
    """Rows of one engine observed for ``cycles`` cycles of a ``life``-cycle life."""
    rows = []
    for cycle in range(1, cycles + 1):
        regime = CONDITIONS[rng.integers(conditions)]
        settings = (
            regime[0] + rng.normal(0, 0.002),
            regime[1] + rng.normal(0, 0.0002),
            regime[2],
        )
        wear = (cycle / life) ** 2
        sensors = []
        for number in range(1, 22):
            base = 100.0 * number + 3.0 * regime[0]  # level depends on the regime
            if number in CONSTANT_SENSORS:
                sensors.append(base)
            else:
                direction = 1 if number % 2 == 0 else -1
                sensors.append(base + direction * 8.0 * wear + rng.normal(0, 0.5))
        values = [f"{v:.4f}" for v in (*settings, *sensors)]
        rows.append(f"{unit} {cycle} " + " ".join(values) + "  ")
    return rows


def write_cmapss(
    raw_dir: Path,
    *,
    subsets: tuple[str, ...] = ("FD001",),
    train_engines: int = 12,
    test_engines: int = 6,
    seed: int = 0,
    shortest_test: int = 6,
) -> Path:
    """Write C-MAPSS-format train/test/RUL files for ``subsets``.

    FD002 and FD004 use six operating regimes, the others one. Test engines
    are cut off before failure; the first one is only ``shortest_test`` cycles
    long so that window padding is exercised.
    """
    rng = np.random.default_rng(seed)
    directory = raw_dir / "nasa_cmapss"
    extracted = directory / "extracted"
    extracted.mkdir(parents=True, exist_ok=True)
    for subset in subsets:
        conditions = 6 if subset in ("FD002", "FD004") else 1
        train: list[str] = []
        for unit in range(1, train_engines + 1):
            life = int(rng.integers(45, 80))
            train += _engine_rows(rng, unit, life, life, conditions)
        test: list[str] = []
        remaining: list[str] = []
        for unit in range(1, test_engines + 1):
            life = int(rng.integers(45, 80))
            seen = shortest_test if unit == 1 else int(rng.integers(20, life - 5))
            test += _engine_rows(rng, unit, seen, life, conditions)
            remaining.append(f"{life - seen} ")
        (extracted / f"train_{subset}.txt").write_text("\n".join(train) + "\n", encoding="ascii")
        (extracted / f"test_{subset}.txt").write_text("\n".join(test) + "\n", encoding="ascii")
        (extracted / f"RUL_{subset}.txt").write_text("\n".join(remaining) + "\n", encoding="ascii")
    write_manifest(directory, "nasa_cmapss")
    return extracted
