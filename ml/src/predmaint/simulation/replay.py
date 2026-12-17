"""Replay of recorded C-MAPSS engine trajectories as a stream.

The remaining-useful-life models were trained on the C-MAPSS turbofan
simulation, whose 21 sensor channels come from a detailed engine model. A
hand-written generator could not reproduce those channels faithfully, and
feeding the models invented values would make their output meaningless. So
engine streams are *replays* of trajectories from the published dataset,
labelled ``dataset_replay``. (C-MAPSS itself is simulated data.)
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

from predmaint.data import schemas
from predmaint.data.loaders import load_cmapss

DATA_ORIGIN = "dataset_replay"


class EngineReplay:
    """Yields the recorded cycles of one C-MAPSS engine, in order.

    Args:
        raw_dir: The ``datasets/raw`` directory.
        machine_id: Identifier of the simulated engine (its asset tag in the API).
        subset: C-MAPSS subset, ``FD001`` to ``FD004``.
        unit: Engine number within the file.
        split: ``train`` engines run to failure; ``test`` engines stop earlier.
    """

    def __init__(
        self,
        raw_dir: Path,
        machine_id: str,
        *,
        subset: str = "FD001",
        unit: int = 1,
        split: Literal["train", "test"] = "train",
    ) -> None:
        frame = load_cmapss(raw_dir, subset, split)
        rows = frame[frame[schemas.CMAPSS_UNIT] == unit]
        if rows.empty:
            available = int(frame[schemas.CMAPSS_UNIT].max())
            raise ValueError(f"{subset} {split} has no engine {unit} (engines 1 to {available})")
        self.machine_id = machine_id
        self.subset = subset
        self.unit = unit
        self.split = split
        self._rows = rows.reset_index(drop=True)
        self._position = 0

    @property
    def total_cycles(self) -> int:
        return len(self._rows)

    @property
    def step_count(self) -> int:
        return self._position

    def next(self) -> dict[str, Any]:
        """The next cycle as an ingestion message. Raises ``StopIteration`` at the end."""
        if self._position >= len(self._rows):
            raise StopIteration
        row = self._rows.iloc[self._position]
        self._position += 1
        cycle = int(row[schemas.CMAPSS_CYCLE])
        return {
            "type": "reading",
            "machine": self.machine_id,
            "seq": cycle,
            "source": DATA_ORIGIN,
            "cycle": {
                "cycle": cycle,
                **{name: float(row[name]) for name in schemas.CMAPSS_SETTING_COLUMNS},
                "sensors": {name: float(row[name]) for name in schemas.CMAPSS_SENSOR_COLUMNS},
            },
            "context": {
                "data_origin": DATA_ORIGIN,
                "replay": {
                    "dataset": "nasa_cmapss",
                    "subset": self.subset,
                    "split": self.split,
                    "unit": self.unit,
                    "total_cycles": len(self._rows),
                    # Known only because run-to-failure engines end at failure.
                    "true_rul": len(self._rows) - cycle if self.split == "train" else None,
                },
            },
        }

    def run(self, steps: int | None = None) -> Iterator[dict[str, Any]]:
        remaining = len(self._rows) - self._position
        for _ in range(remaining if steps is None else min(steps, remaining)):
            yield self.next()
