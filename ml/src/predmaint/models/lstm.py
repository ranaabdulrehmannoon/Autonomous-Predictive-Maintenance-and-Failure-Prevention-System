"""PyTorch LSTM degradation forecasting for NASA C-MAPSS sequences.

Architecture:
- Compact 2-layer LSTM (default 64 hidden units) sized for local hardware
  (4 GB laptop GPU or CPU).
- Length-aware sequence masking: engines shorter than ``sequence_window``
  cycles are left-padded by repeating their first cycle, and the model averages
  the final valid time steps cleanly while supporting variable-length histories.
- Device selection: auto-detects CUDA GPU (`nvidia-smi` / `torch.cuda.is_available()`),
  runs a live tensor sanity check on the GPU, and falls back to CPU with an
  explicit message if the GPU is unavailable or requested as ``device="cpu"``.
- Streams per-epoch training and validation metrics (`epoch`, `train_loss`,
  `train_rmse`, `val_loss`, `val_rmse`, `val_mae`, `lr`, `elapsed_s`) live to the
  terminal (`sys.stdout` with `flush=True`).
"""

from __future__ import annotations

import copy
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from predmaint.evaluation.metrics import evaluate_rul_regression
from predmaint.features.sequences import SequenceSet

DevicePreference = Literal["auto", "cuda", "cpu"]


class LstmConfig(BaseModel):
    """Configuration for the C-MAPSS LSTM degradation model."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int = 42
    hidden_size: int = Field(default=64, ge=8, le=256)
    num_layers: int = Field(default=2, ge=1, le=4)
    dropout: float = Field(default=0.2, ge=0.0, lt=0.8)
    learning_rate: float = Field(default=1.5e-3, gt=0.0, le=0.1)
    weight_decay: float = Field(default=1e-4, ge=0.0, le=0.1)
    batch_size: int = Field(default=128, ge=8, le=2048)
    epochs: int = Field(default=25, ge=1, le=200)
    patience: int = Field(default=6, ge=1, le=50)
    grad_clip: float = Field(default=1.0, gt=0.0)
    rul_clip: float | None = Field(default=125.0, gt=0.0)
    device: DevicePreference = "auto"


class RulLstmNetwork(nn.Module):
    """Compact recurrent network mapping `(batch, window, features)` to scalar RUL."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass.

        ``x`` has shape ``(batch, window, n_features)``. When ``lengths`` is
        provided for left-padded sequences, only the non-padded suffix of size
        ``length`` is pooled into the summary representation alongside the final
        hidden state.
        """
        out, _ = self.lstm(x)
        last_step = out[:, -1, :]
        if lengths is not None:
            window = x.shape[1]
            # Left-padded: valid steps are at indices [window - length, window - 1].
            step_idx = torch.arange(window, device=x.device).unsqueeze(0)
            start_idx = (window - lengths.clamp(min=1, max=window)).unsqueeze(1)
            mask = (step_idx >= start_idx).unsqueeze(-1).to(out.dtype)
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            representation = 0.5 * (last_step + pooled)
        else:
            representation = last_step
        pred: torch.Tensor = self.head(representation).squeeze(-1)
        return pred


def _disable_broken_cuda_hooks() -> None:
    """Prevent PyTorch's optimizer graph-capture check from re-invoking a failed CUDA init."""
    torch.cuda.is_available = lambda: False
    hook_attr = "_accelerator_graph_capture_health_check"
    if hasattr(torch.optim.Optimizer, hook_attr):
        setattr(torch.optim.Optimizer, hook_attr, lambda self: None)


def seed_everything(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        try:
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            _disable_broken_cuda_hooks()


def resolve_torch_device(preference: DevicePreference = "auto") -> tuple[torch.device, str]:
    """Select the execution device and verify that a tensor operation succeeds on it."""
    if preference == "cpu":
        _disable_broken_cuda_hooks()
        return torch.device("cpu"), "CPU (explicitly requested)"
    if torch.cuda.is_available():
        try:
            device = torch.device("cuda:0")
            probe = torch.tensor([1.0, 2.0], device=device)
            _ = float((probe * 2.0).sum().item())
            name = torch.cuda.get_device_name(0)
            mem_mib = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
            return device, f"CUDA GPU ({name}, {mem_mib} MiB)"
        except Exception as exc:
            _disable_broken_cuda_hooks()
            if preference == "cuda":
                raise RuntimeError(f"CUDA device probe failed: {exc}") from exc
            short_reason = str(exc).splitlines()[0]
            return torch.device("cpu"), f"CPU fallback (CUDA driver probe failed: {short_reason})"
    if preference == "cuda":
        raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False")
    return torch.device("cpu"), "CPU (CUDA not available)"


@dataclass
class FittedLstmModel:
    """Trained PyTorch LSTM wrapper supporting CPU/GPU inference and safe checkpointing."""

    network: RulLstmNetwork
    config: LstmConfig
    feature_columns: list[str]
    sequence_window: int
    device_used: str
    best_epoch: int
    best_val_rmse: float
    history: list[dict[str, float | int]]

    def predict_sequences(
        self,
        sequences: SequenceSet | np.ndarray,
        *,
        lengths: np.ndarray | None = None,
        device: str | torch.device = "cpu",
    ) -> np.ndarray:
        """Predict RUL for a ``SequenceSet`` or 3D array ``(n_windows, window, n_features)``."""
        len_arr: np.ndarray | None
        if isinstance(sequences, SequenceSet):
            x_arr = sequences.x
            len_arr = sequences.length
        else:
            x_arr = np.asarray(sequences, dtype=np.float32)
            len_arr = lengths
        if x_arr.ndim != 3 or x_arr.shape[2] != len(self.feature_columns):
            raise ValueError(
                f"Expected 3D sequence array with {len(self.feature_columns)} features, "
                f"got shape {x_arr.shape}"
            )
        if len(x_arr) == 0:
            return np.empty(0, dtype=np.float64)

        target_device = torch.device(device)
        self.network.to(target_device)
        self.network.eval()

        x_tensor = torch.from_numpy(np.ascontiguousarray(x_arr, dtype=np.float32))
        len_tensor = (
            torch.from_numpy(np.ascontiguousarray(len_arr, dtype=np.int64))
            if len_arr is not None
            else torch.full((len(x_arr),), x_arr.shape[1], dtype=torch.int64)
        )
        dataset = TensorDataset(x_tensor, len_tensor)
        loader = DataLoader(dataset, batch_size=max(self.config.batch_size * 2, 256), shuffle=False)

        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for batch_x, batch_len in loader:
                preds = self.network(
                    batch_x.to(target_device),
                    batch_len.to(target_device),
                )
                outputs.append(preds.detach().cpu().numpy())

        combined = np.concatenate(outputs).astype(np.float64)
        combined = np.maximum(combined, 0.0)
        if self.config.rul_clip is not None:
            combined = np.minimum(combined, self.config.rul_clip)
        return combined

    def save_checkpoint(self, path: Path) -> None:
        """Save weights, architecture, and training history to ``path``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        state_cpu = {k: v.detach().cpu() for k, v in self.network.state_dict().items()}
        payload = {
            "state_dict": state_cpu,
            "input_size": self.network.input_size,
            "hidden_size": self.network.hidden_size,
            "num_layers": self.network.num_layers,
            "dropout": self.network.dropout,
            "config": self.config.model_dump(mode="json"),
            "feature_columns": self.feature_columns,
            "sequence_window": self.sequence_window,
            "device_used": self.device_used,
            "best_epoch": self.best_epoch,
            "best_val_rmse": self.best_val_rmse,
            "history": self.history,
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls, path: Path, *, map_location: str | torch.device = "cpu"
    ) -> FittedLstmModel:
        """Load a saved checkpoint safely with ``weights_only=True`` onto CPU by default."""
        payload: dict[str, Any] = torch.load(path, map_location=map_location, weights_only=True)
        network = RulLstmNetwork(
            input_size=int(payload["input_size"]),
            hidden_size=int(payload["hidden_size"]),
            num_layers=int(payload["num_layers"]),
            dropout=float(payload["dropout"]),
        )
        network.load_state_dict(payload["state_dict"])
        network.to(map_location)
        network.eval()
        return cls(
            network=network,
            config=LstmConfig(**payload["config"]),
            feature_columns=list(payload["feature_columns"]),
            sequence_window=int(payload["sequence_window"]),
            device_used=str(payload["device_used"]),
            best_epoch=int(payload["best_epoch"]),
            best_val_rmse=float(payload["best_val_rmse"]),
            history=list(payload["history"]),
        )


def train_lstm(
    train_sequences: SequenceSet,
    val_sequences: SequenceSet,
    *,
    feature_columns: list[str],
    config: LstmConfig | None = None,
    subset_label: str = "CMAPSS",
    verbose: bool = True,
) -> FittedLstmModel:
    """Train the LSTM with validation-based early stopping and live terminal progress."""
    config = config or LstmConfig()
    seed_everything(config.seed)
    device, device_description = resolve_torch_device(config.device)

    window = int(train_sequences.x.shape[1])
    n_features = int(train_sequences.x.shape[2])
    if n_features != len(feature_columns):
        raise ValueError(
            f"Sequence feature count ({n_features}) does not match "
            f"feature_columns ({len(feature_columns)})"
        )

    network = RulLstmNetwork(
        input_size=n_features,
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)

    generator = torch.Generator()
    generator.manual_seed(config.seed)

    train_ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(train_sequences.x, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(train_sequences.length, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(train_sequences.y, dtype=np.float32)),
    )
    val_ds = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(val_sequences.x, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(val_sequences.length, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(val_sequences.y, dtype=np.float32)),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(config.batch_size * 2, 256),
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=max(1, config.patience // 2)
    )
    criterion = nn.MSELoss()

    if verbose:
        print(
            f"\n[LSTM {subset_label}] Device: {device_description} | "
            f"train windows={len(train_sequences):,}, val windows={len(val_sequences):,}, "
            f"shape=({window}, {n_features}), hidden={config.hidden_size}x{config.num_layers}",
            file=sys.stdout,
            flush=True,
        )

    best_val_rmse = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(network.state_dict())
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()
        network.train()
        train_sq_err = 0.0
        train_count = 0

        for batch_x, batch_len, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_len = batch_len.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad(set_to_none=True)
            preds = network(batch_x, batch_len)
            loss = criterion(preds, batch_y)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), config.grad_clip)
            optimizer.step()

            batch_n = int(batch_y.shape[0])
            train_sq_err += float(loss.detach().item()) * batch_n
            train_count += batch_n

        train_mse = train_sq_err / max(train_count, 1)
        train_rmse = float(np.sqrt(train_mse))

        network.eval()
        val_sq_err = 0.0
        val_abs_err = 0.0
        val_count = 0
        with torch.no_grad():
            for batch_x, batch_len, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_len = batch_len.to(device)
                batch_y = batch_y.to(device)
                preds = network(batch_x, batch_len)
                if config.rul_clip is not None:
                    preds = preds.clamp(min=0.0, max=config.rul_clip)
                else:
                    preds = preds.clamp(min=0.0)
                diff = preds - batch_y
                val_sq_err += float(torch.sum(diff * diff).item())
                val_abs_err += float(torch.sum(torch.abs(diff)).item())
                val_count += int(batch_y.shape[0])

        val_mse = val_sq_err / max(val_count, 1)
        val_rmse = float(np.sqrt(val_mse))
        val_mae = val_abs_err / max(val_count, 1)
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_rmse)
        elapsed = time.perf_counter() - epoch_start

        improved = val_rmse < best_val_rmse - 1e-4
        if improved:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = copy.deepcopy(network.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_mse": round(train_mse, 4),
            "train_rmse": round(train_rmse, 4),
            "val_mse": round(val_mse, 4),
            "val_rmse": round(val_rmse, 4),
            "val_mae": round(val_mae, 4),
            "learning_rate": round(current_lr, 6),
            "elapsed_s": round(elapsed, 3),
        }
        history.append(row)

        if verbose:
            marker = "*" if improved else " "
            print(
                f"  Epoch {epoch:02d}/{config.epochs:02d} {marker} | "
                f"train_rmse={train_rmse:6.2f} | val_rmse={val_rmse:6.2f} | "
                f"val_mae={val_mae:5.2f} | lr={current_lr:.5f} | {elapsed:.2f}s",
                file=sys.stdout,
                flush=True,
            )

        if epochs_without_improvement >= config.patience:
            if verbose:
                print(
                    f"  Early stopping at epoch {epoch} (best epoch {best_epoch}, "
                    f"val_rmse={best_val_rmse:.2f})",
                    file=sys.stdout,
                    flush=True,
                )
            break

    network.load_state_dict(best_state)
    network.to("cpu")
    network.eval()
    return FittedLstmModel(
        network=network,
        config=config,
        feature_columns=list(feature_columns),
        sequence_window=window,
        device_used=device_description,
        best_epoch=best_epoch,
        best_val_rmse=round(best_val_rmse, 4),
        history=history,
    )


def evaluate_lstm_rul_model(
    model: FittedLstmModel,
    *,
    train_sequences: SequenceSet,
    val_sequences: SequenceSet,
    test_sequences: SequenceSet,
    unclipped_test_rul: np.ndarray | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate a trained LSTM on train, validation, and official test sequences."""
    train_preds = model.predict_sequences(train_sequences, device=device)
    val_preds = model.predict_sequences(val_sequences, device=device)
    test_preds = model.predict_sequences(test_sequences, device=device)

    result: dict[str, Any] = {
        "device_used": model.device_used,
        "best_epoch": model.best_epoch,
        "epochs_ran": len(model.history),
        "history": model.history,
        "train": evaluate_rul_regression(train_sequences.y, train_preds),
        "val": evaluate_rul_regression(val_sequences.y, val_preds),
        "test": evaluate_rul_regression(test_sequences.y, test_preds, units=test_sequences.unit),
    }
    if unclipped_test_rul is not None:
        result["test_unclipped"] = evaluate_rul_regression(
            unclipped_test_rul, test_preds, units=test_sequences.unit
        )
    return result
