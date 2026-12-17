"""The per-process checksum cache never hides a modified artifact."""

from __future__ import annotations

from pathlib import Path

from predmaint.models.registry import ModelArtifactWriter, verify_model_files


def _bundle(root: Path) -> Path:
    with ModelArtifactWriter(root, "demo", "abc123def456") as writer:
        (writer.directory / "model.bin").write_bytes(b"0123456789" * 100)
    return root / "demo" / "abc123def456"


def test_verification_detects_a_change_after_a_cached_check(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    assert verify_model_files(bundle) == []
    assert verify_model_files(bundle) == []  # second check served from the cache
    model = bundle / "model.bin"
    data = bytearray(model.read_bytes())
    data[5] ^= 0xFF  # same size, different content
    model.write_bytes(bytes(data))
    assert verify_model_files(bundle) == ["checksum mismatch: model.bin"]


def test_restoring_the_file_verifies_again(tmp_path: Path) -> None:
    bundle = _bundle(tmp_path)
    model = bundle / "model.bin"
    original = model.read_bytes()
    model.write_bytes(b"x" * len(original))
    assert verify_model_files(bundle) == ["checksum mismatch: model.bin"]
    model.write_bytes(original)
    assert verify_model_files(bundle) == []
