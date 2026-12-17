"""Registry consistency, CLI behaviour, inventory rendering, and settings."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from predmaint.config import Settings, find_project_root, load_settings
from predmaint.data import cli, registry, schemas
from predmaint.data.errors import UnknownDatasetError
from predmaint.data.inventory import build_inventory, format_bytes, render_markdown
from predmaint.data.registry import DatasetSpec
from predmaint.data.verify import DatasetPaths, verify_dataset

from .conftest import FakeServer

# --- Registry --------------------------------------------------------------------


def test_registry_entries_are_well_formed() -> None:
    assert {"ai4i", "nasa_cmapss"} <= set(registry.DATASETS)
    for key, spec in registry.DATASETS.items():
        assert spec.key == key
        assert re.fullmatch(r"[a-z0-9_]+", key)
        assert spec.archive.url.startswith("https://")
        assert re.fullmatch(r"[0-9a-f]{64}", spec.archive.sha256)
        assert spec.archive.size_bytes > 0
        assert spec.archive.filename.endswith(".zip")
        for text in (spec.description, spec.intended_use, spec.license, spec.citation):
            assert text.strip()
        paths = [record.path for record in spec.files]
        assert len(paths) == len(set(paths))
        for record in spec.files:
            assert re.fullmatch(r"[0-9a-f]{64}", record.sha256)


def test_required_datasets_pin_every_file_the_schemas_reference() -> None:
    ai4i = {record.path for record in registry.AI4I.files}
    cmapss = {record.path for record in registry.NASA_CMAPSS.files}

    assert schemas.AI4I_FILENAME in ai4i
    for subset in schemas.CMAPSS_SUBSETS:
        assert {subset.train_file, subset.test_file, subset.rul_file} <= cmapss


def test_unknown_dataset_error_lists_known_keys() -> None:
    with pytest.raises(UnknownDatasetError, match=r"Known datasets: .*ai4i"):
        registry.get_dataset("nope")


def test_default_selection_is_required_datasets_only() -> None:
    selected = registry.select_datasets(None, include_optional=False)

    assert all(spec.required for spec in selected)
    assert {"ai4i", "nasa_cmapss"} <= {spec.key for spec in selected}
    everything = registry.select_datasets(None, include_optional=True)
    assert len(everything) == len(registry.DATASETS)


def test_explicit_selection_keeps_order_and_drops_duplicates() -> None:
    selected = registry.select_datasets(
        ["nasa_cmapss", "ai4i", "nasa_cmapss"], include_optional=False
    )

    assert [spec.key for spec in selected] == ["nasa_cmapss", "ai4i"]


# --- CLI -------------------------------------------------------------------------


@pytest.fixture
def toy_registry(monkeypatch: pytest.MonkeyPatch, toy_spec: DatasetSpec) -> DatasetSpec:
    """Replace the registry contents with the toy dataset for CLI tests."""
    for key in list(registry.DATASETS):
        monkeypatch.delitem(registry.DATASETS, key)
    monkeypatch.setitem(registry.DATASETS, toy_spec.key, toy_spec)
    return toy_spec


@pytest.fixture
def cli_server(monkeypatch: pytest.MonkeyPatch, server: FakeServer) -> FakeServer:
    monkeypatch.setattr(cli, "build_http_client", lambda _settings: server.client())
    return server


def test_cli_download_then_verify_then_inventory(
    toy_registry: DatasetSpec,
    cli_server: FakeServer,
    settings: Settings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["verify"], settings=settings) == 1
    assert "dataset has not been downloaded" in capsys.readouterr().out

    assert cli.main(["download"], settings=settings) == 0
    assert "toy: downloaded and extracted" in capsys.readouterr().out

    assert cli.main(["download"], settings=settings) == 0
    assert "toy: already valid" in capsys.readouterr().out
    assert len(cli_server.requests) == 1

    assert cli.main(["verify"], settings=settings) == 0
    assert cli.main(["verify", "--quick"], settings=settings) == 0

    assert cli.main(["inventory"], settings=settings) == 0
    inventory = json.loads((settings.datasets_dir / "inventory.json").read_text(encoding="utf-8"))
    assert inventory["all_ok"] is True
    (entry,) = inventory["datasets"]
    assert entry["status"] == "valid"
    assert entry["location"] == "datasets/raw/toy/extracted"
    assert entry["stats"] == {"rows": 2}
    assert entry["acquired_at"]
    markdown = (settings.datasets_dir / "INVENTORY.md").read_text(encoding="utf-8")
    assert "## Toy dataset (`toy`)" in markdown
    assert "CC0" in markdown


def test_cli_download_failure_returns_nonzero_and_reports_state(
    toy_registry: DatasetSpec,
    cli_server: FakeServer,
    settings: Settings,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli_server.statuses = [404]

    assert cli.main(["download"], settings=settings) == 1

    assert "not_downloaded" in capsys.readouterr().out


def test_cli_unknown_dataset_returns_error(settings: Settings) -> None:
    assert cli.main(["verify", "does_not_exist"], settings=settings) == 1


def test_cli_inventory_no_write_leaves_no_files(
    toy_registry: DatasetSpec, settings: Settings
) -> None:
    assert cli.main(["inventory", "--no-write"], settings=settings) == 1  # nothing downloaded
    assert not (settings.datasets_dir / "inventory.json").exists()


def test_cli_list_shows_every_dataset(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    for spec in registry.DATASETS.values():
        assert spec.key in out
        assert spec.archive.url in out


def test_cli_rejects_invalid_usage() -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["frobnicate"])
    assert excinfo.value.code == 2


# --- Inventory -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        (0, "0 B"),
        (1023, "1023 B"),
        (1024, "1.00 KiB"),
        (522_048, "509.81 KiB"),
        (5 * 1024**3, "5.00 GiB"),
    ],
)
def test_format_bytes(size: int, expected: str) -> None:
    assert format_bytes(size) == expected


def test_inventory_marks_missing_required_dataset_as_not_ok(
    toy_spec: DatasetSpec, settings: Settings
) -> None:
    result = verify_dataset(toy_spec, DatasetPaths.for_dataset(settings.raw_dir, toy_spec))

    inventory = build_inventory([result], settings.project_root)

    assert inventory["all_ok"] is False
    assert inventory["datasets"][0]["status"] == "not_downloaded"
    assert "dataset has not been downloaded" in render_markdown(inventory)


# --- Settings --------------------------------------------------------------------


def test_settings_defaults_resolve_against_project_root(tmp_path: Path) -> None:
    settings = Settings(project_root=tmp_path)

    assert settings.datasets_dir == (tmp_path / "datasets").resolve()
    assert settings.raw_dir == settings.datasets_dir / "raw"
    assert settings.processed_dir == settings.datasets_dir / "processed"
    assert settings.download_max_retries == 5


def test_settings_read_environment_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PDM_DATASETS_DIR", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("PDM_DOWNLOAD_MAX_RETRIES", "1")
    monkeypatch.setenv("PDM_LOG_LEVEL", "DEBUG")

    settings = Settings(project_root=tmp_path)

    assert settings.datasets_dir == (tmp_path / "elsewhere").resolve()
    assert settings.download_max_retries == 1
    assert settings.log_level == "DEBUG"


def test_settings_read_dotenv_and_environment_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text(
        "PDM_DOWNLOAD_MAX_RETRIES=7\nPDM_DOWNLOAD_TIMEOUT_SECONDS=12\nPOSTGRES_PASSWORD=ignored\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("PDM_DOWNLOAD_MAX_RETRIES", raising=False)
    monkeypatch.setenv("PDM_DOWNLOAD_TIMEOUT_SECONDS", "99")

    settings = load_settings(tmp_path)

    assert settings.download_max_retries == 7
    assert settings.download_timeout_seconds == 99


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PDM_DOWNLOAD_MAX_RETRIES", "-1"),
        ("PDM_DOWNLOAD_TIMEOUT_SECONDS", "0"),
        ("PDM_LOG_LEVEL", "LOUD"),
    ],
)
def test_invalid_settings_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name.removeprefix("PDM_").lower()):
        Settings(project_root=tmp_path)


def test_find_project_root_walks_up_to_the_monorepo(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    deep = tmp_path / "ml" / "src" / "pkg"
    deep.mkdir(parents=True)

    assert find_project_root(deep) == tmp_path.resolve()


def test_find_project_root_falls_back_to_start(tmp_path: Path) -> None:
    assert find_project_root(tmp_path) == tmp_path.resolve()
