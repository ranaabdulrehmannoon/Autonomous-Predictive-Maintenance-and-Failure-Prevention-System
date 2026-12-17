"""Repository-level guarantees: structure, configuration hygiene, boundaries."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from predmaint.data import registry

REQUIRED_PATHS = [
    "README.md",
    "docker-compose.yml",
    ".env.example",
    ".gitignore",
    "pyproject.toml",
    "uv.lock",
    "docs/ARCHITECTURE.md",
    "docs/DATASETS.md",
    "docs/API.md",
    "backend/pyproject.toml",
    "backend/alembic.ini",
    "backend/migrations/env.py",
    "backend/src/predmaint_api/main.py",
    "docs/FEATURES.md",
    "docs/MODELS.md",
    "docs/STREAMING.md",
    "docs/AUTOMATION.md",
    "docs/MLOPS.md",
    "frontend",
    "backend",
    "automation",
    "infrastructure",
    "scripts",
    "tests",
    "datasets/raw",
    "datasets/processed",
    "ml/pyproject.toml",
    *(
        f"ml/src/predmaint/{package}/__init__.py"
        for package in (
            "data",
            "eda",
            "preprocessing",
            "features",
            "models",
            "evaluation",
            "inference",
            "pipelines",
            "simulation",
            "mlops",
        )
    ),
]


@pytest.mark.parametrize("relative", REQUIRED_PATHS)
def test_required_path_exists(repo_root: Path, relative: str) -> None:
    assert (repo_root / relative).exists(), f"missing {relative}"


def test_every_dataset_has_a_raw_directory(repo_root: Path) -> None:
    for key in registry.DATASETS:
        assert (repo_root / "datasets" / "raw" / key).is_dir()


def test_env_example_documents_every_compose_variable(repo_root: Path) -> None:
    compose = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")
    example = (repo_root / ".env.example").read_text(encoding="utf-8")
    # `$${VAR}` is an escaped, in-container variable, not a compose input.
    used = set(re.findall(r"(?<!\$)\$\{([A-Z_][A-Z0-9_]*)", compose))
    documented = set(re.findall(r"^#?\s*([A-Z_][A-Z0-9_]*)=", example, flags=re.MULTILINE))

    assert used, "expected docker-compose.yml to be configured through variables"
    assert used <= documented, f"undocumented in .env.example: {sorted(used - documented)}"


def test_compose_file_has_no_hardcoded_credentials(repo_root: Path) -> None:
    compose = (repo_root / "docker-compose.yml").read_text(encoding="utf-8")

    for name in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        lines = re.findall(
            rf"^\s*\w*{name[len('POSTGRES_') :]}\w*:\s*(\$\{{{name}.*)$",
            compose,
            flags=re.MULTILINE,
        )
        values = re.findall(rf"^\s*{name}:\s*(.+)$", compose, flags=re.MULTILINE)
        assert values, f"{name} is not configured"
        for value in values:
            assert value.startswith(f"${{{name}:?"), f"{name} must come from the environment"
        assert all(line.startswith(f"${{{name}:?") for line in lines)


def test_env_example_has_no_real_secret(repo_root: Path) -> None:
    example = (repo_root / ".env.example").read_text(encoding="utf-8")
    (password,) = re.findall(r"^POSTGRES_PASSWORD=(.*)$", example, flags=re.MULTILINE)

    assert "change-me" in password


def test_compose_configuration_is_valid(repo_root: Path) -> None:
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("docker CLI is not available")
    completed = subprocess.run(
        [docker, "compose", "--env-file", ".env.example", "config", "--quiet"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_compose_refuses_to_start_without_credentials(repo_root: Path, tmp_path: Path) -> None:
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("docker CLI is not available")
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("", encoding="utf-8")
    env = {k: v for k, v in __import__("os").environ.items() if not k.startswith("POSTGRES_")}
    completed = subprocess.run(
        [docker, "compose", "--env-file", str(empty_env), "config", "--quiet"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )

    assert completed.returncode != 0
    assert "POSTGRES_" in completed.stderr


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        "datasets/raw/ai4i/extracted/ai4i2020.csv",
        "datasets/raw/nasa_cmapss/archive/x.zip",
        "datasets/raw/femto_st/MANIFEST.json",
        "datasets/processed/features.parquet",
        "datasets/inventory.json",
        "reports/eda/ai4i/summary.json",
        "reports/models/ai4i/summary.json",
        "ml/artifacts/registry/ai4i/LATEST",
        ".venv/pyvenv.cfg",
    ],
)
def test_secrets_and_datasets_are_git_ignored(repo_root: Path, path: str) -> None:
    git = shutil.which("git")
    if git is None or not (repo_root / ".git").exists():
        pytest.skip("not a git checkout")
    completed = subprocess.run([git, "check-ignore", "--quiet", path], cwd=repo_root, check=False)

    assert completed.returncode == 0, f"{path} is not ignored by git"


@pytest.mark.parametrize("path", [".env.example", "datasets/raw/ai4i/.gitkeep", "uv.lock"])
def test_required_files_are_not_git_ignored(repo_root: Path, path: str) -> None:
    git = shutil.which("git")
    if git is None or not (repo_root / ".git").exists():
        pytest.skip("not a git checkout")
    completed = subprocess.run([git, "check-ignore", "--quiet", path], cwd=repo_root, check=False)

    assert completed.returncode == 1, f"{path} must be tracked but is ignored"


def test_ml_package_does_not_depend_on_api_or_frontend(repo_root: Path) -> None:
    """The ML core must stay usable without the web stack."""
    forbidden = {
        "backend", "predmaint_api", "frontend", "fastapi", "starlette", "flask", "django",
        "uvicorn", "sqlalchemy",
    }  # fmt: skip
    offenders: list[str] = []
    for source in (repo_root / "ml" / "src").rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            offenders += [
                f"{source.relative_to(repo_root)}: {name}"
                for name in names
                if name.split(".")[0] in forbidden
            ]

    assert offenders == []


def test_env_example_json_settings_match_their_schemas(repo_root: Path) -> None:
    """The commented JSON examples must be accepted as written (the schemas forbid extra keys)."""
    from predmaint.mlops.criteria import AcceptanceCriteria, DriftThresholds
    from predmaint_api.services.mlops_policy import PerformancePolicy, RetrainPolicy

    example = (repo_root / ".env.example").read_text(encoding="utf-8")
    for key, model in (
        ("PDM_MLOPS_ACCEPTANCE", AcceptanceCriteria),
        ("PDM_DRIFT_THRESHOLDS", DriftThresholds),
        ("PDM_API_MLOPS_RETRAIN_POLICY", RetrainPolicy),
        ("PDM_API_MLOPS_PERFORMANCE", PerformancePolicy),
    ):
        (value,) = re.findall(rf"^#\s*{key}=(.*)$", example, flags=re.MULTILINE)
        model.model_validate_json(value)
