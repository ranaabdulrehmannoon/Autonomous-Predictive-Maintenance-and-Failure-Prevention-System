"""The Docker Compose stack: start-up order, exposure, health checks, hardening.

Reads the rendered configuration (``docker compose config``) with the example
environment, so it checks what Docker would actually run.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

LONG_RUNNING = (
    "postgres",
    "backend",
    "frontend",
    "n8n",
    "mock-sink",
    "mlflow",
    "prometheus",
    "grafana",
)
INTERNAL_ONLY = ("postgres", "prometheus")


@pytest.fixture(scope="module")
def config(repo_root: Path) -> dict[str, Any]:
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("docker CLI is not available")
    completed = subprocess.run(
        [
            docker,
            "compose",
            "--env-file",
            ".env.example",
            "--profile",
            "simulator",
            "config",
            "--format",
            "json",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    rendered: dict[str, Any] = json.loads(completed.stdout)
    return rendered


def test_every_part_of_the_system_is_a_service(config: dict[str, Any]) -> None:
    assert set(LONG_RUNNING) | {"migrate", "simulator"} == set(config["services"])


def test_internal_services_publish_no_ports(config: dict[str, Any]) -> None:
    for name in INTERNAL_ONLY:
        assert not config["services"][name].get("ports"), f"{name} must not be published"


def test_published_ports_bind_to_loopback_by_default(config: dict[str, Any]) -> None:
    for name, service in config["services"].items():
        for port in service.get("ports", []):
            assert port.get("host_ip") == "127.0.0.1", f"{name} publishes {port} beyond loopback"


def test_startup_order_is_enforced_with_health_checks(config: dict[str, Any]) -> None:
    services = config["services"]
    assert services["migrate"]["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert services["backend"]["depends_on"]["migrate"]["condition"] == (
        "service_completed_successfully"
    )
    assert services["frontend"]["depends_on"]["backend"]["condition"] == "service_healthy"
    assert services["mlflow"]["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert services["grafana"]["depends_on"]["prometheus"]["condition"] == "service_healthy"
    assert services["n8n"]["depends_on"]["mock-sink"]["condition"] == "service_healthy"
    assert services["migrate"]["restart"] == "no"


def test_long_running_services_restart_and_are_bounded(config: dict[str, Any]) -> None:
    for name in LONG_RUNNING:
        service = config["services"][name]
        assert service.get("restart") == "unless-stopped", name
        assert service.get("mem_limit"), f"{name} has no memory limit"
        assert "no-new-privileges:true" in service.get("security_opt", []), name
        assert service.get("logging", {}).get("options", {}).get("max-size"), name


def test_health_checks_exist_for_every_long_running_service(
    config: dict[str, Any], repo_root: Path
) -> None:
    from_dockerfile = {
        "backend": repo_root / "backend" / "Dockerfile",
        "frontend": repo_root / "frontend" / "Dockerfile",
        "mock-sink": repo_root / "automation" / "mock-sink" / "Dockerfile",
        "mlflow": repo_root / "infrastructure" / "mlflow" / "Dockerfile",
    }
    for name in LONG_RUNNING:
        if name in from_dockerfile:
            assert "HEALTHCHECK" in from_dockerfile[name].read_text(encoding="utf-8"), name
        else:
            assert config["services"][name].get("healthcheck", {}).get("test"), name


def test_state_lives_in_named_volumes(config: dict[str, Any]) -> None:
    mounts = {
        name: {v["target"]: v for v in service.get("volumes", [])}
        for name, service in config["services"].items()
    }
    assert mounts["postgres"]["/var/lib/postgresql/data"]["type"] == "volume"
    assert mounts["n8n"]["/home/node/.n8n"]["type"] == "volume"
    assert mounts["mlflow"]["/mlflow/artifacts"]["type"] == "volume"
    assert mounts["prometheus"]["/prometheus"]["type"] == "volume"
    assert mounts["grafana"]["/var/lib/grafana"]["type"] == "volume"
    assert mounts["backend"]["/app/ml/artifacts"]["type"] == "bind"


def test_containers_reach_each_other_by_service_name(config: dict[str, Any]) -> None:
    backend = config["services"]["backend"]["environment"]
    assert backend["POSTGRES_HOST"] == "postgres"
    assert backend["PDM_API_AUTOMATION_WEBHOOK_URL"].startswith("http://n8n:5678/")
    assert backend["PDM_MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert config["services"]["n8n"]["environment"]["PREDMAINT_API_URL"] == "http://backend:8000"


@pytest.mark.parametrize(
    "dockerfile",
    [
        "backend/Dockerfile",
        "frontend/Dockerfile",
        "automation/mock-sink/Dockerfile",
        "infrastructure/mlflow/Dockerfile",
    ],
)
def test_images_run_as_an_unprivileged_user(repo_root: Path, dockerfile: str) -> None:
    text = (repo_root / dockerfile).read_text(encoding="utf-8")
    users = [line.split()[1] for line in text.splitlines() if line.startswith("USER ")]
    assert users and users[-1] not in ("root", "0"), dockerfile


def test_secrets_and_data_are_kept_out_of_images(repo_root: Path) -> None:
    ignored = (repo_root / ".dockerignore").read_text(encoding="utf-8").split()
    for entry in (".env", "datasets", "ml/artifacts", "reports", "frontend"):
        assert entry in ignored, entry
    frontend_ignored = (
        (repo_root / "frontend" / ".dockerignore").read_text(encoding="utf-8").split()
    )
    assert ".env" in frontend_ignored and "node_modules" in frontend_ignored
