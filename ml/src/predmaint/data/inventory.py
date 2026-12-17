"""Dataset inventory report: what is on disk, where it came from, and its state."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from predmaint.data.verify import DatasetStatus, VerificationResult


def format_bytes(size: int) -> str:
    """Human-readable size using binary units."""
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def _relative(path: Path, project_root: Path) -> str:
    try:
        return path.relative_to(project_root).as_posix()
    except ValueError:
        return path.as_posix()


def inventory_entry(result: VerificationResult, project_root: Path) -> dict[str, Any]:
    """JSON-serialisable description of one dataset."""
    spec, manifest = result.spec, result.manifest
    return {
        "key": spec.key,
        "name": spec.name,
        "required": spec.required,
        "data_origin": spec.origin.value,
        "status": result.status.value,
        "ok": result.ok,
        "hashes_checked": result.hashes_checked,
        "location": _relative(result.paths.extracted_dir, project_root),
        "file_count": result.file_count,
        "total_bytes": result.total_bytes,
        "source_url": spec.archive.url,
        "landing_page": spec.landing_page,
        "license": spec.license,
        "license_notes": spec.license_notes,
        "citation": spec.citation,
        "description": spec.description,
        "intended_use": spec.intended_use,
        "acquired_at": manifest.acquired_at.isoformat() if manifest else None,
        "archive": {
            "filename": spec.archive.filename,
            "size_bytes": spec.archive.size_bytes,
            "sha256": spec.archive.sha256,
            "kept_locally": result.paths.archive_path(spec).exists(),
        },
        "stats": result.stats,
        "issues": result.issues,
        "warnings": result.warnings,
    }


def build_inventory(results: list[VerificationResult], project_root: Path) -> dict[str, Any]:
    """Assemble the full inventory document."""
    return {
        "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "all_ok": all(result.ok for result in results),
        "datasets": [inventory_entry(result, project_root) for result in results],
    }


def render_json(inventory: dict[str, Any]) -> str:
    return json.dumps(inventory, indent=2) + "\n"


def render_markdown(inventory: dict[str, Any]) -> str:
    """Render the inventory as a Markdown report."""
    lines = [
        "# Dataset inventory",
        "",
        f"Generated {inventory['generated_at']} by `predmaint-data inventory`. This file "
        "describes the datasets on *this machine* and is not committed.",
        "",
        "| Dataset | Origin | Status | Files | Size | Acquired (UTC) | License |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for entry in inventory["datasets"]:
        status = entry["status"]
        if status == DatasetStatus.NOT_DOWNLOADED.value and not entry["required"]:
            status += " (optional)"
        lines.append(
            f"| `{entry['key']}` | {entry['data_origin']} | {status} | {entry['file_count']} "
            f"| {format_bytes(entry['total_bytes'])} | {entry['acquired_at'] or '-'} "
            f"| {entry['license']} |"
        )
    for entry in inventory["datasets"]:
        lines += [
            "",
            f"## {entry['name']} (`{entry['key']}`)",
            "",
            entry["description"],
            "",
            f"- **Data origin:** {entry['data_origin']}",
            f"- **Intended use:** {entry['intended_use']}",
            f"- **Status:** {entry['status']}"
            + ("" if entry["hashes_checked"] else " (checksums not checked)"),
            f"- **Location:** `{entry['location']}`",
            f"- **Source:** {entry['source_url']}",
            f"- **Dataset page:** {entry['landing_page']}",
            f"- **License:** {entry['license']}. {entry['license_notes']}",
            f"- **Citation:** {entry['citation']}",
            f"- **Archive:** `{entry['archive']['filename']}`, "
            f"{format_bytes(entry['archive']['size_bytes'])}, "
            f"SHA-256 `{entry['archive']['sha256']}`",
        ]
        if entry["stats"]:
            lines += ["- **Observed contents:**", "", "```json"]
            lines += json.dumps(entry["stats"], indent=2).splitlines()
            lines += ["```"]
        for label in ("issues", "warnings"):
            if entry[label]:
                lines += ["", f"**{label.capitalize()}:**", ""]
                lines += [f"- {item}" for item in entry[label]]
    return "\n".join(lines) + "\n"


def render_table(results: list[VerificationResult]) -> str:
    """Plain-text summary table for the terminal."""
    header = ("DATASET", "STATUS", "FILES", "SIZE", "ORIGIN")
    rows = [header]
    for result in results:
        status = result.status.value
        if result.status is DatasetStatus.NOT_DOWNLOADED and not result.spec.required:
            status += " (optional)"
        rows.append(
            (
                result.spec.key,
                status,
                str(result.file_count),
                format_bytes(result.total_bytes),
                result.spec.origin.value,
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )
