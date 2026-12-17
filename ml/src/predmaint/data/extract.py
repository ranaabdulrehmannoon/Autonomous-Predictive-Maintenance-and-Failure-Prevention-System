"""Safe ZIP extraction, including archives nested inside other archives."""

from __future__ import annotations

import hashlib
import logging
import shutil
import stat
import zipfile
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from predmaint.data.errors import ExtractionError, InsufficientDiskSpaceError
from predmaint.data.integrity import FileRecord

logger = logging.getLogger(__name__)

_COPY_BUFFER_BYTES = 1024 * 1024
# Head-room on top of the uncompressed size, so the disk is never filled.
_DISK_MARGIN = 1.10


@dataclass(frozen=True)
class InnerArchive:
    """A ZIP file found *among the extracted files* that must itself be unpacked.

    Its contents are extracted next to it and the ZIP is then removed, so the
    final tree holds data files only.
    """

    path: str
    """Location of the ZIP relative to the extraction directory."""
    skip_members: tuple[str, ...] = ()
    """Members not to extract (for example redundant copies of other archives)."""


def ensure_free_space(directory: Path, required_bytes: int) -> None:
    """Raise if ``directory``'s volume cannot hold ``required_bytes`` plus a margin."""
    probe = directory
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    needed = int(required_bytes * _DISK_MARGIN)
    if free < needed:
        raise InsufficientDiskSpaceError(
            f"Need about {needed / 1e9:.2f} GB free in {probe} but only {free / 1e9:.2f} GB "
            "is available."
        )


def _safe_member_path(name: str, strip_prefix: str) -> PurePosixPath | None:
    """Validate an archive member name and return its destination-relative path.

    Returns ``None`` for members outside ``strip_prefix`` (they are skipped).
    Raises ``ExtractionError`` for names that would escape the destination.
    """
    normalised = name.replace("\\", "/")
    path = PurePosixPath(normalised)
    if path.is_absolute() or ".." in path.parts or (path.parts and ":" in path.parts[0]):
        raise ExtractionError(f"Unsafe path in archive: {name!r}")
    if strip_prefix:
        prefix = PurePosixPath(strip_prefix)
        try:
            path = path.relative_to(prefix)
        except ValueError:
            return None
    return path if path.parts else None


def extract_zip(
    archive: Path,
    dest: Path,
    *,
    strip_prefix: str = "",
    skip_members: Collection[str] = (),
) -> list[FileRecord]:
    """Extract ``archive`` into ``dest`` and return a record of each file written.

    Protects against path traversal ("zip slip") and symlink members, checks
    free disk space first, and surfaces CRC failures as ``ExtractionError``.

    Each file's SHA-256 is computed from the bytes as they are written, so the
    caller gets checksums without reading every file back from disk. That
    second pass is very slow for datasets with tens of thousands of files.

    Args:
        archive: ZIP file to read.
        dest: Directory to extract into (created if needed).
        strip_prefix: Leading directory inside the archive to drop; members
            outside it are ignored.
        skip_members: Exact member names to leave out.

    Returns:
        Records with paths relative to ``dest``, in archive order.
    """
    records: list[FileRecord] = []
    try:
        with zipfile.ZipFile(archive) as bundle:
            members = [
                info
                for info in bundle.infolist()
                if not info.is_dir() and info.filename not in skip_members
            ]
            ensure_free_space(dest, sum(info.file_size for info in members))
            dest.mkdir(parents=True, exist_ok=True)
            for info in members:
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise ExtractionError(
                        f"Refusing symlink member in {archive.name}: {info.filename!r}"
                    )
                relative = _safe_member_path(info.filename, strip_prefix)
                if relative is None:
                    continue
                target = dest.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                size = 0
                with bundle.open(info) as source, target.open("wb") as sink:
                    while chunk := source.read(_COPY_BUFFER_BYTES):
                        sink.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
                records.append(
                    FileRecord(path=relative.as_posix(), size_bytes=size, sha256=digest.hexdigest())
                )
    except (zipfile.BadZipFile, EOFError) as exc:
        raise ExtractionError(f"Corrupt archive {archive}: {exc}") from exc
    if not records:
        raise ExtractionError(f"Archive {archive} contained no files to extract")
    return records


def extract_nested(
    archive: Path,
    dest: Path,
    *,
    inner_archives: Sequence[str] = (),
    strip_prefix: str = "",
    expand: Sequence[InnerArchive] = (),
    work_dir: Path,
) -> list[FileRecord]:
    """Extract an archive whose real content is wrapped in further ZIP files.

    Two kinds of nesting occur in practice and both are handled:

    * *Wrappers*: the download contains a single ZIP that contains the data.
      ``inner_archives`` names, outermost first, the member to descend into at
      each level. Intermediate archives are staged in ``work_dir`` and removed.
    * *Bundles*: the innermost archive contains several ZIP files that each
      hold part of the data. ``expand`` lists them; each is unpacked in place
      and then deleted.

    Returns:
        A record of every data file left in ``dest``, sorted by path.
    """
    current = archive
    staged: list[Path] = []
    try:
        for depth, member in enumerate(inner_archives):
            staged_path = work_dir / f"nested-{depth}.zip"
            _extract_single_member(current, member, staged_path)
            staged.append(staged_path)
            current = staged_path
        records = {
            record.path: record for record in extract_zip(current, dest, strip_prefix=strip_prefix)
        }
        for inner in expand:
            inner_relative = PurePosixPath(inner.path)
            inner_path = dest.joinpath(*inner_relative.parts)
            if inner.path not in records or not inner_path.is_file():
                raise ExtractionError(
                    f"Expected inner archive {inner.path!r} was not found; "
                    "the upstream layout changed"
                )
            logger.info("Unpacking inner archive %s", inner.path)
            for record in extract_zip(
                inner_path, inner_path.parent, skip_members=inner.skip_members
            ):
                nested_path = (inner_relative.parent / record.path).as_posix()
                records[nested_path] = record.model_copy(update={"path": nested_path})
            inner_path.unlink()
            del records[inner.path]
        return sorted(records.values(), key=lambda record: record.path)
    finally:
        for path in staged:
            path.unlink(missing_ok=True)


def _extract_single_member(archive: Path, member: str, target: Path) -> None:
    try:
        with zipfile.ZipFile(archive) as bundle:
            try:
                info = bundle.getinfo(member)
            except KeyError:
                raise ExtractionError(
                    f"Archive {archive.name} has no member {member!r}; the upstream layout changed"
                ) from None
            ensure_free_space(target.parent, info.file_size)
            target.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Unpacking nested archive %s", PurePosixPath(member).name)
            with bundle.open(info) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink, _COPY_BUFFER_BYTES)
    except (zipfile.BadZipFile, EOFError) as exc:
        raise ExtractionError(f"Corrupt archive {archive}: {exc}") from exc
