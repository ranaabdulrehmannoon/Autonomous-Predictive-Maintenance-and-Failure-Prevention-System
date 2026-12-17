"""Archive extraction: layout handling, corruption, and unsafe archives."""

from __future__ import annotations

import io
import stat
import zipfile
from collections import namedtuple
from pathlib import Path

import pytest

from predmaint.data.errors import ExtractionError, InsufficientDiskSpaceError
from predmaint.data.extract import (
    InnerArchive,
    ensure_free_space,
    extract_nested,
    extract_zip,
)
from predmaint.data.integrity import scan_directory

from .conftest import make_zip_bytes

DiskUsage = namedtuple("DiskUsage", "total used free")


def write_zip(path: Path, files: dict[str, bytes]) -> Path:
    path.write_bytes(make_zip_bytes(files))
    return path


def test_extracts_files_preserving_directories(tmp_path: Path) -> None:
    archive = write_zip(tmp_path / "a.zip", {"one.txt": b"1", "sub/two.txt": b"22"})

    written = extract_zip(archive, tmp_path / "out")

    assert (tmp_path / "out" / "one.txt").read_bytes() == b"1"
    assert (tmp_path / "out" / "sub" / "two.txt").read_bytes() == b"22"
    # Checksums computed during extraction equal those of the files on disk.
    assert sorted(written, key=lambda record: record.path) == scan_directory(tmp_path / "out")
    assert [record.size_bytes for record in written] == [1, 2]


def test_strip_prefix_drops_wrapper_directory_and_outside_members(tmp_path: Path) -> None:
    archive = write_zip(
        tmp_path / "a.zip", {"wrapper/data.csv": b"x", "wrapper/sub/y.txt": b"y", "other.txt": b"z"}
    )

    extract_zip(archive, tmp_path / "out", strip_prefix="wrapper")

    extracted = {
        p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*.*")
    }
    assert extracted == {"data.csv", "sub/y.txt"}


def test_nested_archive_chain_is_unwrapped_and_staging_removed(tmp_path: Path) -> None:
    inner = make_zip_bytes({"data.txt": b"payload"})
    middle = make_zip_bytes({"dir/inner.zip": inner})
    outer = write_zip(tmp_path / "outer.zip", {"Wrapper Dir/middle.zip": middle})
    work = tmp_path / "work"

    extract_nested(
        outer,
        tmp_path / "out",
        inner_archives=("Wrapper Dir/middle.zip", "dir/inner.zip"),
        work_dir=work,
    )

    assert (tmp_path / "out" / "data.txt").read_bytes() == b"payload"
    assert list(work.iterdir()) == []


def test_missing_nested_member_reports_layout_change(tmp_path: Path) -> None:
    outer = write_zip(tmp_path / "outer.zip", {"something.txt": b"x"})

    with pytest.raises(ExtractionError, match=r"no member 'inner\.zip'"):
        extract_nested(
            outer, tmp_path / "out", inner_archives=("inner.zip",), work_dir=tmp_path / "work"
        )


@pytest.mark.parametrize(
    "name", ["../evil.txt", "a/../../evil.txt", "/abs/evil.txt", "C:/evil.txt"]
)
def test_path_traversal_members_are_rejected(tmp_path: Path, name: str) -> None:
    archive = write_zip(tmp_path / "a.zip", {name: b"evil"})

    with pytest.raises(ExtractionError, match="Unsafe path"):
        extract_zip(archive, tmp_path / "out")

    assert not (tmp_path / "evil.txt").exists()


def test_symlink_members_are_rejected(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        info = zipfile.ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        bundle.writestr(info, "/etc/passwd")
    archive = tmp_path / "a.zip"
    archive.write_bytes(buffer.getvalue())

    with pytest.raises(ExtractionError, match="symlink"):
        extract_zip(archive, tmp_path / "out")


def test_file_that_is_not_a_zip_is_reported_as_corrupt(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    archive.write_bytes(b"<html>Access denied</html>")

    with pytest.raises(ExtractionError, match="Corrupt archive"):
        extract_zip(archive, tmp_path / "out")


def test_truncated_archive_is_reported_as_corrupt(tmp_path: Path) -> None:
    data = make_zip_bytes({"data.txt": b"payload" * 1000})
    archive = tmp_path / "a.zip"
    archive.write_bytes(data[: len(data) // 2])

    with pytest.raises(ExtractionError, match="Corrupt archive"):
        extract_zip(archive, tmp_path / "out")


def test_bit_flip_inside_member_fails_crc_check(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as bundle:
        bundle.writestr("data.txt", b"A" * 1000)
    data = bytearray(buffer.getvalue())
    data[data.index(b"A" * 1000) + 500] ^= 0xFF
    archive = tmp_path / "a.zip"
    archive.write_bytes(bytes(data))

    with pytest.raises(ExtractionError, match="Corrupt archive"):
        extract_zip(archive, tmp_path / "out")


def test_archive_without_files_is_an_error(tmp_path: Path) -> None:
    archive = write_zip(tmp_path / "a.zip", {})

    with pytest.raises(ExtractionError, match="no files"):
        extract_zip(archive, tmp_path / "out")


def test_extraction_refuses_to_fill_the_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = write_zip(tmp_path / "a.zip", {"data.txt": b"x" * 5000})
    monkeypatch.setattr(
        "predmaint.data.extract.shutil.disk_usage", lambda _path: DiskUsage(10_000, 9_000, 1_000)
    )

    with pytest.raises(InsufficientDiskSpaceError, match="GB free"):
        extract_zip(archive, tmp_path / "out")

    assert not (tmp_path / "out").exists()


def test_free_space_check_walks_up_to_an_existing_directory(tmp_path: Path) -> None:
    ensure_free_space(tmp_path / "does" / "not" / "exist", 1)


def test_skip_members_are_left_out(tmp_path: Path) -> None:
    archive = write_zip(tmp_path / "a.zip", {"keep.txt": b"k", "dup.zip": b"not needed"})

    written = extract_zip(archive, tmp_path / "out", skip_members=("dup.zip",))

    assert [record.path for record in written] == ["keep.txt"]


def test_bundled_inner_archives_are_expanded_in_place_and_removed(tmp_path: Path) -> None:
    """Mirrors the FEMTO layout: wrapper -> bundle of ZIPs, one embedding a duplicate."""
    train = make_zip_bytes({"Learning_set/b1/acc_1.csv": b"train"})
    test = make_zip_bytes({"Test_set/b3/acc_1.csv": b"test", "Training_set.zip": train})
    bundle = make_zip_bytes({"Test_set.zip": test, "Training_set.zip": train})
    outer = write_zip(tmp_path / "outer.zip", {"wrapper/bundle.zip": bundle})

    files = extract_nested(
        outer,
        tmp_path / "out",
        inner_archives=("wrapper/bundle.zip",),
        expand=(
            InnerArchive("Test_set.zip", skip_members=("Training_set.zip",)),
            InnerArchive("Training_set.zip"),
        ),
        work_dir=tmp_path / "work",
    )

    assert [record.path for record in files] == [
        "Learning_set/b1/acc_1.csv",
        "Test_set/b3/acc_1.csv",
    ]
    # Nothing but the data files is left behind, and the records describe them.
    assert files == scan_directory(tmp_path / "out")


def test_missing_inner_archive_reports_layout_change(tmp_path: Path) -> None:
    outer = write_zip(tmp_path / "outer.zip", {"data.txt": b"x"})

    with pytest.raises(ExtractionError, match=r"Expected inner archive 'Test_set.zip'"):
        extract_nested(
            outer,
            tmp_path / "out",
            expand=(InnerArchive("Test_set.zip"),),
            work_dir=tmp_path / "work",
        )
