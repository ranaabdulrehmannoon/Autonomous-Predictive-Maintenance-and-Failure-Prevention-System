"""Exceptions raised by the dataset acquisition and verification tooling."""

from __future__ import annotations


class DatasetError(Exception):
    """Base class for every dataset tooling failure."""


class UnknownDatasetError(DatasetError):
    """A dataset key that is not present in the registry was requested."""


class DownloadError(DatasetError):
    """A download failed permanently (bad status, or retries exhausted)."""


class ChecksumMismatchError(DownloadError):
    """Downloaded bytes do not match the pinned SHA-256 digest."""


class ExtractionError(DatasetError):
    """An archive is corrupt, unsafe, or does not have the expected layout."""


class InsufficientDiskSpaceError(DatasetError):
    """Not enough free disk space to download or extract a dataset."""
