"""Registry of the datasets this project uses.

Each :class:`DatasetSpec` pins *exactly* which bytes are expected (archive and
file SHA-256 digests recorded from a verified download), where they come from,
and under which terms. Adding a dataset means adding one entry here plus a
content validator; the download, extraction, verification, and inventory code
is generic.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from predmaint.data.errors import UnknownDatasetError
from predmaint.data.extract import InnerArchive
from predmaint.data.integrity import FileRecord
from predmaint.data.validators import Validator, validate_ai4i, validate_cmapss, validate_femto


class DataOrigin(StrEnum):
    """How the data came to exist. Shown wherever a dataset is described so
    that synthetic or simulated data is never mistaken for field measurements."""

    SYNTHETIC = "synthetic"
    """Generated from a statistical/rule-based model of a process."""
    SIMULATED = "simulated"
    """Produced by a physics-based simulator."""
    EXPERIMENTAL = "experimental"
    """Measured on a physical test rig."""


@dataclass(frozen=True)
class ArchiveSpec:
    """The file that is downloaded."""

    url: str
    filename: str
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class DatasetSpec:
    """Everything needed to acquire, verify, and describe one dataset."""

    key: str
    """Stable identifier; also the directory name under ``datasets/raw``."""
    name: str
    origin: DataOrigin
    description: str
    intended_use: str
    landing_page: str
    license: str
    license_notes: str
    citation: str
    archive: ArchiveSpec
    validator: Validator
    files: tuple[FileRecord, ...] = ()
    """Pinned identity of every extracted file. Empty for datasets with too
    many files to list here; those are verified against the manifest recorded
    at acquisition time instead."""
    inner_archives: tuple[str, ...] = ()
    """Members to descend into when the download wraps the real archive."""
    strip_prefix: str = ""
    """Leading directory inside the innermost archive to drop on extraction."""
    expand: tuple[InnerArchive, ...] = ()
    """ZIP files among the extracted files that must themselves be unpacked."""
    required: bool = True
    """Optional datasets are downloaded only on request and may be absent."""


def _file(path: str, size_bytes: int, sha256: str) -> FileRecord:
    return FileRecord(path=path, size_bytes=size_bytes, sha256=sha256)


AI4I = DatasetSpec(
    key="ai4i",
    name="AI4I 2020 Predictive Maintenance Dataset",
    origin=DataOrigin.SYNTHETIC,
    description=(
        "10,000 rows describing a milling process: product quality type, air and process "
        "temperature, rotational speed, torque, and tool wear, labelled with machine failure "
        "and five failure modes. The data is synthetic: it was generated to reflect real "
        "predictive-maintenance data encountered in industry, not recorded from machines."
    ),
    intended_use=(
        "Binary failure classification and failure-mode classification from single sensor "
        "snapshots (tabular, heavily imbalanced: about 3.4% failures)."
    ),
    landing_page="https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset",
    license="CC BY 4.0",
    license_notes=(
        "Creative Commons Attribution 4.0 International, as stated on the UCI dataset page. "
        "Sharing and adaptation are allowed for any purpose provided the dataset is credited."
    ),
    citation=(
        "AI4I 2020 Predictive Maintenance Dataset [Dataset]. (2020). UCI Machine Learning "
        "Repository. https://doi.org/10.24432/C5HS5C"
    ),
    archive=ArchiveSpec(
        url=(
            "https://archive.ics.uci.edu/static/public/601/"
            "ai4i+2020+predictive+maintenance+dataset.zip"
        ),
        filename="ai4i+2020+predictive+maintenance+dataset.zip",
        sha256="f601f14294bcf190f9d720676b7f0aea46a26cde9ab8ebc7b4f8174d9d26b252",
        size_bytes=522_170,
    ),
    validator=validate_ai4i,
    files=(
        _file(
            "ai4i2020.csv",
            522_048,
            "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e",
        ),
    ),
)

_CMAPSS_WRAPPER_DIR = "6. Turbofan Engine Degradation Simulation Data Set"

NASA_CMAPSS = DatasetSpec(
    key="nasa_cmapss",
    name="NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set",
    origin=DataOrigin.SIMULATED,
    description=(
        "Run-to-failure multivariate time series for a fleet of turbofan engines, produced "
        "with NASA's C-MAPSS engine simulator. Four subsets (FD001-FD004) differ in the number "
        "of operating conditions and fault modes. Each row is one operating cycle of one "
        "engine: 3 operational settings and 21 sensor measurements, with sensor noise."
    ),
    intended_use=(
        "Remaining-useful-life (RUL) regression from sensor time series, and degradation / "
        "health-state modelling."
    ),
    landing_page=(
        "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/"
        "pcoe/pcoe-data-set-repository/"
    ),
    license="No explicit license (NASA Prognostics Center of Excellence public data repository)",
    license_notes=(
        "The archive ships no license file. It is published for public use by the NASA Ames "
        "Prognostics Center of Excellence, a US Government body. Publications using the data "
        "are asked to cite the reference below. Check NASA's terms before commercial "
        "redistribution."
    ),
    citation=(
        "A. Saxena, K. Goebel, D. Simon, and N. Eklund, 'Damage Propagation Modeling for "
        "Aircraft Engine Run-to-Failure Simulation', Proc. 1st Int. Conf. on Prognostics and "
        "Health Management (PHM08), Denver CO, Oct 2008."
    ),
    archive=ArchiveSpec(
        url=(
            "https://phm-datasets.s3.amazonaws.com/NASA/"
            "6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
        ),
        filename="6. Turbofan Engine Degradation Simulation Data Set.zip",
        sha256="c9c5dec12a945a82e8bb4446589d7fb3cc057b5e5d81fa1a12e25ee9912ad3b2",
        size_bytes=12_429_152,
    ),
    validator=validate_cmapss,
    inner_archives=(f"{_CMAPSS_WRAPPER_DIR}/CMAPSSData.zip",),
    files=(
        _file(
            "Damage Propagation Modeling.pdf",
            434_158,
            "e7aaef80c177333f400a4c1099fe76e67d244569b9397c937ec4cd3ed5b44a27",
        ),
        _file(
            "RUL_FD001.txt", 429, "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca"
        ),
        _file(
            "RUL_FD002.txt",
            1_110,
            "c851dd96a6ea6998d3c4a8f834d3c8013aa90e93a6ed950dc826ad0655b2906b",
        ),
        _file(
            "RUL_FD003.txt", 428, "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb"
        ),
        _file(
            "RUL_FD004.txt",
            1_084,
            "196b836b85a95ac7fdbbf29c5fdf1657382eafa445644d114ffaaf50dc2975e1",
        ),
        _file(
            "readme.txt", 2_442, "4f5270554b775c67e73aff383c5436fd329d6e4cc3d3a116913276fae511269b"
        ),
        _file(
            "test_FD001.txt",
            2_228_855,
            "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
        ),
        _file(
            "test_FD002.txt",
            5_734_587,
            "de7b5bf7e998a985c378488480528b7c02cff1406a46740def362dda8d9b4e02",
        ),
        _file(
            "test_FD003.txt",
            2_826_651,
            "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
        ),
        _file(
            "test_FD004.txt",
            6_957_759,
            "1dc675fff0624bac10786927c6715b37d1297657137400d2b1a3138d777a3ba5",
        ),
        _file(
            "train_FD001.txt",
            3_515_356,
            "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
        ),
        _file(
            "train_FD002.txt",
            9_082_480,
            "dac6c4dbc4e7c1bdeb5747da3d313d05c395bb99801b44a002b26a2ba13d788f",
        ),
        _file(
            "train_FD003.txt",
            4_213_862,
            "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
        ),
        _file(
            "train_FD004.txt",
            10_350_705,
            "27ef6160b6a1dcb2613a88de9c239f763b223f02cdc41dc5cdedc5dc189b6218",
        ),
    ),
)

FEMTO_ST = DatasetSpec(
    key="femto_st",
    name="FEMTO-ST PRONOSTIA Bearing Dataset (IEEE PHM 2012 Data Challenge)",
    origin=DataOrigin.EXPERIMENTAL,
    required=False,
    description=(
        "Accelerated run-to-failure tests of 17 ball bearings on the PRONOSTIA test rig at the "
        "FEMTO-ST Institute, under three operating conditions (speed and radial load). "
        "Horizontal and vertical vibration is sampled at 25.6 kHz for 0.1 s every 10 s; "
        "temperature at 10 Hz for most bearings. These are real measurements. Six bearings "
        "form the learning set; eleven test bearings are provided both truncated (Test_set) "
        "and recorded to failure (Full_Test_Set)."
    ),
    intended_use=(
        "Optional extension: bearing remaining-useful-life estimation and health-indicator "
        "construction from raw high-frequency vibration, on physical rather than simulated "
        "degradation."
    ),
    landing_page=(
        "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/"
        "pcoe/pcoe-data-set-repository/"
    ),
    license="No explicit license (FEMTO-ST Institute; mirrored by the NASA PCoE data repository)",
    license_notes=(
        "The archive ships no license file. The data was released by the FEMTO-ST Institute "
        "for the IEEE PHM 2012 Prognostic Challenge and is redistributed by the NASA "
        "Prognostics Center of Excellence. Use is conventionally research and education with "
        "citation of the reference below; confirm with FEMTO-ST before commercial use."
    ),
    citation=(
        "P. Nectoux, R. Gouriveau, K. Medjaher, E. Ramasso, B. Morello, N. Zerhouni, and "
        "C. Varnier, 'PRONOSTIA: An Experimental Platform for Bearings Accelerated Life Test', "
        "IEEE Int. Conf. on Prognostics and Health Management, Denver CO, 2012."
    ),
    archive=ArchiveSpec(
        url="https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip",
        filename="10. FEMTO Bearing.zip",
        sha256="e21bb22bd8d54fd18ebe98b4b4e094c0c40469bda19811a2a642d5cc84ebd81f",
        size_bytes=1_157_035_288,
    ),
    validator=validate_femto,
    inner_archives=("10. FEMTO Bearing/FEMTOBearingDataSet.zip",),
    expand=(
        # Test_set.zip also embeds byte-identical copies of the other two
        # archives (same CRC-32 and size); they are skipped, not extracted twice.
        InnerArchive("Test_set.zip", skip_members=("Training_set.zip", "Validation_Set.zip")),
        InnerArchive("Training_set.zip"),
        InnerArchive("Validation_Set.zip"),
    ),
)

DATASETS: dict[str, DatasetSpec] = {spec.key: spec for spec in (AI4I, NASA_CMAPSS, FEMTO_ST)}


def get_dataset(key: str) -> DatasetSpec:
    """Look up a dataset by key."""
    try:
        return DATASETS[key]
    except KeyError:
        known = ", ".join(sorted(DATASETS))
        raise UnknownDatasetError(f"Unknown dataset {key!r}. Known datasets: {known}") from None


def select_datasets(keys: list[str] | None, *, include_optional: bool) -> list[DatasetSpec]:
    """Resolve a CLI selection.

    Explicit ``keys`` are returned as given (optional or not). With no keys,
    every required dataset is selected, plus optional ones on request.
    """
    if keys:
        return [get_dataset(key) for key in dict.fromkeys(keys)]
    return [spec for spec in DATASETS.values() if spec.required or include_optional]
