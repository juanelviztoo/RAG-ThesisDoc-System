"""DP1: read-only manifest/snapshot contract and physical PDF preflight.

No ingestion, embedding, text extraction, network, index access or artifact writes.
The accepted YAML is the trust anchor for the exact artifact bytes. DP2 must
revalidate inputs before building an index; preflight is not a filesystem lock.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import stat
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping
from urllib.parse import urlsplit

from src.core.config import load_config

# ============================================================
# 1. FROZEN CORPUS CONTRACT CONSTANTS
# ============================================================

RELEASE = "corpus-v1.0-frozen-20261206"

HEADER = tuple(
    "Corpus Version|Freeze Release|Freeze Timestamp|File ID|Doc ID|NIM|"
    "Source No Snapshot|Part Type|Selection Role|Requirement Role|Indexing Policy|"
    "Canonical Filename|Corpus Relative Path|Raw Relative Path|Planned Relative Path|"
    "Treatment|Source SHA256|Effective SHA256|Source Bytes|Effective Bytes|"
    "Source Pages|Effective Pages|Historical Source Hash Recorded|Source Evidence|"
    "Historical Source Path|OCR Execution Archive|OCR Action|Replacement Of Doc ID|"
    "Structure Override Applied|QC Spec Version|QC Status|Included Final|"
    "Local Binary Verification|Independent Evidence Reconciliation".split("|")
)

PARTS = MappingProxyType(
    {
        "BAB_1": ("bab_1.pdf", "narasi", "BAB_I"),
        "BAB_2": ("bab_2.pdf", "narasi", "BAB_II"),
        "BAB_3": ("bab_3.pdf", "narasi", "BAB_III"),
        "BAB_4": ("bab_4.pdf", "narasi", "BAB_IV"),
        "BAB_5": ("bab_5.pdf", "narasi", "BAB_V"),
        "DAFTAR_PUSTAKA": ("daftar_pustaka.pdf", "sitasi", "DAFTAR_PUSTAKA"),
    }
)

RG = {
    "Computational Science & Engineering (CSE)": "CSE",
    "Intelligent Systems and Humanized Computing (ISHC)": "ISHC",
    "Computer Networks and Security (CNS)": "CNS",
    "Data, Information and Knowledge Engineering (DIKE)": "DIKE",
}

WORKBOOK_ID = "1q0I3nOCq4obRbmY9Ff7RbvpYc57Te5OCtFOZ4dgum1o"

ROOT = "data_final/corpus_v1"
CONTRACT_DIR = "data_final/corpus_v1_contract"

ARTIFACTS = (
    "corpus_manifest_v1.csv",
    "metadata_snapshot_v1.json",
    "metadata_snapshot_meta.json",
)

TEXT_FIELDS = (
    "abstract",
    "abstract_source",
    "doc_id",
    "fakultas",
    "judul",
    "keywords",
    "nim",
    "pembimbing_1",
    "pembimbing_2_raw",
    "penulis",
    "prodi",
    "research_group",
    "research_group_label",
    "source_record_locator",
    "subfield",
)

NORMALIZED_FIELDS = (
    "penulis",
    "pembimbing_1",
    "pembimbing_2",
    "prodi",
)

RECORD_KEYS = set(TEXT_FIELDS) | {
    "normalized",
    "pembimbing_2",
    "source_no_snapshot",
    "source_row",
    "tahun",
}


# ============================================================
# 2. VALIDATION AND SERIALIZATION HELPERS
# ============================================================


class ContractError(ValueError):
    """Invalid input: stop before any downstream operation."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def valid_sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def positive(value: Any, label: str) -> int:
    require(type(value) is int and value > 0, f"Invalid integer: {label}")
    return value


def csv_int(value: str, label: str) -> int:
    require(
        re.fullmatch(r"[1-9][0-9]*", value) is not None,
        f"Invalid integer: {label}",
    )
    return int(value)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}

    for key, value in pairs:
        require(key not in out, "Duplicate JSON key")
        out[key] = value

    return out


def _reject_constant(value: str) -> Any:
    raise ContractError(f"Invalid JSON constant: {value}")


def _json(raw: bytes) -> dict[str, Any]:
    data = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )

    require(isinstance(data, dict), "Expected JSON object")

    canonical = (
        json.dumps(
            data,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")

    require(raw == canonical, "JSON serialization mismatch")

    return data


def _normalize(value: str | None) -> str | None:
    return (
        None if value is None else " ".join(unicodedata.normalize("NFC", value).casefold().split())
    )


# ============================================================
# 3. FILESYSTEM AND PATH CONTAINMENT
# ============================================================


def _safe_entry(path: Path, *, directory: bool) -> None:
    """Reject symlinks and Windows reparse points (including junctions)."""
    info = path.lstat()

    require(
        not stat.S_ISLNK(info.st_mode),
        f"Symlink rejected: {path.name}",
    )

    require(
        not getattr(info, "st_file_attributes", 0) & 0x400,
        f"Reparse point rejected: {path.name}",
    )

    kind = stat.S_ISDIR if directory else stat.S_ISREG

    require(
        kind(info.st_mode),
        f"Unexpected filesystem entry type: {path.name}",
    )

    if not directory:
        require(
            info.st_nlink == 1,
            f"Hard-linked file rejected: {path.name}",
        )


def _contained(repo: Path, relative: str, *, directory: bool) -> Path:
    """Only canonical POSIX relative segments; verify each ancestor without following links."""
    parts = relative.split("/")

    require(
        all(re.fullmatch(r"[A-Za-z0-9_.-]+", p) and p not in {".", ".."} for p in parts),
        "Unsafe relative path",
    )

    path = repo

    for i, part in enumerate(parts):
        path = path / part
        _safe_entry(
            path,
            directory=directory or i < len(parts) - 1,
        )

    require(
        path.resolve(strict=True) == path and path.is_relative_to(repo),
        "Resolved path escaped or aliases canonical path",
    )

    return path


def _read(path: Path, expected_bytes: int | None = None) -> bytes:
    _safe_entry(path, directory=False)
    before = path.stat()

    if expected_bytes is not None:
        require(
            before.st_size == expected_bytes,
            f"Size mismatch: {path.parent.name}/{path.name}",
        )

    raw = path.read_bytes()

    _safe_entry(path, directory=False)
    after = path.stat()

    def identity(s: Any) -> tuple[int, ...]:
        return (
            s.st_dev,
            s.st_ino,
            s.st_size,
            s.st_mtime_ns,
            s.st_ctime_ns,
        )

    require(
        identity(before) == identity(after) and len(raw) == before.st_size,
        f"File changed during read: {path.name}",
    )

    return raw


# ============================================================
# 4. TYPED CORPUS CONTRACT
# ============================================================


@dataclass(frozen=True)
class CorpusSpec:
    release: str
    manifest_sha256: str
    metadata_snapshot_sha256: str
    metadata_meta_sha256: str
    effective_inventory_sha256: str
    expected_docs: int
    expected_files: int
    expected_bytes: int
    expected_pages: int

    @classmethod
    def from_cfg(cls, cfg: Mapping[str, Any]) -> CorpusSpec:
        """Validate the approved production configuration; no implicit legacy paths."""
        c = cfg.get("corpus")

        # Explicit type narrowing for static analysis and fail-closed validation.
        if not isinstance(c, dict):
            raise ContractError("Missing corpus configuration")

        paths = {
            "mode": "manifest",
            "root": ROOT,
            "manifest_path": f"{CONTRACT_DIR}/{ARTIFACTS[0]}",
            "metadata_snapshot_path": f"{CONTRACT_DIR}/{ARTIFACTS[1]}",
            "metadata_meta_path": f"{CONTRACT_DIR}/{ARTIFACTS[2]}",
        }

        require(
            set(c) == set(paths) | set(cls.__dataclass_fields__),
            "Unexpected corpus config keys",
        )

        require(
            all(c.get(k) == v for k, v in paths.items()),
            "Invalid corpus mode or paths",
        )

        spec = cls(**{k: c[k] for k in cls.__dataclass_fields__})

        require(
            spec.release == RELEASE,
            "Unsupported corpus release",
        )

        for name in (
            "manifest_sha256",
            "metadata_snapshot_sha256",
            "metadata_meta_sha256",
            "effective_inventory_sha256",
        ):
            require(
                valid_sha(getattr(spec, name)),
                f"Invalid config hash: {name}",
            )

        expected = (100, 600, 404712457, 5912)

        actual = tuple(
            positive(getattr(spec, k), k)
            for k in (
                "expected_docs",
                "expected_files",
                "expected_bytes",
                "expected_pages",
            )
        )

        require(
            actual == expected,
            "Frozen production totals mismatch",
        )

        index = cfg.get("index")

        require(
            isinstance(index, dict)
            and index.get("persist_dir") == "data_index/corpus_v1"
            and index.get("collections")
            == {
                "narasi": "skripsi_corpus_v1_narasi",
                "sitasi": "skripsi_corpus_v1_sitasi",
            },
            "Invalid reserved index namespace",
        )

        return spec


@dataclass(frozen=True)
class CorpusFile:
    file_id: str
    doc_id: str
    nim: str
    source_no_snapshot: int
    part_type: str
    corpus_relative_path: str
    effective_sha256: str
    effective_bytes: int
    effective_pages: int
    treatment: str
    stream: str
    bab_label: str


@dataclass(frozen=True)
class CorpusContract:
    spec: CorpusSpec
    files: tuple[CorpusFile, ...]
    metadata: Mapping[str, Mapping[str, Any]]


# ============================================================
# 5. CANONICAL MANIFEST VALIDATION
# ============================================================


def parse_manifest(
    raw: bytes,
    spec: CorpusSpec,
) -> tuple[CorpusFile, ...]:
    require(
        sha256(raw) == spec.manifest_sha256,
        "Manifest SHA-256 mismatch",
    )

    rows = list(
        csv.reader(
            io.StringIO(raw.decode("utf-8-sig"), newline=""),
            strict=True,
        )
    )

    require(
        bool(rows) and tuple(rows[0]) == HEADER,
        "Manifest header mismatch",
    )

    require(
        len(rows) == spec.expected_files + 1,
        "Manifest file count mismatch",
    )

    files = []
    parts: dict[str, list[str]] = defaultdict(list)
    docs: dict[str, tuple[str, int]] = {}

    for row in rows[1:]:
        require(
            len(row) == len(HEADER),
            "Manifest row width mismatch",
        )

        # Manifest fields are dynamically addressed by string keys.
        r: dict[str, str] = {key: value for key, value in zip(HEADER, row, strict=True)}

        doc, nim, part = (
            r["Doc ID"],
            r["NIM"],
            r["Part Type"],
        )

        require(
            re.fullmatch(r"[A-Z][0-9]+", nim) is not None and doc == f"UNS_INF_{nim}",
            "Invalid canonical Doc ID/NIM",
        )

        fid = r["File ID"]

        require(
            part in PARTS and fid == f"{doc}__{part}",
            "Invalid canonical File ID/part",
        )

        filename, stream, bab = PARTS[part]
        path = r["Corpus Relative Path"]

        require(
            r["Canonical Filename"] == filename and path == f"{doc}/{filename}",
            f"Invalid canonical path: {fid}",
        )

        flags = {
            "Corpus Version": "Corpus v1",
            "Freeze Release": spec.release,
            "Selection Role": "PRIMARY_V1",
            "Requirement Role": "CORE_INDEXED",
            "Indexing Policy": "INDEXED",
            "QC Status": "PASS",
            "Included Final": "YES",
        }

        require(
            all(r[k] == v for k, v in flags.items()),
            f"Manifest eligibility mismatch: {fid}",
        )

        require(
            valid_sha(r["Effective SHA256"]),
            f"Invalid effective SHA: {fid}",
        )

        require(
            r["Treatment"] in {"ORIGINAL_RETAINED", "OCR_DERIVED"},
            "Invalid treatment",
        )

        no = csv_int(r["Source No Snapshot"], fid)

        require(
            docs.setdefault(doc, (nim, no)) == (nim, no),
            f"Doc identity mismatch: {doc}",
        )

        parts[doc].append(part)

        files.append(
            CorpusFile(
                fid,
                doc,
                nim,
                no,
                part,
                path,
                r["Effective SHA256"],
                csv_int(r["Effective Bytes"], fid),
                csv_int(r["Effective Pages"], fid),
                r["Treatment"],
                stream,
                bab,
            )
        )

    # Each file identity, path and effective hash must be unique.
    for values in (
        [f.file_id for f in files],
        [f.corpus_relative_path.casefold() for f in files],
        [f.effective_sha256 for f in files],
    ):
        require(
            len(set(values)) == len(files),
            "Duplicate file identity/path/effective SHA",
        )

    require(
        len(docs) == spec.expected_docs
        and len(set(docs.values())) == spec.expected_docs
        and len({v[1] for v in docs.values()}) == spec.expected_docs,
        "Document identity cardinality mismatch",
    )

    require(
        all(Counter(p) == Counter(PARTS.keys()) for p in parts.values()),
        "Each document must have exactly six distinct parts",
    )

    require(
        sum(f.effective_bytes for f in files) == spec.expected_bytes
        and sum(f.effective_pages for f in files) == spec.expected_pages,
        "Manifest totals mismatch",
    )

    # Deterministic order independent of directory enumeration.
    ordered = tuple(sorted(files, key=lambda f: f.file_id))

    # Preserve the frozen inventory serialization protocol.
    inventory = "\n".join(
        f"{f.file_id}|{f.effective_sha256}|" f"{f.effective_pages}|{f.effective_bytes}"
        for f in ordered
    )

    require(
        sha256(inventory.encode("utf-8")) == spec.effective_inventory_sha256,
        "Effective inventory SHA-256 mismatch",
    )

    return ordered


# ============================================================
# 6. AUTHORITATIVE METADATA SNAPSHOT VALIDATION
# ============================================================


def parse_snapshot(
    raw: bytes,
    meta_raw: bytes,
    spec: CorpusSpec,
    files: tuple[CorpusFile, ...],
) -> Mapping[str, Mapping[str, Any]]:
    require(
        sha256(raw) == spec.metadata_snapshot_sha256,
        "Snapshot SHA-256 mismatch",
    )

    require(
        sha256(meta_raw) == spec.metadata_meta_sha256,
        "Snapshot meta SHA-256 mismatch",
    )

    records, meta = _json(raw), _json(meta_raw)

    expected = {
        "schema_version": "metadata_snapshot_v1.0",
        "snapshot_version": "1.0",
        "corpus_release": spec.release,
        "manifest_sha256": spec.manifest_sha256,
        "effective_inventory_sha256": spec.effective_inventory_sha256,
        "snapshot_sha256": spec.metadata_snapshot_sha256,
        "snapshot_bytes": len(raw),
        "doc_count": spec.expected_docs,
        "file_count": spec.expected_files,
    }

    require(
        all(type(meta.get(k)) is type(v) and meta[k] == v for k, v in expected.items()),
        "Snapshot provenance/release/count mismatch",
    )

    require(
        meta.get("research_group_mapping") == RG,
        "Research group mapping mismatch",
    )

    require(
        isinstance(meta.get("field_provenance"), dict)
        and set(meta["field_provenance"]) == RECORD_KEYS,
        "Field provenance schema mismatch",
    )

    require(
        all(isinstance(v, str) and v.strip() for v in meta["field_provenance"].values()),
        "Empty field provenance",
    )

    require(
        meta.get("abstract_policy") == "Metadata only; not automatically indexed as core narrative",
        "Abstract policy mismatch",
    )

    source = meta.get("source")

    # Validate the source object before accessing its metadata fields.
    if not isinstance(source, dict) or source.get("workbook_id") != WORKBOOK_ID:
        raise ContractError("Workbook provenance mismatch")

    for name, sheet, gid, bounds in (
        (
            "collection",
            "Corpus Collection v1",
            1837437404,
            "B5:Y105",
        ),
        (
            "file_ledger",
            "Corpus v1 - File Manifest",
            615447072,
            "B5:AC605",
        ),
    ):
        entry = source.get(name)

        # Reject invalid sheet provenance and narrow the object type.
        if (
            not isinstance(entry, dict)
            or entry.get("sheet") != sheet
            or entry.get("sheet_id") != gid
            or entry.get("range") != bounds
            or not valid_sha(entry.get("raw_export_sha256"))
        ):
            raise ContractError(f"Invalid source provenance: {name}")

        require(
            isinstance(entry.get("header"), list)
            and bool(entry["header"])
            and re.fullmatch(
                r"[0-9a-f]{16}",
                str(entry.get("live_range_fnv64_utf16")),
            )
            is not None,
            f"Invalid source header/fingerprint: {name}",
        )

    for value in (
        meta.get("snapshot_created_at"),
        source.get("live_read_verified_at_utc"),
        source.get("ledger_modified_time_observed"),
    ):
        require(
            isinstance(value, str) and datetime.fromisoformat(value).utcoffset() is not None,
            "Invalid provenance timestamp",
        )

    identities = {f.doc_id: (f.nim, f.source_no_snapshot) for f in files}

    require(
        set(records) == set(identities) and len(records) == spec.expected_docs,
        "Snapshot exact Doc ID membership mismatch",
    )

    result = {}
    rows = set()

    for doc, r in sorted(records.items()):
        require(
            isinstance(r, dict) and set(r) == RECORD_KEYS,
            f"Invalid snapshot fields: {doc}",
        )

        require(
            all(isinstance(r[k], str) and r[k].strip() for k in TEXT_FIELDS),
            f"Missing/non-string metadata: {doc}",
        )

        no = positive(r["source_no_snapshot"], doc)
        year = positive(r["tahun"], doc)
        row = positive(r["source_row"], doc)

        require(
            r["doc_id"] == doc and (r["nim"], no) == identities[doc],
            f"Snapshot identity mismatch: {doc}",
        )

        require(
            2015 <= year <= 2026 and 6 <= row <= 105 and row not in rows,
            f"Year/source row mismatch: {doc}",
        )

        rows.add(row)

        require(
            r["prodi"] == "Informatika"
            and r["fakultas"] in {"FMIPA", "FATISDA"}
            and RG.get(r["research_group_label"]) == r["research_group"],
            f"Metadata domain mismatch: {doc}",
        )

        # Preserve authoritative raw values and explicit null semantics.
        p2 = None if r["pembimbing_2_raw"] == "-" else r["pembimbing_2_raw"]

        require(
            r["pembimbing_1"].strip() != "-" and r["pembimbing_2"] == p2,
            f"Supervisor null policy mismatch: {doc}",
        )

        url = urlsplit(r["source_record_locator"].strip())

        require(
            url.scheme == "https" and url.netloc == "digilib.uns.ac.id" and bool(url.path),
            f"Invalid source locator: {doc}",
        )

        require(
            r["normalized"] == {k: _normalize(r[k]) for k in NORMALIZED_FIELDS},
            f"Normalized fields mismatch: {doc}",
        )

        result[doc] = MappingProxyType(r | {"normalized": MappingProxyType(r["normalized"])})

    return MappingProxyType(result)


# ============================================================
# 7. CORPUS CONTRACT LOADER
# ============================================================


def load_contract(
    repo: Path,
    spec: CorpusSpec,
) -> CorpusContract:
    """Load only the three approved artifacts, without consulting physical PDFs."""
    repo = repo.resolve(strict=True)

    root = _contained(
        repo,
        CONTRACT_DIR,
        directory=True,
    )

    require(
        {p.name for p in root.iterdir()} == set(ARTIFACTS),
        "Contract directory membership mismatch",
    )

    manifest, snapshot, meta = (
        _read(
            _contained(
                repo,
                f"{CONTRACT_DIR}/{name}",
                directory=False,
            )
        )
        for name in ARTIFACTS
    )

    files = parse_manifest(manifest, spec)
    metadata = parse_snapshot(snapshot, meta, spec, files)

    # Production-only distribution checks.
    # Synthetic unit tests use a smaller explicitly constructed spec.
    if spec.expected_docs == 100:
        require(
            Counter(f.treatment for f in files)
            == {
                "ORIGINAL_RETAINED": 584,
                "OCR_DERIVED": 16,
            },
            "Frozen treatment distribution mismatch",
        )

        require(
            Counter(r["research_group"] for r in metadata.values())
            == {
                "CSE": 41,
                "ISHC": 23,
                "CNS": 22,
                "DIKE": 14,
            },
            "Frozen research group distribution mismatch",
        )

        require(
            sum(r["pembimbing_2"] is None for r in metadata.values()) == 15,
            "Frozen supervisor II null count mismatch",
        )

    return CorpusContract(spec, files, metadata)


# ============================================================
# 8. READ-ONLY PHYSICAL CORPUS VALIDATION
# ============================================================


def _check_membership(
    actual: set[str],
    expected: set[str],
    label: str,
) -> None:
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)

    require(
        not missing and not extra,
        f"{label}; missing={len(missing)} {missing[:5]}; " f"extra={len(extra)} {extra[:5]}",
    )


def _inventory(
    repo: Path,
    contract: CorpusContract,
) -> None:
    """Audit exact directory and regular-file membership; never discover ingestion inputs here."""
    root = _contained(
        repo,
        ROOT,
        directory=True,
    )

    expected = {f.doc_id for f in contract.files}

    _check_membership(
        {p.name for p in root.iterdir()},
        expected,
        "Missing/unexpected corpus directory entries",
    )

    for doc in sorted(expected):
        directory = _contained(
            repo,
            f"{ROOT}/{doc}",
            directory=True,
        )

        _check_membership(
            {p.name for p in directory.iterdir()},
            {v[0] for v in PARTS.values()},
            f"Missing/unexpected core files: {doc}",
        )

        for path in directory.iterdir():
            _safe_entry(path, directory=False)


def read_verified_pdf(repo: Path, file: CorpusFile) -> bytes:
    """Return exact validated bytes; page count is checked by the consumer."""
    path = _contained(
        repo.resolve(strict=True),
        f"{ROOT}/{file.corpus_relative_path}",
        directory=False,
    )
    raw = _read(path, file.effective_bytes)

    require(
        sha256(raw) == file.effective_sha256,
        f"PDF SHA-256 mismatch: {file.file_id}",
    )

    return raw


def _pdf_pages(raw: bytes) -> int:
    import fitz  # PyMuPDF; imported only for physical validation.

    with fitz.open(stream=raw, filetype="pdf") as pdf:
        require(
            pdf.is_pdf and not pdf.needs_pass,
            "Not an openable unencrypted PDF",
        )
        return pdf.page_count


def validate_physical(
    repo: Path,
    contract: CorpusContract,
) -> dict[str, int]:
    """Verify every exact member, using the same bytes for hash and page count."""
    repo = repo.resolve(strict=True)

    _inventory(repo, contract)

    counts = Counter()

    for f in contract.files:
        raw = read_verified_pdf(repo, f)

        try:
            pages = _pdf_pages(raw)
        except Exception as exc:
            raise ContractError(f"PDF open/page validation failed: {f.file_id}") from exc

        require(
            pages == f.effective_pages,
            f"PDF page count mismatch: {f.file_id}",
        )

        counts.update(
            {
                "files": 1,
                "bytes": len(raw),
                "pages": pages,
                f.stream: 1,
            }
        )

    # Recheck membership after reading the exact manifest members.
    _inventory(repo, contract)

    require(
        (
            counts["files"],
            counts["bytes"],
            counts["pages"],
        )
        == (
            contract.spec.expected_files,
            contract.spec.expected_bytes,
            contract.spec.expected_pages,
        ),
        "Physical totals mismatch",
    )

    return dict(counts)


# ============================================================
# 9. CLI ENTRY POINT — PREFLIGHT ONLY
# ============================================================


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--repo",
        required=True,
        type=Path,
    )

    parser.add_argument(
        "--physical",
        action="store_true",
        help="Read all exact PDF bytes and page counts",
    )

    args = parser.parse_args()

    try:
        repo = args.repo.resolve(strict=True)

        require(
            repo == Path(__file__).resolve().parents[2],
            "Use the repository containing this module",
        )

        cfg = load_config(
            _contained(
                repo,
                "configs/corpus_v1.yaml",
                directory=False,
            ),
            _contained(
                repo,
                "configs/base.yaml",
                directory=False,
            ),
            allow_manifest_preflight=True,
        )

        spec = CorpusSpec.from_cfg(cfg)
        contract = load_contract(repo, spec)

        print(
            f"Artifact contract: PASS "
            f"({len(contract.metadata)} docs / "
            f"{len(contract.files)} files)"
        )

        print("Release:", spec.release)
        print("Manifest SHA256:", spec.manifest_sha256)
        print("Snapshot SHA256:", spec.metadata_snapshot_sha256)
        print("Snapshot meta SHA256:", spec.metadata_meta_sha256)
        print("Effective inventory SHA256:", spec.effective_inventory_sha256)

        if args.physical:
            print(
                "Physical inventory:",
                json.dumps(
                    validate_physical(repo, contract),
                    sort_keys=True,
                ),
            )

            print("DP1 PHYSICAL PREFLIGHT: PASS")
        else:
            print("Physical validation: NOT RUN")

        return 0

    except Exception as exc:
        print(
            f"DP1 PREFLIGHT: FAIL ({type(exc).__name__}): {exc}",
            file=sys.stderr,
        )

        return 2


if __name__ == "__main__":
    sys.exit(main())
