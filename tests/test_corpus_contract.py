"""Focused DP1 regressions. Temporary synthetic PDFs only; no production writes."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from collections.abc import MutableMapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import fitz

from src.core.config import ConfigPaths, load_config
from src.rag import corpus_contract as cc

# ============================================================
# 1. SYNTHETIC SERIALIZATION HELPERS
# ============================================================


def json_bytes(obj):
    return (
        json.dumps(
            obj,
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode("utf-8")


def csv_bytes(rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out)

    writer.writerow(cc.HEADER)

    writer.writerows([r[k] for k in cc.HEADER] for r in rows)

    return out.getvalue().encode("utf-8")


# ============================================================
# 2. SYNTHETIC CORPUS FIXTURE
# ============================================================


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.repo = Path(self.temp.name).resolve()
        self.doc_id = "UNS_INF_L0199999"

        self.root = self.repo / cc.ROOT / self.doc_id

        self.root.mkdir(parents=True)

        self.artifacts = self.repo / cc.CONTRACT_DIR
        self.artifacts.mkdir()

        self.rows = []

        # Create one synthetic thesis with all six required PDF parts.
        for part, (filename, _, _) in cc.PARTS.items():
            with fitz.open() as pdf:
                pdf.new_page().insert_text(
                    (72, 72),
                    f"Synthetic {part}",
                )

                raw = pdf.tobytes()

            (self.root / filename).write_bytes(raw)

            row = dict.fromkeys(cc.HEADER, "")

            row.update(
                {
                    "Corpus Version": "Corpus v1",
                    "Freeze Release": cc.RELEASE,
                    "File ID": f"{self.doc_id}__{part}",
                    "Doc ID": self.doc_id,
                    "NIM": "L0199999",
                    "Source No Snapshot": "1",
                    "Part Type": part,
                    "Selection Role": "PRIMARY_V1",
                    "Requirement Role": "CORE_INDEXED",
                    "Indexing Policy": "INDEXED",
                    "Canonical Filename": filename,
                    "Corpus Relative Path": f"{self.doc_id}/{filename}",
                    "Treatment": "ORIGINAL_RETAINED",
                    "Effective SHA256": cc.sha256(raw),
                    "Effective Bytes": str(len(raw)),
                    "Effective Pages": "1",
                    "QC Status": "PASS",
                    "Included Final": "YES",
                }
            )

            self.rows.append(row)

        self.manifest = csv_bytes(self.rows)

        inv = "\n".join(
            "|".join(
                r[k]
                for k in (
                    "File ID",
                    "Effective SHA256",
                    "Effective Pages",
                    "Effective Bytes",
                )
            )
            for r in sorted(
                self.rows,
                key=lambda r: r["File ID"],
            )
        )

        # Use a smaller explicit spec for synthetic tests only.
        self.spec = cc.CorpusSpec(
            cc.RELEASE,
            cc.sha256(self.manifest),
            "",
            "",
            cc.sha256(inv.encode()),
            1,
            6,
            sum(int(r["Effective Bytes"]) for r in self.rows),
            6,
        )

        # Synthetic metadata intentionally contains heterogeneous JSON values:
        # strings, integers, null values and nested dictionaries.
        record: dict[str, Any] = {key: "Synthetic" for key in cc.TEXT_FIELDS}

        record.update(
            doc_id=self.doc_id,
            nim="L0199999",
            source_no_snapshot=1,
            tahun=2026,
            source_row=6,
            pembimbing_2_raw="-",
            pembimbing_2=None,
            prodi="Informatika",
            fakultas="FATISDA",
            research_group="CSE",
            research_group_label=("Computational Science & Engineering (CSE)"),
            source_record_locator=("https://digilib.uns.ac.id/dokumen/detail/1"),
        )

        record["normalized"] = {k: cc._normalize(record[k]) for k in cc.NORMALIZED_FIELDS}

        self.records: dict[str, dict[str, Any]] = {self.doc_id: record}

        self.snapshot = json_bytes(self.records)

        self.meta: dict[str, Any] = {
            "schema_version": "metadata_snapshot_v1.0",
            "snapshot_version": "1.0",
            "corpus_release": cc.RELEASE,
            "manifest_sha256": self.spec.manifest_sha256,
            "effective_inventory_sha256": self.spec.effective_inventory_sha256,
            "snapshot_sha256": cc.sha256(self.snapshot),
            "snapshot_bytes": len(self.snapshot),
            "doc_count": 1,
            "file_count": 6,
            "research_group_mapping": cc.RG,
            "field_provenance": dict.fromkeys(
                cc.RECORD_KEYS,
                "Synthetic",
            ),
            "abstract_policy": ("Metadata only; not automatically indexed as core narrative"),
            "snapshot_created_at": "2026-12-10T00:00:00+00:00",
            "source": {
                "workbook_id": cc.WORKBOOK_ID,
                "live_read_verified_at_utc": "2026-12-09T00:00:00Z",
                "ledger_modified_time_observed": "2026-12-06T00:00:00Z",
            },
        }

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
            self.meta["source"][name] = {
                "sheet": sheet,
                "sheet_id": gid,
                "range": bounds,
                "raw_export_sha256": "a" * 64,
                "header": ["Synthetic"],
                "live_range_fnv64_utf16": "a" * 16,
            }

        self.spec = replace(
            self.spec,
            metadata_snapshot_sha256=cc.sha256(self.snapshot),
            metadata_meta_sha256=cc.sha256(json_bytes(self.meta)),
        )

        for filename, raw in zip(
            cc.ARTIFACTS,
            (
                self.manifest,
                self.snapshot,
                json_bytes(self.meta),
            ),
            strict=True,
        ):
            (self.artifacts / filename).write_bytes(raw)

    def contract(self):
        return cc.load_contract(
            self.repo,
            self.spec,
        )

    def parse_changed_manifest(self):
        """Recompute synthetic hash to reach structural validation."""
        raw = csv_bytes(self.rows)

        return cc.parse_manifest(
            raw,
            replace(
                self.spec,
                manifest_sha256=cc.sha256(raw),
            ),
        )

    def parse_changed_snapshot(self):
        """Recompute synthetic artifact hashes without changing real artifacts."""
        raw = json_bytes(self.records)

        meta = json_bytes(
            self.meta
            | {
                "snapshot_sha256": cc.sha256(raw),
                "snapshot_bytes": len(raw),
            }
        )

        spec = replace(
            self.spec,
            metadata_snapshot_sha256=cc.sha256(raw),
            metadata_meta_sha256=cc.sha256(meta),
        )

        return cc.parse_snapshot(
            raw,
            meta,
            spec,
            self.contract().files,
        )

    # ========================================================
    # 3. POSITIVE CASE
    # ========================================================

    def test_valid_artifacts_and_physical(self):
        contract = self.contract()

        self.assertEqual(
            len(contract.metadata),
            1,
        )

        self.assertEqual(
            [f.file_id for f in contract.files],
            sorted(f.file_id for f in contract.files),
        )

        self.assertEqual(
            cc.validate_physical(self.repo, contract),
            {
                "files": 6,
                "bytes": self.spec.expected_bytes,
                "pages": 6,
                "narasi": 5,
                "sitasi": 1,
            },
        )

        # Deliberately attempt mutation to verify runtime immutability.
        # The cast is limited to this negative test and does not change the object.
        record = cast(
            MutableMapping[str, Any],
            contract.metadata[self.doc_id],
        )

        with self.assertRaises(TypeError):
            record["tahun"] = 2020

    # ========================================================
    # 4. MANIFEST REGRESSION TESTS
    # ========================================================

    def test_manifest_hash(self):
        with self.assertRaisesRegex(
            cc.ContractError,
            "Manifest SHA",
        ):
            cc.parse_manifest(
                self.manifest + b"\n",
                self.spec,
            )

    def test_duplicate_file_id(self):
        self.rows[1] = self.rows[0].copy()

        with self.assertRaisesRegex(
            cc.ContractError,
            "Duplicate",
        ):
            self.parse_changed_manifest()

    def test_path_traversal(self):
        self.rows[0]["Corpus Relative Path"] = "../bab_1.pdf"

        with self.assertRaisesRegex(
            cc.ContractError,
            "canonical path",
        ):
            self.parse_changed_manifest()

    def test_wrong_release(self):
        self.rows[0]["Freeze Release"] = "other"

        with self.assertRaisesRegex(
            cc.ContractError,
            "eligibility",
        ):
            self.parse_changed_manifest()

    def test_missing_part(self):
        self.rows.pop()

        with self.assertRaisesRegex(
            cc.ContractError,
            "file count",
        ):
            self.parse_changed_manifest()

    def test_inventory_fingerprint(self):
        with self.assertRaisesRegex(
            cc.ContractError,
            "inventory SHA",
        ):
            cc.parse_manifest(
                self.manifest,
                replace(
                    self.spec,
                    effective_inventory_sha256="0" * 64,
                ),
            )

    # ========================================================
    # 5. SNAPSHOT AND PROVENANCE REGRESSION TESTS
    # ========================================================

    def test_snapshot_hash(self):
        with self.assertRaisesRegex(
            cc.ContractError,
            "Snapshot SHA",
        ):
            cc.parse_snapshot(
                self.snapshot + b"\n",
                json_bytes(self.meta),
                self.spec,
                self.contract().files,
            )

    def test_meta_hash(self):
        with self.assertRaisesRegex(
            cc.ContractError,
            "meta SHA",
        ):
            cc.parse_snapshot(
                self.snapshot,
                json_bytes(self.meta) + b"\n",
                self.spec,
                self.contract().files,
            )

    def test_wrong_schema(self):
        self.meta["schema_version"] = "unknown"

        with self.assertRaisesRegex(
            cc.ContractError,
            "provenance",
        ):
            self.parse_changed_snapshot()

    def test_invalid_workbook_source(self):
        """Reject missing or malformed Workbook provenance objects."""
        for value in (None, [], "invalid", {}):
            with self.subTest(value=value):
                self.meta["source"] = value

                with self.assertRaisesRegex(
                    cc.ContractError,
                    "Workbook provenance mismatch",
                ):
                    self.parse_changed_snapshot()

    def test_invalid_sheet_provenance(self):
        """Reject missing or malformed sheet-level provenance objects."""
        for value in (None, [], "invalid", {}):
            with self.subTest(value=value):
                self.meta["source"]["collection"] = value

                with self.assertRaisesRegex(
                    cc.ContractError,
                    "Invalid source provenance: collection",
                ):
                    self.parse_changed_snapshot()

    def test_missing_doc(self):
        self.records.clear()

        with self.assertRaisesRegex(
            cc.ContractError,
            "membership",
        ):
            self.parse_changed_snapshot()

    def test_wrong_nim(self):
        self.records[self.doc_id]["nim"] = "L0199998"

        with self.assertRaisesRegex(
            cc.ContractError,
            "identity",
        ):
            self.parse_changed_snapshot()

    def test_invalid_normalization(self):
        self.records[self.doc_id]["normalized"]["penulis"] = "changed"

        with self.assertRaisesRegex(
            cc.ContractError,
            "Normalized",
        ):
            self.parse_changed_snapshot()

    def test_invalid_supervisor_null(self):
        self.records[self.doc_id]["pembimbing_2"] = "-"

        with self.assertRaisesRegex(
            cc.ContractError,
            "Supervisor",
        ):
            self.parse_changed_snapshot()

    def test_duplicate_json_key(self):
        with self.assertRaisesRegex(
            cc.ContractError,
            "Duplicate JSON",
        ):
            cc._json(b'{"doc": 1, "doc": 2}')

    def test_extra_contract_artifact(self):
        (self.artifacts / "extra.txt").write_text(
            "synthetic",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(
            cc.ContractError,
            "directory membership",
        ):
            self.contract()

    # ========================================================
    # 6. PHYSICAL CORPUS REGRESSION TESTS
    # ========================================================

    def test_missing_pdf(self):
        (self.root / "bab_1.pdf").rename(self.repo / "missing.pdf")

        with self.assertRaisesRegex(
            cc.ContractError,
            "Missing/unexpected core",
        ):
            cc.validate_physical(
                self.repo,
                self.contract(),
            )

    def test_extra_pdf(self):
        (self.root / "extra.pdf").write_bytes(b"synthetic")

        with self.assertRaisesRegex(
            cc.ContractError,
            "Missing/unexpected core",
        ):
            cc.validate_physical(
                self.repo,
                self.contract(),
            )

    def test_extra_non_pdf(self):
        (self.root / "extra.txt").write_text(
            "synthetic",
            encoding="utf-8",
        )

        with self.assertRaisesRegex(
            cc.ContractError,
            "Missing/unexpected core",
        ):
            cc.validate_physical(
                self.repo,
                self.contract(),
            )

    def test_size_mismatch(self):
        (self.root / "bab_1.pdf").write_bytes(b"short")

        with self.assertRaisesRegex(
            cc.ContractError,
            "Size mismatch",
        ):
            cc.validate_physical(
                self.repo,
                self.contract(),
            )

    def test_hash_mismatch_same_size(self):
        path = self.root / "bab_1.pdf"
        raw = path.read_bytes()

        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])

        with self.assertRaisesRegex(
            cc.ContractError,
            "PDF SHA",
        ):
            cc.validate_physical(
                self.repo,
                self.contract(),
            )

    def test_page_mismatch(self):
        contract = self.contract()

        first = replace(
            contract.files[0],
            effective_pages=2,
        )

        altered = replace(
            contract,
            files=(
                first,
                *contract.files[1:],
            ),
        )

        with self.assertRaisesRegex(
            cc.ContractError,
            "page count",
        ):
            cc.validate_physical(
                self.repo,
                altered,
            )

    def test_corrupt_pdf(self):
        contract = self.contract()
        first = contract.files[0]

        raw = b"not a PDF"

        (self.repo / cc.ROOT / first.corpus_relative_path).write_bytes(raw)

        altered = replace(
            first,
            effective_sha256=cc.sha256(raw),
            effective_bytes=len(raw),
        )

        with self.assertRaisesRegex(
            cc.ContractError,
            "PDF open/page validation failed",
        ):
            cc.validate_physical(
                self.repo,
                replace(
                    contract,
                    files=(
                        altered,
                        *contract.files[1:],
                    ),
                ),
            )

    def test_extra_doc_directory(self):
        (self.repo / cc.ROOT / "UNS_INF_L0199998").mkdir()

        with self.assertRaisesRegex(
            cc.ContractError,
            "Missing/unexpected corpus directory",
        ):
            cc.validate_physical(
                self.repo,
                self.contract(),
            )

    # ========================================================
    # 7. FILESYSTEM ALIAS REGRESSION TESTS
    # ========================================================

    def test_hardlink_rejected(self):
        with patch.object(Path, "lstat") as lstat:
            lstat.return_value.st_mode = 0o100644
            lstat.return_value.st_file_attributes = 0
            lstat.return_value.st_nlink = 2

            with self.assertRaisesRegex(
                cc.ContractError,
                "Hard-linked",
            ):
                cc._safe_entry(
                    self.root / "bab_1.pdf",
                    directory=False,
                )

    def test_symlink_rejected(self):
        # Windows may forbid creating symlinks.
        # Simulate the filesystem stat for a portable unit test.
        with patch.object(Path, "lstat") as lstat:
            lstat.return_value.st_mode = 0o120777

            with self.assertRaisesRegex(
                cc.ContractError,
                "Symlink",
            ):
                cc._safe_entry(
                    self.root,
                    directory=True,
                )

    def test_windows_reparse_rejected(self):
        with patch.object(Path, "lstat") as lstat:
            lstat.return_value.st_mode = 0o040755
            lstat.return_value.st_file_attributes = 0x400

            with self.assertRaisesRegex(
                cc.ContractError,
                "Reparse",
            ):
                cc._safe_entry(
                    self.root,
                    directory=True,
                )


# ============================================================
# 8. CONFIGURATION COMPATIBILITY REGRESSIONS
# ============================================================


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(__file__).resolve().parents[1]
        self.base = self.repo / "configs/base.yaml"
        self.manifest = self.repo / "configs/corpus_v1.yaml"

    def test_legacy_config_unchanged(self):
        cfg = load_config(
            self.repo / "configs/v3.yaml",
            self.base,
        )

        paths = ConfigPaths.from_cfg(cfg)

        self.assertEqual(
            paths.data_raw_dir,
            Path("data_raw"),
        )

        self.assertEqual(
            paths.persist_dir,
            Path("data_index/chroma"),
        )

    def test_manifest_legacy_loader_blocked(self):
        with self.assertRaisesRegex(
            ValueError,
            "preflight-only",
        ):
            load_config(
                self.manifest,
                self.base,
            )

    def test_manifest_preflight_only(self):
        cfg = load_config(
            self.manifest,
            self.base,
            allow_manifest_preflight=True,
        )

        spec = cc.CorpusSpec.from_cfg(cfg)

        self.assertEqual(
            (
                spec.expected_docs,
                spec.expected_files,
            ),
            (100, 600),
        )

        with self.assertRaisesRegex(
            ValueError,
            "preflight-only",
        ):
            ConfigPaths.from_cfg(cfg)

    def test_reject_invalid_corpus_object(self):
        """Reject absent or non-dictionary corpus configurations."""
        cases = (
            {},
            {"corpus": None},
            {"corpus": []},
            {"corpus": "manifest"},
        )

        for cfg in cases:
            with self.subTest(cfg=cfg):
                with self.assertRaisesRegex(
                    cc.ContractError,
                    "Missing corpus configuration",
                ):
                    cc.CorpusSpec.from_cfg(cfg)

    def test_reject_legacy_root(self):
        cfg = load_config(
            self.manifest,
            self.base,
            allow_manifest_preflight=True,
        )

        cfg["corpus"]["root"] = "data_raw"

        with self.assertRaisesRegex(
            cc.ContractError,
            "paths",
        ):
            cc.CorpusSpec.from_cfg(cfg)

    def test_reject_legacy_index(self):
        cfg = load_config(
            self.manifest,
            self.base,
            allow_manifest_preflight=True,
        )

        cfg["index"]["persist_dir"] = "data_index/chroma"

        with self.assertRaisesRegex(
            cc.ContractError,
            "index namespace",
        ):
            cc.CorpusSpec.from_cfg(cfg)

    def test_reject_unknown_mode(self):
        with self.assertRaisesRegex(
            ValueError,
            "Invalid corpus.mode",
        ):
            ConfigPaths.from_cfg({"corpus": {"mode": "unknown"}})


if __name__ == "__main__":
    unittest.main()
