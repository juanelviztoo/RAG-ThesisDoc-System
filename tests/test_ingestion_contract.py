"""G2 tests: synthetic PDFs, fake stores, and a real ephemeral Chroma adapter."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import fitz
import test_corpus_contract as fixtures
from langchain_core.documents import Document

from src.rag import corpus_contract as cc
from src.rag import manifest_ingest as mi

# ============================================================
# 1. SYNTHETIC BACKEND WITH FAILURE INJECTION
# ============================================================


class MemoryBackend:
    """In-memory test double; never accesses a production index."""

    def __init__(self, fault: str = ""):
        self.dimension: int | None = 2
        self.fault = fault
        self.vector_hashes: dict[str, str] = {}

        self.rows: dict[str, list[Document]] = {s: [] for s in mi.STREAMS}

    def add(
        self,
        stream: str,
        chunks: Sequence[Document],
    ) -> None:
        if self.fault == "write":
            raise RuntimeError("Injected write failure")

        for chunk in chunks:
            self.vector_hashes[chunk.metadata["chunk_id"]] = mi.vector_digest([1.0, 0.0], 2)

        self.rows[stream].extend(
            Document(
                page_content=d.page_content,
                metadata=dict(d.metadata),
            )
            for d in chunks
        )

    def count(self, stream: str) -> int:
        return len(self.rows[stream])

    def read(self, stream: str) -> Iterable[Document]:
        rows = list(self.rows[stream])

        if stream == "narasi" and rows:
            if self.fault == "missing":
                rows.pop()

            elif self.fault == "duplicate":
                rows.append(rows[0])

            elif self.fault == "wrong_text":
                rows[0].page_content += " wrong"

            elif self.fault == "wrong_metadata":
                rows[0].metadata["tahun"] = 1900

            elif self.fault == "wrong_id":
                rows[0].metadata["chunk_id"] = "unexpected"

        yield from rows


# ============================================================
# 2. FIXTURE AND TEST HELPERS
# ============================================================


class IngestionTests(unittest.TestCase):
    def setUp(self):
        # Reuse DP1's proven six-part fixture.
        fixture = fixtures.ContractTests("test_valid_artifacts_and_physical")

        self.addCleanup(fixture.doCleanups)
        fixture.setUp()

        self.repo = fixture.repo
        self.contract = fixture.contract()

        self.cfg: dict[str, Any] = {
            "embeddings": dict(mi.EMBEDDINGS),
            "chunking": {s: dict(v) for s, v in mi.CHUNKING.items()},
        }

        self.file = next(f for f in self.contract.files if f.part_type == "BAB_1")

        self.record = self.contract.metadata[self.file.doc_id]

    def prepare(
        self,
        f: cc.CorpusFile,
    ) -> mi.PreparedFile:
        return mi.prepare_file(
            self.repo,
            f,
            self.contract.metadata[f.doc_id],
            self.cfg,
        )

    def rewrite_pdf(
        self,
        file: cc.CorpusFile,
        texts: list[str],
    ) -> cc.CorpusFile:
        """Replace bytes of a temporary synthetic PDF only."""
        path = self.repo / cc.ROOT / file.corpus_relative_path

        with fitz.open() as pdf:
            for text in texts:
                page = pdf.new_page()

                if text:
                    page.insert_text(
                        (72, 72),
                        text,
                    )

            raw = pdf.tobytes()

        path.write_bytes(raw)

        return replace(
            file,
            effective_sha256=cc.sha256(raw),
            effective_bytes=len(raw),
            effective_pages=len(texts),
        )

    def run_build(
        self,
        target: Path,
        backend: mi.Backend,
        final_check: Callable[[], None] = lambda: None,
    ) -> dict[str, Any]:
        return mi._run_build(
            target,
            {
                "scope": "synthetic",
                "collections": {
                    "narasi": "synthetic_narasi",
                    "sitasi": "synthetic_sitasi",
                },
                "doc_ids": sorted(self.contract.metadata),
                "file_ids": sorted(f.file_id for f in self.contract.files),
            },
            self.contract.files,
            self.contract.metadata,
            self.prepare,
            lambda _: backend,
            final_check,
        )

    # ========================================================
    # 3. IDENTITY, METADATA AND PAGE PROVENANCE
    # ========================================================

    def test_authoritative_metadata_and_deterministic_identity(self):
        one = self.prepare(self.file)
        two = self.prepare(self.file)

        self.assertEqual(
            [mi._chunk_digest(d) for d in one.chunks],
            [mi._chunk_digest(d) for d in two.chunks],
        )

        for d in one.chunks:
            m = d.metadata

            self.assertEqual(m["doc_id"], self.file.doc_id)
            self.assertEqual(m["file_id"], self.file.file_id)
            self.assertEqual(m["judul"], self.record["judul"])
            self.assertEqual(m["penulis"], self.record["penulis"])

            self.assertEqual(
                m["source_file"],
                self.file.corpus_relative_path,
            )

            self.assertEqual(
                m["routing_mode"],
                "manifest",
            )

            self.assertNotIn("abstract", m)

    def test_same_basename_across_theses(self):
        other_id = "UNS_INF_L0199998"

        other = replace(
            self.file,
            doc_id=other_id,
            nim="L0199998",
            file_id=f"{other_id}__BAB_1",
            corpus_relative_path=f"{other_id}/bab_1.pdf",
            source_no_snapshot=2,
        )

        path = self.repo / cc.ROOT / other.corpus_relative_path

        path.parent.mkdir()

        path.write_bytes((self.repo / cc.ROOT / self.file.corpus_relative_path).read_bytes())

        record = {
            **self.record,
            "doc_id": other_id,
            "nim": other.nim,
            "source_no_snapshot": 2,
        }

        a = self.prepare(self.file)

        b = mi.prepare_file(
            self.repo,
            other,
            record,
            self.cfg,
        )

        self.assertTrue(
            {d.metadata["chunk_id"] for d in a.chunks}.isdisjoint(
                d.metadata["chunk_id"] for d in b.chunks
            )
        )

    def test_merged_pages_and_nontext(self):
        file = self.rewrite_pdf(
            self.file,
            [
                "Heading",
                "",
                "A paragraph of synthetic content.\n" * 8,
            ],
        )

        prepared = self.prepare(file)

        self.assertEqual(
            prepared.text_pages,
            (0, 2),
        )

        self.assertEqual(
            prepared.nontext_pages,
            (1,),
        )

        for d in prepared.chunks:
            self.assertEqual(
                (
                    d.metadata["page_start"],
                    d.metadata["page_end"],
                    d.metadata["page_precision"],
                ),
                (0, 2, "block_span"),
            )

    def test_citation_span(self):
        file = next(f for f in self.contract.files if f.stream == "sitasi")

        file = self.rewrite_pdf(
            file,
            [
                "First reference.",
                "Second reference.",
            ],
        )

        for d in self.prepare(file).chunks:
            self.assertEqual(
                (
                    d.metadata["page_start"],
                    d.metadata["page_end"],
                    d.metadata["page_precision"],
                ),
                (0, 1, "citation_section_span"),
            )

    def test_empty_pdf_rejected(self):
        file = self.rewrite_pdf(
            self.file,
            ["", ""],
        )

        with self.assertRaisesRegex(
            cc.ContractError,
            "No extractable text",
        ):
            self.prepare(file)

    def test_byte_drift_rejected(self):
        path = self.repo / cc.ROOT / self.file.corpus_relative_path

        raw = path.read_bytes()

        path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])

        with self.assertRaisesRegex(
            cc.ContractError,
            "SHA-256",
        ):
            self.prepare(self.file)

    def test_identity_and_policy_rejected(self):
        with self.assertRaisesRegex(
            cc.ContractError,
            "join mismatch",
        ):
            mi.prepare_file(
                self.repo,
                self.file,
                {
                    **self.record,
                    "nim": "WRONG",
                },
                self.cfg,
            )

        self.cfg["chunking"]["sitasi"]["chunk_overlap"] = 50

        with self.assertRaisesRegex(
            cc.ContractError,
            "Chunking policy drift",
        ):
            self.prepare(self.file)

    # ========================================================
    # 4. BUILD SCOPE VALIDATION
    # ========================================================

    def test_scope_validation(self):
        self.assertEqual(
            mi.select_files(
                self.contract,
                "full",
                None,
            ),
            self.contract.files,
        )

        cases = (
            ("full", [self.file.doc_id]),
            ("smoke", None),
            ("smoke", [self.file.doc_id]),
            ("other", None),
        )

        for scope, ids in cases:
            with self.subTest(scope=scope, ids=ids):
                with self.assertRaises(cc.ContractError):
                    mi.select_files(
                        self.contract,
                        scope,
                        ids,
                    )

    def test_valid_smoke_selection(self):
        records: dict[str, dict[str, Any]] = {}
        files: list[cc.CorpusFile] = []

        # Synthetic selection fixture across all four research groups.
        for i, rg in enumerate(sorted(cc.RG.values())):
            nim = f"L01999{i:02d}"
            doc_id = f"UNS_INF_{nim}"

            records[doc_id] = {
                **self.record,
                "doc_id": doc_id,
                "nim": nim,
                "source_no_snapshot": i + 1,
                "research_group": rg,
            }

            for f in self.contract.files:
                files.append(
                    replace(
                        f,
                        doc_id=doc_id,
                        nim=nim,
                        source_no_snapshot=i + 1,
                        file_id=f"{doc_id}__{f.part_type}",
                        corpus_relative_path=(f"{doc_id}/" f"{Path(f.corpus_relative_path).name}"),
                        treatment=(
                            "OCR_DERIVED" if i == 0 and f.part_type == "BAB_1" else f.treatment
                        ),
                        effective_pages=(2 if f.stream == "sitasi" else f.effective_pages),
                    )
                )

        contract = replace(
            self.contract,
            files=tuple(files),
            metadata=records,
        )

        selected = mi.select_files(
            contract,
            "smoke",
            list(records),
        )

        self.assertEqual(
            len(selected),
            24,
        )

        self.assertEqual(
            {f.doc_id for f in selected},
            set(records),
        )

    # ========================================================
    # 5. EMBEDDING AND READBACK CONTRACT
    # ========================================================

    def test_invalid_embedding_rejected(self):
        chunk = self.prepare(self.file).chunks[0]

        for vectors in (
            [],
            [[0.0, 0.0]],
            [[float("nan"), 1.0]],
        ):
            with self.subTest(vectors=vectors):
                client = Mock()
                client.list_collections.return_value = []

                backend = mi.ChromaBackend(
                    client,
                    {
                        "narasi": "a",
                        "sitasi": "b",
                    },
                    Mock(return_value=vectors),
                )

                with self.assertRaises(cc.ContractError):
                    backend.add(
                        "narasi",
                        [chunk],
                    )

                client.create_collection.return_value.add.assert_not_called()

    def test_embedding_readback_mismatch(self):
        chunk = self.prepare(self.file).chunks[0]

        client = Mock()
        client.list_collections.return_value = []

        backend = mi.ChromaBackend(
            client,
            {
                "narasi": "a",
                "sitasi": "b",
            },
            lambda texts: [[1.0, 0.0] for _ in texts],
        )

        backend.add("narasi", [chunk])

        col = client.get_collection.return_value
        col.count.return_value = 1

        col.get.return_value = {
            "ids": [chunk.metadata["chunk_id"]],
            "documents": [chunk.page_content],
            "metadatas": [chunk.metadata],
            "embeddings": [[0.0, 1.0]],
        }

        with self.assertRaisesRegex(
            cc.ContractError,
            "Embedding readback mismatch",
        ):
            list(backend.read("narasi"))

    # ========================================================
    # 6. BUILD ACCEPTANCE AND FAILURE HANDLING
    # ========================================================

    def test_ready_catalog_and_no_overwrite(self):
        target = self.repo / "synthetic_ready"

        ready = self.run_build(
            target,
            MemoryBackend(),
        )

        self.assertEqual(
            ready["state"],
            "READY",
        )

        self.assertFalse((target / "FAILED.json").exists())

        raw = (target / "doc_catalog.json").read_bytes()

        self.assertEqual(
            cc.sha256(raw),
            ready["catalog_sha256"],
        )

        entry = json.loads(raw)[self.file.doc_id]

        self.assertEqual(
            len(entry["files"]),
            6,
        )

        self.assertEqual(
            entry["core_pages"],
            6,
        )

        self.assertEqual(
            sum(f["n_chunks"] for f in entry["files"].values()),
            sum(ready["chunks"].values()),
        )

        with self.assertRaises(FileExistsError):
            self.run_build(
                target,
                MemoryBackend(),
            )

        self.assertEqual(
            (target / "doc_catalog.json").read_bytes(),
            raw,
        )

    def test_failure_never_ready(self):
        for fault in (
            "write",
            "missing",
            "duplicate",
            "wrong_text",
            "wrong_metadata",
            "wrong_id",
        ):
            with self.subTest(fault=fault):
                target = self.repo / fault

                with self.assertRaises((cc.ContractError, RuntimeError)):
                    self.run_build(
                        target,
                        MemoryBackend(fault),
                    )

                self.assertTrue((target / "FAILED.json").is_file())

                self.assertFalse((target / "READY.json").exists())

    def test_final_preflight_failure(self):
        def fail():
            raise cc.ContractError("Injected drift")

        target = self.repo / "drift"

        with self.assertRaisesRegex(
            cc.ContractError,
            "Injected drift",
        ):
            self.run_build(
                target,
                MemoryBackend(),
                fail,
            )

        self.assertTrue((target / "FAILED.json").is_file())

        self.assertFalse((target / "READY.json").exists())

    def test_real_ephemeral_chroma(self):
        """Exercise the installed Chroma API with dummy vectors only."""
        import chromadb
        from chromadb.config import Settings

        client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))

        backend = mi.ChromaBackend(
            client,
            {
                "narasi": "synthetic_narasi",
                "sitasi": "synthetic_sitasi",
            },
            lambda texts: [[1.0, 0.0] for _ in texts],
        )

        ready = self.run_build(
            self.repo / "ephemeral",
            backend,
        )

        self.assertEqual(
            ready["dimension"],
            2,
        )

        self.assertEqual(
            ready["files"],
            6,
        )

        self.assertEqual(
            ready["chunks"],
            {s: backend.count(s) for s in mi.STREAMS},
        )

    def test_persistent_chroma_cross_process(self):
        """Verify exact persisted records after the writer process exits."""

        target = self.repo / "persistent_adapter"

        self.assertFalse(target.exists())

        # Prepare synthetic chunks using the actual DP2 pipeline.
        chunks = {stream: [] for stream in mi.STREAMS}

        for file in self.contract.files:
            prepared = self.prepare(file)
            chunks[file.stream].extend(prepared.chunks)

        # Deterministic dummy vectors; no embedding model is loaded.
        texts = sorted(
            {chunk.page_content for stream_chunks in chunks.values() for chunk in stream_chunks}
        )

        self.assertGreaterEqual(len(texts), 2)

        vectors = {text: [1.0, 0.0] if i % 2 == 0 else [0.0, 1.0] for i, text in enumerate(texts)}

        # Expected records originate from prepared chunks,
        # not from the database being tested.
        payload = {
            "target": str(target),
            "names": {
                "narasi": "synthetic_persistent_narasi",
                "sitasi": "synthetic_persistent_sitasi",
            },
            "records": {
                stream: [
                    {
                        "id": chunk.metadata["chunk_id"],
                        "text": chunk.page_content,
                        "metadata": dict(chunk.metadata),
                        "vector": vectors[chunk.page_content],
                    }
                    for chunk in stream_chunks
                ]
                for stream, stream_chunks in chunks.items()
            },
        }

        # Each invocation below runs in a separate Python process.
        worker = r"""
import json
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document

from src.rag import manifest_ingest as mi


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


mode = sys.argv[1]
payload = json.load(sys.stdin)

target = Path(payload["target"])
names = payload["names"]
records = payload["records"]

settings = Settings(anonymized_telemetry=False)

if mode == "write":
    require(
        not target.exists(),
        "Persistent target must be fresh",
    )

    client = chromadb.PersistentClient(
        path=str(target),
        settings=settings,
    )

    vectors = {
        row["text"]: row["vector"]
        for rows in records.values()
        for row in rows
    }

    backend = mi.ChromaBackend(
        client,
        names,
        lambda texts: [vectors[text] for text in texts],
    )

    for stream, rows in records.items():
        chunks = [
            Document(
                page_content=row["text"],
                metadata=row["metadata"],
            )
            for row in rows
        ]

        backend.add(stream, chunks)

        require(
            backend.count(stream) == len(rows),
            "Writer count mismatch",
        )

        require(
            len(list(backend.read(stream))) == len(rows),
            "Writer readback mismatch",
        )

    require(
        backend.dimension == 2,
        "Writer dimension mismatch",
    )

    print("PERSISTENT WRITER: PASS")

elif mode == "read":
    require(
        (target / "chroma.sqlite3").is_file(),
        "Persisted database missing",
    )

    client = chromadb.PersistentClient(
        path=str(target),
        settings=settings,
    )

    actual_names = {
        getattr(col, "name", col)
        for col in client.list_collections()
    }

    require(
        actual_names == set(names.values()),
        "Persisted collection membership mismatch",
    )

    for stream, rows in records.items():
        expected = {
            row["id"]: row
            for row in rows
        }

        require(
            len(expected) == len(rows),
            "Duplicate expected chunk IDs",
        )

        # Open existing collections only.
        collection = client.get_collection(
            name=names[stream],
            embedding_function=None,
        )

        result = collection.get(
            include=[
                "documents",
                "metadatas",
                "embeddings",
            ]
        )

        ids = result["ids"]
        documents = result["documents"]
        metadata = result["metadatas"]
        embeddings = result["embeddings"]

        require(
            documents is not None
            and metadata is not None
            and embeddings is not None,
            "Incomplete persistent readback",
        )

        require(
            len(ids)
            == len(documents)
            == len(metadata)
            == len(embeddings)
            == len(expected)
            == collection.count(),
            "Persistent readback cardinality mismatch",
        )

        require(
            len(ids) == len(set(ids))
            and set(ids) == set(expected),
            "Persistent chunk ID membership mismatch",
        )

        for cid, text, meta, vector in zip(
            ids,
            documents,
            metadata,
            embeddings,
            strict=True,
        ):
            row = expected[cid]

            require(
                text == row["text"],
                "Persistent text mismatch",
            )

            require(
                canonical(meta) == canonical(row["metadata"]),
                "Persistent metadata mismatch",
            )

            require(
                [float(x) for x in vector] == row["vector"],
                "Persistent vector mismatch",
            )

        print(
            f"PASS: {stream}, "
            f"{len(expected)} exact persisted chunks"
        )

    print("PERSISTENT READER: PASS")

else:
    raise ValueError("Unknown worker mode")
"""

        repo_root = Path(__file__).resolve().parents[1]

        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }

        raw_payload = json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
        )

        for mode in ("write", "read"):
            result = subprocess.run(
                [
                    sys.executable,
                    "-E",
                    "-s",
                    "-B",
                    "-X",
                    "utf8",
                    "-c",
                    worker,
                    mode,
                ],
                cwd=repo_root,
                env=env,
                input=raw_payload,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
                check=False,
            )

            self.assertEqual(
                result.returncode,
                0,
                msg=(f"Persistent {mode} failed:\n" f"{result.stdout}\n" f"{result.stderr}"),
            )

            expected_marker = (
                "PERSISTENT WRITER: PASS" if mode == "write" else "PERSISTENT READER: PASS"
            )

            self.assertIn(
                expected_marker,
                result.stdout,
            )

            print(result.stdout.strip())

    def test_model_cache_fingerprint(self):
        cache = self.repo / "model_cache"
        revision = "a" * 40

        snapshot = cache / ("models--" + mi.MODEL.replace("/", "--")) / "snapshots" / revision

        snapshot.mkdir(parents=True)
        (snapshot / "1_Pooling").mkdir()

        names = (
            "modules.json",
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "model.safetensors",
            "1_Pooling/config.json",
        )

        for name in names:
            (snapshot / name).write_bytes(b"synthetic")

        resolved, identity = mi.resolve_cached_model(cache, revision)

        self.assertEqual(resolved, snapshot)
        self.assertEqual(set(identity["files_sha256"]), set(names))

        # Modify only the synthetic fixture.
        (snapshot / "model.safetensors").write_bytes(b"different")

        self.assertNotEqual(
            mi.resolve_cached_model(cache, revision)[1],
            identity,
        )

        (snapshot / "model.safetensors").unlink()

        with self.assertRaisesRegex(
            cc.ContractError,
            "Missing cached model file",
        ):
            mi.resolve_cached_model(cache, revision)

    def test_embedding_inventory_incomplete(self):
        class MissingHashes(MemoryBackend):
            def add(
                self,
                stream: str,
                chunks: Sequence[Document],
            ) -> None:
                super().add(stream, chunks)
                self.vector_hashes.clear()

        target = self.repo / "missing_hashes"

        with self.assertRaisesRegex(
            cc.ContractError,
            "Embedding inventory membership mismatch",
        ):
            self.run_build(target, MissingHashes())

        self.assertTrue((target / "FAILED.json").is_file())
        self.assertFalse((target / "READY.json").exists())

    def test_independent_ready_verifier(self):
        """Build and verify a synthetic index in separate processes."""
        target = self.repo / "verified_store"

        payload = {
            "repo": str(self.repo),
            "target": str(target),
            "spec": asdict(self.contract.spec),
        }

        worker = r"""
import json
import sys
from pathlib import Path

import chromadb
from chromadb.config import Settings
from src.rag import corpus_contract as cc
from src.rag import manifest_ingest as mi

mode = sys.argv[1]
data = json.load(sys.stdin)
repo = Path(data["repo"])
target = Path(data["target"])

names = {
    "narasi": "synthetic_narasi",
    "sitasi": "synthetic_sitasi",
}

settings = Settings(anonymized_telemetry=False)

if mode == "write":
    contract = cc.load_contract(
        repo, cc.CorpusSpec(**data["spec"])
    )

    cfg = {
        "embeddings": dict(mi.EMBEDDINGS),
        "chunking": mi.CHUNKING,
    }

    identity = {
        "scope": "synthetic",
        "collections": names,
        "doc_ids": sorted(contract.metadata),
        "file_ids": sorted(f.file_id for f in contract.files),
    }

    def factory(directory):
        client = chromadb.PersistentClient(
            path=str(directory / "chroma"),
            settings=settings,
        )

        return mi.ChromaBackend(
            client,
            names,
            lambda texts: [[1.0, 0.0] for _ in texts],
        )

    mi._run_build(
        target,
        identity,
        contract.files,
        contract.metadata,
        lambda f: mi.prepare_file(
            repo, f, contract.metadata[f.doc_id], cfg
        ),
        factory,
        lambda: None,
    )

    print("SYNTHETIC BUILD: PASS")

elif mode == "read":
    ready = mi.verify_persisted_index(target)

    if ready["files"] != 6 or ready["dimension"] != 2:
        raise RuntimeError("Unexpected synthetic build totals")

    print("INDEPENDENT READY VERIFY: PASS")

elif mode == "tamper":
    client = chromadb.PersistentClient(
        path=str(target / "chroma"),
        settings=settings,
    )

    col = client.get_collection(
        name=names["narasi"],
        embedding_function=None,
    )

    cid = col.get(limit=1)["ids"][0]

    # Change one synthetic vector without changing its norm.
    col.update(ids=[cid], embeddings=[[0.0, 1.0]])

    try:
        mi.verify_index_records(target, client)
    except cc.ContractError as exc:
        if "Embedding readback mismatch" not in str(exc):
            raise

        print("VECTOR TAMPER REJECTED: PASS")
    else:
        raise RuntimeError("Tampered vector accepted")

else:
    raise ValueError("Unknown mode")
"""

        for mode, marker in (
            ("write", "SYNTHETIC BUILD: PASS"),
            ("read", "INDEPENDENT READY VERIFY: PASS"),
            ("tamper", "VECTOR TAMPER REJECTED: PASS"),
        ):
            result = subprocess.run(
                [
                    sys.executable,
                    "-E",
                    "-s",
                    "-B",
                    "-X",
                    "utf8",
                    "-c",
                    worker,
                    mode,
                ],
                cwd=Path(__file__).resolve().parents[1],
                env={
                    **os.environ,
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                },
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
                check=False,
            )

            self.assertEqual(
                result.returncode,
                0,
                msg=result.stdout + result.stderr,
            )

            self.assertIn(marker, result.stdout)
            print(result.stdout.strip())

    def test_production_entry_rejects_unpinned_revision(self):
        with patch.object(mi, "load_config") as load:
            with self.assertRaisesRegex(
                cc.ContractError,
                "Exact model revision",
            ):
                mi.build_manifest_index(
                    Path("unused"),
                    scope="full",
                    doc_ids=None,
                    model_revision="main",
                    model_cache_dir=Path("unused"),
                )

            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
