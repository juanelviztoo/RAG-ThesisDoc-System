"""Manifest ingestion: explicit scope, isolated builds and strict readback.

No automatic entry point. The legacy ingest CLI remains blocked for manifest mode.
Production execution is a separate G3/G7 decision.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any, Protocol, cast
from uuid import uuid4

import fitz
from langchain_core.documents import Document

from src.core.config import load_config
from src.rag import corpus_contract as cc
from src.rag.chunking import chunk_manifest_section
from src.rag.pdf_parser import BabLabel, DocMetadata, ParsedSection, StreamType

# ============================================================
# 1. EFFECTIVE INGESTION POLICY
# ============================================================

STREAMS = ("narasi", "sitasi")

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_DIMENSION = 384

CHUNKING = {
    "narasi": {
        "chunk_size": 1200,
        "chunk_overlap": 200,
    },
    "sitasi": {
        "chunk_size": 500,
        "chunk_overlap": 0,
    },
}

EMBEDDINGS = {
    "model_name": MODEL,
    "device": "cpu",
    "normalize": True,
}

SOURCE_FILES = (
    "configs/base.yaml",
    "configs/corpus_v1.yaml",
    "requirements.txt",
    "src/core/config.py",
    "src/rag/corpus_contract.py",
    "src/rag/pdf_parser.py",
    "src/rag/chunking.py",
    "src/rag/manifest_ingest.py",
)


# ============================================================
# 2. ARTIFACT AND POLICY HELPERS
# ============================================================


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _write_new(path: Path, value: Any) -> str:
    """Create an exclusive artifact and verify its exact bytes."""
    raw = _json_bytes(value)

    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())

    cc.require(
        path.read_bytes() == raw,
        f"Artifact readback mismatch: {path.name}",
    )

    return cc.sha256(raw)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_cached_model(
    cache_dir: Path,
    revision: str,
) -> tuple[Path, dict[str, Any]]:
    """Resolve the exact local snapshot and fingerprint its files."""
    cc.require(
        re.fullmatch(r"[0-9a-f]{40}", revision) is not None,
        "Exact model revision required",
    )

    cache_dir = cache_dir.resolve(strict=True)
    root = cache_dir / ("models--" + MODEL.replace("/", "--"))

    cc.require(
        root.is_dir() and root.resolve(strict=True) == root,
        "Invalid model cache root",
    )

    snapshot = root / "snapshots" / revision

    cc.require(
        snapshot.is_dir() and snapshot.resolve(strict=True) == snapshot,
        "Invalid cached snapshot",
    )

    # Required files for the locally identified model revision.
    required = (
        "modules.json",
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "model.safetensors",
        "1_Pooling/config.json",
    )

    for name in required:
        cc.require(
            (snapshot / name).is_file(),
            f"Missing cached model file: {name}",
        )

    hashes: dict[str, str] = {}

    for path in sorted(snapshot.rglob("*")):
        resolved = path.resolve(strict=True)

        cc.require(
            resolved.is_relative_to(root),
            "Model cache path escaped root",
        )

        if path.is_dir():
            cc.require(resolved == path, "Aliased model directory")
            continue

        cc.require(path.is_file(), "Invalid model cache entry")

        before = resolved.stat()

        cc.require(before.st_size > 0, "Empty model cache file")

        with resolved.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()

        after = resolved.stat()

        def identity(info: os.stat_result) -> tuple[int, ...]:
            return (
                info.st_size,
                info.st_mtime_ns,
                info.st_ino,
                info.st_dev,
            )

        cc.require(
            identity(before) == identity(after) and path.resolve(strict=True) == resolved,
            "Model cache changed during read",
        )

        hashes[path.relative_to(snapshot).as_posix()] = digest

    return snapshot, {
        "revision": revision,
        "cache_dir": str(cache_dir),
        "snapshot_path": str(snapshot),
        "files_sha256": hashes,
        "inventory_sha256": cc.sha256(_json_bytes(hashes)),
    }


def load_local_embedder(
    snapshot: Path,
) -> Callable[[list[str]], list[list[float]]]:
    """Load the exact cached model without network downloads."""
    cc.require(
        os.environ.get("HF_HUB_OFFLINE") == "1" and os.environ.get("TRANSFORMERS_OFFLINE") == "1",
        "Set offline environment before starting Python",
    )

    from langchain_huggingface import HuggingFaceEmbeddings

    embedder = HuggingFaceEmbeddings(
        model_name=str(snapshot),
        model_kwargs={
            "device": "cpu",
            "local_files_only": True,
            "trust_remote_code": False,
        },
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )

    return embedder.embed_documents


def validate_policy(cfg: Mapping[str, Any]) -> None:
    """Reject unapproved embedding or chunking parameter changes."""
    cc.require(
        _json_bytes(cfg.get("embeddings")) == _json_bytes(EMBEDDINGS),
        "Embedding policy drift",
    )

    chunking = cfg.get("chunking", {})

    if not isinstance(chunking, dict):
        raise cc.ContractError("Invalid chunking config")

    for stream, expected in CHUNKING.items():
        cc.require(
            _json_bytes(chunking.get(stream)) == _json_bytes(expected),
            f"Chunking policy drift: {stream}",
        )


def select_files(
    contract: cc.CorpusContract,
    scope: str,
    doc_ids: Sequence[str] | None,
) -> tuple[cc.CorpusFile, ...]:
    """Select explicit full or smoke membership from the validated contract."""
    if scope == "full":
        cc.require(
            doc_ids is None,
            "Full build cannot accept a subset",
        )
        return contract.files

    cc.require(scope == "smoke", "Invalid build scope")

    if doc_ids is None or isinstance(doc_ids, str):
        raise cc.ContractError("Explicit smoke Doc IDs required")

    ids = set(doc_ids)

    cc.require(
        4 <= len(ids) <= 6 and len(ids) == len(doc_ids),
        "Expected 4–6 unique smoke Doc IDs",
    )

    cc.require(
        ids <= set(contract.metadata),
        "Unknown smoke Doc ID",
    )

    cc.require(
        {contract.metadata[d]["research_group"] for d in ids} == set(cc.RG.values()),
        "Smoke must cover four RG",
    )

    files = tuple(f for f in contract.files if f.doc_id in ids)

    cc.require(
        len(files) == 6 * len(ids),
        "Incomplete smoke parts",
    )

    cc.require(
        any(f.treatment == "OCR_DERIVED" for f in files),
        "Smoke requires an OCR-derived part",
    )

    cc.require(
        any(f.part_type == "DAFTAR_PUSTAKA" and f.effective_pages > 1 for f in files),
        "Smoke requires multipage bibliography",
    )

    return files


# ============================================================
# 3. MANIFEST-AWARE PDF PREPARATION
# ============================================================


@dataclass(frozen=True)
class PreparedFile:
    file: cc.CorpusFile
    chunks: tuple[Document, ...]
    text_pages: tuple[int, ...]
    nontext_pages: tuple[int, ...]


def prepare_file(
    repo: Path,
    file: cc.CorpusFile,
    record: Mapping[str, Any],
    cfg: dict[str, Any],
) -> PreparedFile:
    """Read verified bytes once and use snapshot metadata, never cover inference."""
    validate_policy(cfg)

    cc.require(
        record["doc_id"] == file.doc_id
        and record["nim"] == file.nim
        and record["source_no_snapshot"] == file.source_no_snapshot,
        "Metadata/File ID join mismatch",
    )

    cc.require(
        file.part_type in cc.PARTS,
        "Unknown part",
    )

    filename, stream, bab = cc.PARTS[file.part_type]

    cc.require(
        (file.stream, file.bab_label, file.corpus_relative_path)
        == (stream, bab, f"{file.doc_id}/{filename}")
        and file.file_id == f"{file.doc_id}__{file.part_type}",
        "Manifest route mismatch",
    )

    # Extract from the same bytes whose hash has been validated.
    raw = cc.read_verified_pdf(repo, file)

    pages: list[tuple[int, str]] = []
    nontext: list[int] = []

    with fitz.open(stream=raw, filetype="pdf") as pdf:
        cc.require(
            pdf.is_pdf and not pdf.needs_pass and pdf.page_count == file.effective_pages,
            f"PDF/page mismatch: {file.file_id}",
        )

        for i in range(pdf.page_count):
            # PyMuPDF text extraction is dynamically typed.
            page: Any = pdf[i]
            text = page.get_text("text")

            cc.require(
                isinstance(text, str),
                f"Invalid extraction: {file.file_id} page {i}",
            )

            if text.strip():
                pages.append((i, text))
            else:
                nontext.append(i)

    cc.require(
        bool(pages),
        f"No extractable text: {file.file_id}",
    )

    section = ParsedSection(
        stream=cast(StreamType, stream),
        bab_label=cast(BabLabel, bab),
        pages=pages,
        page_start=pages[0][0],
        page_end=pages[-1][0],
        doc_meta=DocMetadata(
            judul=record["judul"],
            penulis=record["penulis"],
            tahun=record["tahun"],
            prodi=record["prodi"],
        ),
        routing_mode="manifest",
    )

    chunks = chunk_manifest_section(
        section,
        cfg,
        file.doc_id,
        file.corpus_relative_path,
    )

    cc.require(bool(chunks), f"No chunks: {file.file_id}")

    covered: set[int] = set()

    for ordinal, chunk in enumerate(chunks):
        meta = chunk.metadata
        start, end = meta["page_start"], meta["page_end"]

        cc.require(
            type(start) is int and type(end) is int and 0 <= start <= end < file.effective_pages,
            "Invalid page span",
        )

        cc.require(
            meta["page"] == start
            and meta["stream"] == stream
            and meta["bab_label"] == bab
            and bool(chunk.page_content.strip()),
            "Invalid chunk route/text",
        )

        covered.update(range(start, end + 1))

        meta.update(
            chunk_id=f"{file.file_id}#p{start}#c{ordinal:06d}",
            file_id=file.file_id,
            part_type=file.part_type,
            corpus_relative_path=file.corpus_relative_path,
            corpus_release=cc.RELEASE,
            effective_sha256=file.effective_sha256,
            physical_page_count=file.effective_pages,
            nim=file.nim,
            source_no_snapshot=file.source_no_snapshot,
            fakultas=record["fakultas"],
            research_group=record["research_group"],
            subfield=record["subfield"],
        )

        cc.require(
            all(type(v) in (str, int, float, bool) for v in meta.values()),
            "Non-scalar chunk metadata",
        )

    cc.require(
        {i for i, _ in pages} <= covered,
        "Text page missing from chunk spans",
    )

    return PreparedFile(
        file,
        tuple(chunks),
        tuple(i for i, _ in pages),
        tuple(nontext),
    )


# ============================================================
# 4. STORAGE BACKEND CONTRACT
# ============================================================


class Backend(Protocol):
    dimension: int | None
    vector_hashes: dict[str, str]

    def add(
        self,
        stream: str,
        chunks: Sequence[Document],
    ) -> None: ...

    def read(
        self,
        stream: str,
    ) -> Iterable[Document]: ...

    def count(self, stream: str) -> int: ...


def vector_digest(vector: Sequence[float], dimension: int) -> str:
    """Validate unit vectors and hash canonical little-endian float32 bytes."""
    cc.require(
        type(dimension) is int and dimension > 0 and len(vector) == dimension,
        "Embedding dimension drift",
    )

    cc.require(
        all(math.isfinite(x) for x in vector),
        "Invalid embedding vector",
    )

    cc.require(
        math.isclose(
            math.sqrt(sum(float(x) ** 2 for x in vector)),
            1.0,
            rel_tol=1e-4,
            abs_tol=1e-4,
        ),
        "Embedding not normalized",
    )

    return cc.sha256(struct.pack(f"<{dimension}f", *vector))


class ChromaBackend:
    """Explicit vectors, explicit IDs and no get-or-create/upsert/reset."""

    def __init__(
        self,
        client: Any,
        names: Mapping[str, str],
        embed: Callable[[list[str]], list[list[float]]],
    ):
        cc.require(
            set(names) == set(STREAMS) and len(set(names.values())) == 2,
            "Invalid collection names",
        )

        cc.require(
            not client.list_collections(),
            "Expected fresh Chroma database",
        )

        self.client = client
        self.names = dict(names)
        self.embed = embed

        self.dimension: int | None = None
        self.vector_hashes: dict[str, str] = {}

        self.collections = {
            s: client.create_collection(
                name=names[s],
                embedding_function=None,
            )
            for s in STREAMS
        }

    def _vector(self, vector: Sequence[float]) -> str:
        if self.dimension is None:
            self.dimension = len(vector)

        return vector_digest(vector, self.dimension)

    def add(
        self,
        stream: str,
        chunks: Sequence[Document],
    ) -> None:
        for offset in range(0, len(chunks), 64):
            batch = chunks[offset : offset + 64]

            texts = [d.page_content for d in batch]
            vectors = self.embed(texts)

            cc.require(
                len(vectors) == len(batch),
                "Embedding count mismatch",
            )

            ids = [d.metadata["chunk_id"] for d in batch]

            cc.require(
                len(set(ids)) == len(ids) and not set(ids).intersection(self.vector_hashes),
                "Duplicate write ID",
            )

            hashes = {cid: self._vector(vector) for cid, vector in zip(ids, vectors, strict=True)}

            self.collections[stream].add(
                ids=ids,
                documents=texts,
                metadatas=[d.metadata for d in batch],
                embeddings=vectors,
            )

            self.vector_hashes.update(hashes)

    def count(self, stream: str) -> int:
        return int(self.collections[stream].count())

    def read(self, stream: str) -> Iterable[Document]:
        dimension = self.dimension

        if dimension is None:
            raise cc.ContractError("Missing embedding dimension")

        return _read_collection(
            self.client,
            self.names[stream],
            self.vector_hashes,
            dimension,
        )


def _read_collection(
    client: Any,
    name: str,
    hashes: Mapping[str, str],
    dimension: int,
) -> Iterable[Document]:
    """Read an existing collection and validate stored vectors."""
    col = client.get_collection(
        name=name,
        embedding_function=None,
    )

    count = col.count()

    for offset in range(0, count, 256):
        result = col.get(
            limit=256,
            offset=offset,
            include=["documents", "metadatas", "embeddings"],
        )

        ids, texts, metas, vectors = (
            result[k] for k in ("ids", "documents", "metadatas", "embeddings")
        )

        if texts is None or metas is None or vectors is None:
            raise cc.ContractError("Incomplete Chroma readback")

        cc.require(
            len(ids) == len(texts) == len(metas) == len(vectors),
            "Readback length mismatch",
        )

        for cid, text, meta, vector in zip(ids, texts, metas, vectors, strict=True):
            cc.require(
                isinstance(text, str) and isinstance(meta, dict) and cid == meta.get("chunk_id"),
                "Readback ID/metadata mismatch",
            )

            cc.require(
                vector_digest(vector, dimension) == hashes.get(cid),
                "Embedding readback mismatch",
            )

            yield Document(page_content=text, metadata=meta)

    cc.require(
        col.count() == count,
        "Collection changed during readback",
    )


# ============================================================
# 5. ISOLATED BUILD AND EXACT RECONCILIATION
# ============================================================


def _chunk_digest(chunk: Document) -> str:
    return cc.sha256(
        _json_bytes(
            {
                "text": chunk.page_content,
                "metadata": chunk.metadata,
            }
        )
    )


def _catalog_record(
    record: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        **record,
        "normalized": dict(record["normalized"]),
        "files": {},
        "core_pages": 0,
        "n_chunks_narasi": 0,
        "n_chunks_sitasi": 0,
    }


def _run_build(
    target: Path,
    identity: dict[str, Any],
    files: Sequence[cc.CorpusFile],
    metadata: Mapping[str, Mapping[str, Any]],
    prepare: Callable[[cc.CorpusFile], PreparedFile],
    backend_factory: Callable[[Path], Backend],
    final_check: Callable[[], None],
) -> dict[str, Any]:
    """Internal build engine; tests inject synthetic inputs and temporary targets."""
    cc.require(
        bool(files) and len({f.file_id for f in files}) == len(files),
        "Invalid build file membership",
    )

    # Never reuse or overwrite an existing build.
    target.mkdir(exist_ok=False)

    current = "BUILDING marker"

    try:
        _write_new(
            target / "BUILDING.json",
            {
                "state": "BUILDING",
                "identity": identity,
                "started_at": _now(),
            },
        )

        current = "backend initialization"
        backend = backend_factory(target)

        expected: dict[str, dict[str, str]] = {s: {} for s in STREAMS}

        all_ids: set[str] = set()
        catalog: dict[str, Any] = {}

        with (target / "file_progress.jsonl").open(
            "x",
            encoding="utf-8",
            newline="\n",
        ) as journal:

            for f in sorted(files, key=lambda x: x.file_id):
                current = f.file_id
                prepared = prepare(f)

                cc.require(
                    prepared.file == f and bool(prepared.chunks),
                    "Prepared file mismatch",
                )

                cc.require(
                    sorted(
                        (
                            *prepared.text_pages,
                            *prepared.nontext_pages,
                        )
                    )
                    == list(range(f.effective_pages))
                    and bool(prepared.text_pages),
                    "Page accounting mismatch",
                )

                ids = [d.metadata["chunk_id"] for d in prepared.chunks]

                for i, chunk in enumerate(prepared.chunks):
                    m = chunk.metadata

                    cc.require(
                        m["doc_id"] == f.doc_id
                        and m["file_id"] == f.file_id
                        and m["stream"] == f.stream
                        and m["corpus_relative_path"] == f.corpus_relative_path
                        and m["effective_sha256"] == f.effective_sha256,
                        "Chunk/file provenance mismatch",
                    )

                    cc.require(
                        all(
                            m[k] == metadata[f.doc_id][k]
                            for k in (
                                "judul",
                                "penulis",
                                "tahun",
                                "prodi",
                                "nim",
                                "source_no_snapshot",
                                "fakultas",
                                "research_group",
                                "subfield",
                            )
                        ),
                        "Authoritative chunk metadata mismatch",
                    )

                    cc.require(
                        m["chunk_id"] == f"{f.file_id}#p{m['page_start']}#c{i:06d}"
                        and m["chunk_id"] not in all_ids,
                        "Invalid or duplicate chunk ID",
                    )

                    all_ids.add(m["chunk_id"])

                    expected[f.stream][m["chunk_id"]] = _chunk_digest(chunk)

                backend.add(
                    f.stream,
                    prepared.chunks,
                )

                if f.doc_id not in catalog:
                    catalog[f.doc_id] = _catalog_record(metadata[f.doc_id])

                entry = catalog[f.doc_id]

                entry["files"][f.file_id] = {
                    "file_id": f.file_id,
                    "doc_id": f.doc_id,
                    "part_type": f.part_type,
                    "stream": f.stream,
                    "bab_label": f.bab_label,
                    "corpus_relative_path": f.corpus_relative_path,
                    "physical_pages": f.effective_pages,
                    "effective_bytes": f.effective_bytes,
                    "effective_sha256": f.effective_sha256,
                    "treatment": f.treatment,
                    "text_page_ids": list(prepared.text_pages),
                    "nontext_page_ids": list(prepared.nontext_pages),
                    "nontext_reason": "no_extractable_text",
                    "chunk_ids": ids,
                    "n_chunks": len(ids),
                }

                entry["core_pages"] += f.effective_pages
                entry[f"n_chunks_{f.stream}"] += len(ids)

                journal.write(
                    _json_bytes(
                        {
                            "file_id": f.file_id,
                            "state": "ADD_RETURNED",
                            "chunks": len(ids),
                            "at": _now(),
                        }
                    ).decode("utf-8")
                )

                journal.flush()

        # ADD_RETURNED is not proof of successful storage.
        current = "readback"

        for stream in STREAMS:
            seen: dict[str, str] = {}

            cc.require(
                bool(expected[stream]),
                f"Empty stream: {stream}",
            )

            for chunk in backend.read(stream):
                cid = chunk.metadata["chunk_id"]

                cc.require(
                    cid not in seen,
                    "Duplicate readback ID",
                )

                seen[cid] = _chunk_digest(chunk)

            cc.require(
                seen == expected[stream] and backend.count(stream) == len(seen),
                f"Exact readback mismatch: {stream}",
            )

        dimension = backend.dimension

        if type(dimension) is not int or dimension <= 0:
            raise cc.ContractError("Missing embedding dimension")

        # Reconcile the thesis-level and file-level catalog.
        current = "catalog"

        catalog_ids = {fid for entry in catalog.values() for fid in entry["files"]}

        cc.require(
            catalog_ids == {f.file_id for f in files},
            "Catalog membership mismatch",
        )

        cc.require(
            sum(e["core_pages"] for e in catalog.values()) == sum(f.effective_pages for f in files),
            "Catalog page total mismatch",
        )

        for stream in STREAMS:
            cc.require(
                sum(e[f"n_chunks_{stream}"] for e in catalog.values()) == len(expected[stream]),
                "Catalog chunk total mismatch",
            )

        catalog_hash = _write_new(
            target / "doc_catalog.json",
            catalog,
        )

        expected_hash = _write_new(
            target / "chunk_inventory.json",
            expected,
        )

        vectors = dict(backend.vector_hashes)

        cc.require(
            set(vectors) == all_ids and all(cc.valid_sha(v) for v in vectors.values()),
            "Embedding inventory membership mismatch",
        )

        embedding_hash = _write_new(
            target / "embedding_inventory.json",
            vectors,
        )

        current = "final preflight"
        final_check()

        ready = {
            "state": "READY",
            "identity": identity,
            "finished_at": _now(),
            "dimension": dimension,
            "docs": len(catalog),
            "files": len(files),
            "chunks": {s: len(expected[s]) for s in STREAMS},
            "catalog_sha256": catalog_hash,
            "chunk_inventory_sha256": expected_hash,
            "embedding_inventory_sha256": embedding_hash,
        }

        # Publish READY only after the complete marker has been verified.
        current = "READY marker"

        pending = target / "READY.pending.json"
        _write_new(pending, ready)

        published = target / "READY.json"

        cc.require(
            not published.exists() and not published.is_symlink(),
            "Unexpected READY marker",
        )

        pending.rename(published)

        return ready

    except BaseException as exc:
        # No reset or cleanup: preserve failed targets and evidence.
        try:
            _write_new(
                target / "FAILED.json",
                {
                    "state": "FAILED",
                    "at": current,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "finished_at": _now(),
                },
            )

        except Exception as marker_error:
            exc.add_note(f"FAILED marker could not be saved: {marker_error}")

        raise


# ============================================================
# 6. PRODUCTION ORCHESTRATION — NOT EXECUTED DURING G2
# ============================================================


def _read_build_json(
    target: Path,
    name: str,
    digest: str | None = None,
) -> dict[str, Any]:
    """Read and verify an immutable build artifact."""
    raw = cc._read(cc._contained(target, name, directory=False))

    if digest is not None:
        cc.require(
            cc.valid_sha(digest) and cc.sha256(raw) == digest,
            f"Artifact hash mismatch: {name}",
        )

    value = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=cc._unique_object,
        parse_constant=cc._reject_constant,
    )

    if not isinstance(value, dict) or _json_bytes(value) != raw:
        raise cc.ContractError(f"Invalid build JSON: {name}")

    return value


def verify_index_records(
    target: Path,
    client: Any,
) -> dict[str, Any]:
    """Reconcile READY artifacts against independently opened storage."""
    target = target.resolve(strict=True)

    for marker in ("FAILED.json", "READY.pending.json"):
        path = target / marker

        cc.require(
            not path.exists() and not path.is_symlink(),
            f"Invalid build marker: {marker}",
        )

    ready = _read_build_json(target, "READY.json")
    building = _read_build_json(target, "BUILDING.json")

    cc.require(
        ready.get("state") == "READY"
        and building.get("state") == "BUILDING"
        and ready["identity"] == building["identity"],
        "Build marker mismatch",
    )

    identity = ready["identity"]
    dimension = ready["dimension"]

    cc.require(
        type(dimension) is int and dimension > 0,
        "Invalid READY dimension",
    )

    if identity.get("scope") in ("full", "smoke"):
        cc.require(
            identity.get("schema") == "manifest-index-v2" and dimension == MODEL_DIMENSION,
            "Production schema/dimension mismatch",
        )

    for key in (
        "chunk_inventory_sha256",
        "embedding_inventory_sha256",
        "catalog_sha256",
    ):
        cc.require(
            cc.valid_sha(ready.get(key)),
            f"Invalid READY hash: {key}",
        )

    expected = _read_build_json(
        target,
        "chunk_inventory.json",
        ready["chunk_inventory_sha256"],
    )

    vectors = _read_build_json(
        target,
        "embedding_inventory.json",
        ready["embedding_inventory_sha256"],
    )

    catalog = _read_build_json(
        target,
        "doc_catalog.json",
        ready["catalog_sha256"],
    )

    cc.require(
        set(expected) == set(STREAMS),
        "Invalid stream inventory",
    )

    names = identity["collections"]

    cc.require(
        set(names) == set(STREAMS)
        and len(set(names.values())) == 2
        and {getattr(c, "name", c) for c in client.list_collections()} == set(names.values()),
        "Collection membership mismatch",
    )

    all_ids: set[str] = set()

    for stream in STREAMS:
        ids = set(expected[stream])

        cc.require(
            bool(ids) and not ids.intersection(all_ids),
            "Invalid stream chunk membership",
        )

        all_ids.update(ids)

        cc.require(
            all(cc.valid_sha(v) for v in expected[stream].values()),
            "Invalid chunk digest",
        )

    cc.require(
        set(vectors) == all_ids and all(cc.valid_sha(v) for v in vectors.values()),
        "Embedding inventory membership mismatch",
    )

    cc.require(
        set(catalog) == set(identity["doc_ids"]) and len(catalog) == ready["docs"],
        "Catalog document membership mismatch",
    )

    file_ids: set[str] = set()
    catalog_chunks: dict[str, set[str]] = {s: set() for s in STREAMS}
    owners: dict[str, str] = {}

    for doc, entry in catalog.items():
        cc.require(
            entry["doc_id"] == doc,
            "Catalog document identity mismatch",
        )

        for fid, file in entry["files"].items():
            cc.require(
                fid not in file_ids and file["file_id"] == fid and file["doc_id"] == doc,
                "Catalog file identity mismatch",
            )

            file_ids.add(fid)
            ids = file["chunk_ids"]
            stream = file["stream"]

            cc.require(
                stream in STREAMS
                and len(ids) == len(set(ids)) == file["n_chunks"]
                and not set(ids).intersection(owners),
                "Catalog chunk membership mismatch",
            )

            catalog_chunks[stream].update(ids)
            owners.update({cid: fid for cid in ids})

    cc.require(
        file_ids == set(identity["file_ids"]) and len(file_ids) == ready["files"],
        "Catalog file membership mismatch",
    )

    for stream in STREAMS:
        seen: dict[str, str] = {}

        for chunk in _read_collection(client, names[stream], vectors, dimension):
            cid = chunk.metadata["chunk_id"]

            cc.require(
                cid not in seen
                and owners.get(cid) == chunk.metadata["file_id"]
                and chunk.metadata["stream"] == stream,
                "Stored chunk ownership mismatch",
            )

            seen[cid] = _chunk_digest(chunk)

        cc.require(
            seen == expected[stream]
            and set(seen) == catalog_chunks[stream]
            and len(seen) == ready["chunks"][stream]
            and client.get_collection(
                name=names[stream],
                embedding_function=None,
            ).count()
            == len(seen),
            f"Independent readback mismatch: {stream}",
        )

    return ready


def verify_persisted_index(target: Path) -> dict[str, Any]:
    """Verify an existing database after its writer process has exited."""
    target = target.resolve(strict=True)

    cc._contained(target, "READY.json", directory=False)
    cc._contained(target, "chroma/chroma.sqlite3", directory=False)

    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=str(target / "chroma"),
        settings=Settings(anonymized_telemetry=False),
    )

    return verify_index_records(target, client)


def _source_identity(repo: Path) -> dict[str, Any]:
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        text=True,
    ).strip()

    return {
        "git_head": head,
        "source_sha256": {p: cc.sha256((repo / p).read_bytes()) for p in SOURCE_FILES},
    }


def build_manifest_index(
    repo: Path,
    *,
    scope: str,
    doc_ids: Sequence[str] | None,
    model_revision: str,
    model_cache_dir: Path,
) -> Path:
    """Production orchestration. Do not call during G2."""
    cc.require(
        re.fullmatch(r"[0-9a-f]{40}", model_revision) is not None,
        "Exact model revision required",
    )

    repo = repo.resolve(strict=True)

    cfg = load_config(
        repo / "configs/corpus_v1.yaml",
        repo / "configs/base.yaml",
        allow_manifest_preflight=True,
    )

    validate_policy(cfg)

    spec = cc.CorpusSpec.from_cfg(cfg)
    contract = cc.load_contract(repo, spec)

    files = select_files(
        contract,
        scope,
        doc_ids,
    )

    cc.validate_physical(repo, contract)

    source = _source_identity(repo)

    snapshot, model_identity = resolve_cached_model(
        model_cache_dir,
        model_revision,
    )

    effective_cfg = {k: v for k, v in cfg.items() if k not in {"_config_path", "_base_path"}}

    versions = {
        p: version(p)
        for p in (
            "PyMuPDF",
            "langchain-core",
            "langchain-text-splitters",
            "chromadb",
            "langchain-huggingface",
            "sentence-transformers",
            "torch",
            "huggingface-hub",
        )
    }

    parent_rel = "data_index/corpus_v1_smoke" if scope == "smoke" else "data_index/corpus_v1"

    cc._contained(
        repo,
        "data_index",
        directory=True,
    )

    parent = repo / parent_rel
    parent.mkdir(exist_ok=True)

    parent = cc._contained(
        repo,
        parent_rel,
        directory=True,
    )

    build_id = uuid4().hex
    target = parent / build_id

    names = dict(cfg["index"]["collections"])

    identity = {
        "schema": "manifest-index-v2",
        "build_id": build_id,
        "scope": scope,
        "release": spec.release,
        "manifest_sha256": spec.manifest_sha256,
        "snapshot_sha256": spec.metadata_snapshot_sha256,
        "snapshot_meta_sha256": spec.metadata_meta_sha256,
        "effective_inventory_sha256": spec.effective_inventory_sha256,
        "doc_ids": sorted({f.doc_id for f in files}),
        "file_ids": sorted(f.file_id for f in files),
        "source": source,
        "config_sha256": cc.sha256(_json_bytes(effective_cfg)),
        "chunking": CHUNKING,
        "embedding": {
            **EMBEDDINGS,
            **model_identity,
            "dimension": MODEL_DIMENSION,
        },
        "python": sys.version.split()[0],
        "packages": versions,
        "collections": names,
    }

    def factory(directory: Path) -> Backend:
        # Lazy imports; model is loaded only during an authorized build.
        import chromadb
        from chromadb.config import Settings

        embed = load_local_embedder(snapshot)

        client = chromadb.PersistentClient(
            path=str(directory / "chroma"),
            settings=Settings(anonymized_telemetry=False),
        )

        backend = ChromaBackend(client, names, embed)

        # Production must use the confirmed model dimension.
        backend.dimension = MODEL_DIMENSION

        return backend

    def final_check() -> None:
        cc.require(
            _source_identity(repo) == source,
            "Source changed during build",
        )

        cc.require(
            resolve_cached_model(model_cache_dir, model_revision)[1] == model_identity,
            "Model cache changed during build",
        )

        cc.load_contract(repo, spec)
        cc.validate_physical(repo, contract)

    _run_build(
        target,
        identity,
        files,
        contract.metadata,
        lambda f: prepare_file(
            repo,
            f,
            contract.metadata[f.doc_id],
            cfg,
        ),
        factory,
        final_check,
    )

    return target
