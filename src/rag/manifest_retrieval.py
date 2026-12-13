"""Manifest retrieval core: accepted smoke only, explicit immutable scopes."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from src.core.config import load_config
from src.core.schemas import RetrievedNode
from src.rag import corpus_contract as cc
from src.rag.fusion_rrf import rrf_fusion

# ============================================================
# 1. ACCEPTED DEVELOPMENT BUILD AND POLICY
# ============================================================

BUILD_ID = "fcc4f9e2913e4d9c8051fa4460df3221"

ACCEPTANCE_SHA = "f112be3f913596266bd8817a25a21830a48b20c85aa44cc80249fa5d76b13762"

STREAMS = ("narasi", "sitasi")

FIELDS = ("tahun", "prodi", "penulis", "pembimbing")

REF_RE = re.compile(
    r"(?<!\w)(?:UNS_INF_[A-Z0-9_]+(?:[/\\][A-Z0-9_.-]+)?|[A-Z]\d{7}|"
    r"bab_[1-5]\.pdf|daftar_pustaka\.pdf)(?!\w)",
    re.I,
)


def need(condition: bool, message: str) -> None:
    cc.require(condition, message)


def normal(value: str) -> str:
    return cc._normalize(value) or ""


def supervisor_key(value: str) -> str:
    """Conservative academic title aliases; no fuzzy substring matching."""
    words = re.findall(r"\w+", normal(value).replace(".", ""))

    while words and words[0] in {"prof", "dr", "drs", "dra", "ir"}:
        words.pop(0)

    while words and words[-1] in {
        "st",
        "ssi",
        "skom",
        "mt",
        "msi",
        "mkom",
        "meng",
        "msc",
        "phd",
        "mcs",
    }:
        words.pop()

    return " ".join(words)


def intersect(
    a: frozenset[str] | None,
    b: frozenset[str] | None,
) -> frozenset[str] | None:
    if a is None:
        return b

    if b is None:
        return a

    return a & b


# ============================================================
# 2. IMMUTABLE RETRIEVAL SCOPE
# ============================================================


@dataclass(frozen=True)
class Scope:
    docs: frozenset[str] | None = None
    files: frozenset[str] | None = None

    def narrow(self, other: Scope) -> Scope:
        return Scope(
            intersect(self.docs, other.docs),
            intersect(self.files, other.files),
        )

    def allows(self, node: RetrievedNode) -> bool:
        return (self.docs is None or node.doc_id in self.docs) and (
            self.files is None or node.metadata["file_id"] in self.files
        )


@dataclass(frozen=True)
class Plan:
    original: str
    semantic: str
    scope: Scope
    status: str
    constraints: tuple[tuple[str, str | int], ...]
    full_matches: int
    indexed_matches: int

    def narrow(self, scope: Scope) -> Plan:
        """Counts describe initial resolution; scope can only narrow."""
        return replace(
            self,
            scope=self.scope.narrow(scope),
        )

    def expand(self, semantic: str, restriction: Scope) -> Plan:
        """Expansion must inherit, never replace, the original scope."""
        need(
            bool(semantic.strip()) and REF_RE.search(semantic) is None,
            "Expansion must use an explicit inherited scope",
        )

        return replace(
            self.narrow(restriction),
            semantic=semantic.strip(),
        )


# ============================================================
# 3. STRICT SELF-QUERY EXTRACTION CONTRACT
# ============================================================


def parse_extraction(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(
            raw,
            object_pairs_hook=cc._unique_object,
            parse_constant=cc._reject_constant,
        )

    except (ValueError, TypeError) as exc:
        raise cc.ContractError("Invalid self-query JSON") from exc

    need(
        isinstance(value, dict),
        "Invalid self-query fields: expected object",
    )

    expected_fields = {
        *FIELDS,
        "semantic_query",
        "unsupported",
    }

    actual_fields = set(value)
    missing = sorted(expected_fields - actual_fields)
    extra_count = len(actual_fields - expected_fields)

    need(
        not missing and extra_count == 0,
        f"Invalid self-query fields: missing={missing}; extra_count={extra_count}",
    )

    need(
        type(value["unsupported"]) is bool and not value["unsupported"],
        "Unsupported metadata expression",
    )

    need(
        isinstance(value["semantic_query"], str) and bool(value["semantic_query"].strip()),
        "Invalid semantic query",
    )

    year = value["tahun"]

    need(
        year is None or (type(year) is int and 2000 <= year <= 2030),
        "Invalid thesis year",
    )

    for field in FIELDS[1:]:
        item = value[field]

        need(
            item is None
            or (
                isinstance(item, str)
                and bool(normal(item))
                and normal(item) not in {"-", "unknown", "none", "n/a"}
            ),
            f"Invalid {field}",
        )

    return value


# ============================================================
# 4. AUTHORITATIVE METADATA RESOLVER
# ============================================================


def validate_query_constraints(
    query: str,
    extracted: Mapping[str, Any] | None = None,
) -> None:
    """Bounded language guard; reject, never synthesize or broaden a filter."""
    q = normal(query)

    # Reference clauses are not automatically thesis metadata.
    thesis = re.split(
        r"\b(?:artikel|referensi|jurnal|paper|pustaka)\b",
        q,
        maxsplit=1,
    )[0]

    position = (
        r"\bpembimbing(?:[\s_-]+(?:ke[\s-]*)?)?" r"(?:ii?|[12]|pertama(?:nya)?|kedua(?:nya)?)\b"
    )

    year = r"(?:19|20)\d{2}"

    operators = (
        rf"\b(?:tahun\s+)?{year}\s*"
        rf"(?:[-–—/]|\b(?:atau|dan|hingga|sampai|s\.?d\.?)\b)"
        rf"\s*(?:tahun\s+)?{year}\b",
        r"\b(?:sebelum|sesudah|setelah|sejak|antara|minimal|"
        r"maksimal|di atas|di bawah)\s+tahun\b",
        r"\btahun\s*(?:<=|>=|<|>|sebelum\b|sesudah\b|" r"setelah\b|antara\b)",
        r"\b(?:selain|bukan|kecuali|tanpa|tidak)\s+"
        r"(?:skripsi\s+)?(?:tahun|prodi|program studi|jurusan|"
        r"penulis|pengarang|pembimbing|dibimbing|karya)\b",
        r"\b(?:prodi|program studi|jurusan|penulis|pengarang|"
        r"pembimbing|dibimbing|karya)\s+"
        r"(?:(?!\b(?:tentang|mengenai|dengan metode|"
        r"yang menggunakan|yang membahas)\b)[^,;.?!])"
        r"{1,100}\b(?:atau|maupun)\s+\w",
    )

    need(
        re.search(position, q) is None
        and not any(re.search(pattern, thesis) for pattern in operators),
        "Unsupported metadata expression (guard)",
    )

    years = set(re.findall(rf"\btahun\s+({year})\b", thesis))

    years.update(re.findall(rf"\bskripsi\s+tahun\s+({year})\b", q))

    need(
        len(years) <= 1,
        "Unsupported metadata expression (guard)",
    )

    # Pre-provider validation ends here.
    if extracted is None:
        return

    if years:
        need(
            extracted["tahun"] == int(next(iter(years))),
            "Explicit thesis year omitted or mismatched",
        )

    elif re.search(rf"\btahun\s+{year}\b", q):
        # A reference year cannot silently become a thesis filter.
        need(
            extracted["tahun"] is None,
            "Ambiguous reference year filter",
        )

    cues = {
        "prodi": r"\b(?:prodi|program studi|jurusan)\s+\w",
        "penulis": (r"\b(?:karya|tulisan|ditulis oleh|" r"penulis|pengarang)\s+\w"),
        "pembimbing": (r"\b(?:dibimbing(?:\s+oleh)?|" r"pembimbing(?:nya)?)\s+\w"),
    }

    for field, pattern in cues.items():
        if re.search(pattern, thesis):
            need(
                extracted[field] is not None,
                f"Explicit metadata omitted: {field}",
            )

        elif re.search(pattern, q):
            need(
                extracted[field] is None,
                f"Ambiguous reference metadata: {field}",
            )


def resolve_plan(
    contract: cc.CorpusContract,
    indexed: frozenset[str],
    query: str,
    *,
    self_query_enabled: bool,
    raw: str | None = None,
) -> Plan:
    need(bool(query.strip()), "Empty query")

    need(
        indexed <= set(contract.metadata),
        "Invalid indexed membership",
    )

    need(
        self_query_enabled == (raw is not None),
        "Missing or unexpected extraction",
    )

    extracted = parse_extraction(raw) if raw is not None else {}

    if self_query_enabled:
        validate_query_constraints(query, extracted)

    constraints = {k: extracted[k] for k in FIELDS if extracted.get(k) is not None}

    matches = set(contract.metadata)

    # Reject invented values not explicitly mentioned in the query.
    words = " " + " ".join(re.findall(r"\w+", normal(query))) + " "

    for key, val in constraints.items():
        phrase = " " + " ".join(re.findall(r"\w+", normal(str(val)))) + " "

        need(
            phrase in words,
            f"Metadata value not stated in query: {key}",
        )

        if key == "tahun":
            matches = {d for d in matches if contract.metadata[d][key] == val}

        elif key == "pembimbing":
            name = supervisor_key(val)

            need(bool(name), "Empty supervisor name")

            # OR between supervisor I and II.
            # AND with the remaining metadata constraints.
            matches = {
                d
                for d in matches
                if any(
                    isinstance(v, str) and supervisor_key(v) == name
                    for v in (
                        contract.metadata[d]["pembimbing_1"],
                        contract.metadata[d]["pembimbing_2"],
                    )
                )
            }

        else:
            name = normal(val)

            if key == "prodi" and name in {
                "s1 informatika",
                "s-1 informatika",
            }:
                name = "informatika"

            matches = {d for d in matches if contract.metadata[d]["normalized"][key] == name}

    # Resolve explicit identities independently of self-query.
    aliases: dict[str, tuple[str, str | None]] = {
        d.casefold(): (d, None) for d in contract.metadata
    }

    aliases.update({r["nim"].casefold(): (d, None) for d, r in contract.metadata.items()})

    for f in contract.files:
        aliases[f.file_id.casefold()] = (
            f.doc_id,
            f.file_id,
        )

        aliases[f.corpus_relative_path.casefold()] = (
            f.doc_id,
            f.file_id,
        )

    refs = [m.group().rstrip(".").replace("\\", "/").casefold() for m in REF_RE.finditer(query)]

    focus_docs: set[str] = set()
    focus_files: set[str] = set()

    for ref in refs:
        if ref not in aliases:
            raise cc.ContractError("Unknown or ambiguous canonical reference")

        doc, fid = aliases[ref]

        focus_docs.add(doc)

        if fid is not None:
            focus_files.add(fid)

    need(
        len(focus_docs) <= 1 and len(focus_files) <= 1,
        "Multiple references not supported",
    )

    if focus_docs:
        matches &= focus_docs

    restricted = bool(constraints or refs)

    eligible = matches & indexed

    semantic = extracted.get("semantic_query", "").strip() if constraints else query

    # Identity is not semantic evidence about a thesis method.
    semantic = REF_RE.sub(" ", semantic or query).strip()

    need(
        bool(semantic),
        "Specify a semantic topic or use the metadata utility",
    )

    if not matches:
        status = "no_match"

    elif not eligible:
        status = "out_of_index"

    elif restricted:
        status = "applied"

    elif self_query_enabled:
        status = "no_constraint"

    else:
        status = "disabled"

    return Plan(
        query,
        semantic,
        Scope(
            frozenset(eligible) if restricted else None,
            frozenset(focus_files) if focus_files else None,
        ),
        status,
        tuple(sorted(constraints.items())),
        len(matches),
        len(eligible),
    )


# ============================================================
# 5. CANONICAL METADATA UTILITY
# ============================================================


def page_summary(
    contract: cc.CorpusContract,
    indexed: frozenset[str],
    reference: str,
    *,
    scope: Scope,
) -> dict[str, Any]:
    """Explicit core-page count utility, never a fuzzy basename lookup."""
    key = reference.replace("\\", "/").casefold()

    files = [
        f
        for f in contract.files
        if key
        in {
            f.doc_id.casefold(),
            f.nim.casefold(),
            f.file_id.casefold(),
            f.corpus_relative_path.casefold(),
        }
    ]

    need(
        bool(files) and len({f.doc_id for f in files}) == 1,
        "Unknown canonical reference",
    )

    need(
        files[0].doc_id in indexed,
        "Reference outside accepted index",
    )

    need(
        all(
            (scope.docs is None or f.doc_id in scope.docs)
            and (scope.files is None or f.file_id in scope.files)
            for f in files
        ),
        "Metadata utility outside active scope",
    )

    return {
        "doc_id": files[0].doc_id,
        "file_ids": sorted(f.file_id for f in files),
        "physical_core_pages": sum(f.effective_pages for f in files),
    }


# ============================================================
# 6. RECORD AND RANKING CONTRACT
# ============================================================


def _node(
    cid: str,
    text: str,
    meta: Mapping[str, Any],
    score: float,
) -> RetrievedNode:
    need(
        cid == meta["chunk_id"] and math.isfinite(score),
        "Invalid retrieval record",
    )

    return RetrievedNode(
        cid,
        meta["doc_id"],
        score,
        text,
        dict(meta),
        stream=meta["stream"],
        bab_label=meta["bab_label"],
    )


def rank_sparse(
    scores: Sequence[float],
    token_sets: Sequence[set[str]],
    query: set[str],
    rows: Sequence[RetrievedNode],
    eligible: set[str],
    k: int,
) -> list[int]:
    need(
        len(scores) == len(rows) == len(token_sets),
        "BM25 cardinality mismatch",
    )

    need(
        all(math.isfinite(float(s)) for s in scores),
        "Nonfinite BM25 score",
    )

    # Retain global scores. Mask candidates BEFORE top-k.
    indices = [
        i for i, row in enumerate(rows) if row.chunk_id in eligible and query & token_sets[i]
    ]

    return sorted(
        indices,
        key=lambda i: (
            -float(scores[i]),
            rows[i].chunk_id,
        ),
    )[:k]


def strict_fusion(
    dense: list[RetrievedNode],
    sparse: list[RetrievedNode],
    k: int,
) -> list[RetrievedNode]:
    seen: dict[str, RetrievedNode] = {}

    for nodes in (dense, sparse):
        need(
            len({n.chunk_id for n in nodes}) == len(nodes),
            "Duplicate input rank",
        )

        for n in nodes:
            need(
                math.isfinite(n.score),
                "Nonfinite input score",
            )

            prev = seen.get(n.chunk_id)

            need(
                prev is None
                or (
                    prev.doc_id,
                    prev.text,
                    prev.metadata,
                )
                == (
                    n.doc_id,
                    n.text,
                    n.metadata,
                ),
                "RRF identity conflict",
            )

            seen[n.chunk_id] = n

    # Reuse the existing RRF formula; sort the full union for stable ties.
    fused = rrf_fusion(
        dense,
        sparse,
        k=60,
        top_k=len(seen),
    )

    return sorted(
        fused,
        key=lambda n: (-n.score, n.chunk_id),
    )[:k]


@dataclass
class SearchResult:
    dense: list[RetrievedNode]
    sparse: list[RetrievedNode]
    nodes: list[RetrievedNode]
    eligible_chunks: int
    dense_k: int
    sparse_k: int
    top_k: int


# ============================================================
# 7. SESSION-BOUND HYBRID RETRIEVAL
# ============================================================


class RetrievalSession:
    """Session-local BM25 cache bound to one verified immutable build."""

    def __init__(
        self,
        contract: cc.CorpusContract,
        indexed: frozenset[str],
        collections: Mapping[str, Any],
        rows: Mapping[str, list[RetrievedNode]],
        embed: Callable[[str], list[float]],
    ) -> None:
        self.contract = contract
        self.indexed = indexed
        self._collections = dict(collections)

        self._rows = {s: sorted(rows[s], key=lambda n: n.chunk_id) for s in STREAMS}

        self._embed = embed

        self._bm25: dict[str, tuple[Any, list[set[str]]]] = {}

    def plan(
        self,
        query: str,
        *,
        enabled: bool,
        raw: str | None = None,
    ) -> Plan:
        return resolve_plan(
            self.contract,
            self.indexed,
            query,
            self_query_enabled=enabled,
            raw=raw,
        )

    def search(
        self,
        plan: Plan,
        *,
        stream: str,
        mode: str,
        dense_k: int,
        sparse_k: int,
        top_k: int,
    ) -> SearchResult:
        need(
            stream in STREAMS and mode in {"dense", "hybrid"},
            "Invalid retrieval mode/stream",
        )

        need(
            all(type(k) is int and 1 <= k <= 400 for k in (dense_k, sparse_k, top_k)),
            "Invalid depth",
        )

        rows = self._rows[stream]

        eligible = {n.chunk_id: n for n in rows if plan.scope.allows(n)}

        # An empty scope never invokes the model or the retriever.
        if not eligible:
            return SearchResult(
                [],
                [],
                [],
                0,
                dense_k,
                sparse_k,
                top_k,
            )

        col = self._collections[stream]

        need(
            col.count() == len(rows),
            "Collection count drift",
        )

        clauses: list[dict[str, Any]] = []

        for field, ids in (
            ("doc_id", plan.scope.docs),
            ("file_id", plan.scope.files),
        ):
            if ids is not None:
                clauses.append({field: {"$in": sorted(ids)}})

        kwargs: dict[str, Any] = {}

        if clauses:
            kwargs["where"] = clauses[0] if len(clauses) == 1 else {"$and": clauses}

        n = min(dense_k, len(eligible))

        # Native Chroma filter is applied before candidate selection.
        result = col.query(
            query_embeddings=[self._embed(plan.semantic)],
            n_results=n,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
            **kwargs,
        )

        ids, texts, metas, distances = (
            result[k][0]
            for k in (
                "ids",
                "documents",
                "metadatas",
                "distances",
            )
        )

        need(
            len(ids) == len(texts) == len(metas) == len(distances) == n and len(set(ids)) == n,
            "Dense cardinality mismatch",
        )

        dense = []

        for cid, text, meta, distance in zip(
            ids,
            texts,
            metas,
            distances,
            strict=True,
        ):
            original = eligible.get(cid)

            need(
                original is not None
                and text == original.text
                and json.dumps(meta, sort_keys=True)
                == json.dumps(original.metadata, sort_keys=True),
                "Dense out-of-scope or record drift",
            )

            node = _node(cid, text, meta, float(distance))
            node.score_dense = node.score

            dense.append(node)

        dense.sort(key=lambda x: (x.score, x.chunk_id))

        sparse = (
            self._sparse(
                stream,
                plan.semantic,
                set(eligible),
                sparse_k,
            )
            if mode == "hybrid"
            else []
        )

        nodes = strict_fusion(dense, sparse, top_k) if mode == "hybrid" else dense[:top_k]

        need(
            all(n.chunk_id in eligible and plan.scope.allows(n) for n in nodes),
            "Final scope violation",
        )

        return SearchResult(
            dense,
            sparse,
            nodes,
            len(eligible),
            dense_k,
            sparse_k,
            top_k,
        )

    def _sparse(
        self,
        stream: str,
        query: str,
        eligible: set[str],
        k: int,
    ) -> list[RetrievedNode]:
        from rank_bm25 import BM25Okapi

        from src.rag import retrieve_sparse as rs

        try:
            version("Sastrawi")

        except PackageNotFoundError:
            pass

        else:
            raise cc.ContractError("Unexpected competing Sastrawi distribution")

        need(
            version("rank-bm25") == "0.2.2"
            and version("PySastrawi") == "1.2.1"
            and rs._SASTRAWI_AVAILABLE
            and rs._STEMMER is not None,
            "Pinned stemmer unavailable",
        )

        rows = self._rows[stream]

        # Build global stream statistics once per verified session.
        if stream not in self._bm25:
            tokens = [rs._tokenize(n.text, use_sastrawi=True) for n in rows]

            need(any(tokens), "Empty BM25 corpus")

            self._bm25[stream] = (
                BM25Okapi(
                    tokens,
                    k1=1.5,
                    b=0.75,
                ),
                [set(t) for t in tokens],
            )

        bm25, token_sets = self._bm25[stream]

        tokens = rs._tokenize(
            query,
            use_sastrawi=True,
        )

        if not tokens:
            return []

        scores = [float(s) for s in bm25.get_scores(tokens)]

        indices = rank_sparse(
            scores,
            token_sets,
            set(tokens),
            rows,
            eligible,
            k,
        )

        return [
            replace(
                rows[i],
                score=float(scores[i]),
                score_sparse=float(scores[i]),
                metadata=dict(rows[i].metadata),
            )
            for i in indices
        ]

    def citation_samples(self) -> list[RetrievedNode]:
        """Bounded TI-10 diagnostic: first/middle/last chunk per thesis."""
        samples = []

        for doc in sorted(self.indexed):
            rows = [n for n in self._rows["sitasi"] if n.doc_id == doc]

            if rows:
                samples.extend(
                    replace(
                        rows[i],
                        metadata=dict(rows[i].metadata),
                    )
                    for i in sorted(
                        {
                            0,
                            len(rows) // 2,
                            len(rows) - 1,
                        }
                    )
                )

        return samples


# ============================================================
# 8. STRICT ACCEPTED INDEX OPENING
# ============================================================


def open_smoke(
    repo: Path,
    acceptance_path: Path,
) -> RetrievalSession:
    """Only the approved G3 build; no create/reset/legacy fallback."""
    repo = repo.resolve(strict=True)

    raw = acceptance_path.read_bytes()

    need(
        cc.sha256(raw) == ACCEPTANCE_SHA,
        "Unaccepted G3 evidence",
    )

    acceptance = json.loads(raw)

    need(
        acceptance["state"] == "G3_TECHNICAL_PASS" and acceptance["build_id"] == BUILD_ID,
        "Unaccepted smoke build",
    )

    from src.rag import manifest_ingest as mi

    target = cc._contained(
        repo,
        f"data_index/corpus_v1_smoke/{BUILD_ID}",
        directory=True,
    )

    need(
        Path(acceptance["target"]) == target,
        "Smoke target drift",
    )

    ready = mi._read_build_json(
        target,
        "READY.json",
        acceptance["ready_sha256"],
    )

    ident = ready["identity"]

    cfg = load_config(
        repo / "configs/corpus_v1.yaml",
        repo / "configs/base.yaml",
        allow_manifest_preflight=True,
    )

    mi.validate_policy(cfg)

    spec = cc.CorpusSpec.from_cfg(cfg)
    contract = cc.load_contract(repo, spec)

    need(
        ident["scope"] == "smoke"
        and ident["build_id"] == BUILD_ID
        and ident["schema"] == "manifest-index-v2"
        and ready["dimension"] == 384,
        "Invalid smoke identity",
    )

    frozen = {
        "release": spec.release,
        "manifest_sha256": spec.manifest_sha256,
        "snapshot_sha256": spec.metadata_snapshot_sha256,
        "snapshot_meta_sha256": spec.metadata_meta_sha256,
        "effective_inventory_sha256": spec.effective_inventory_sha256,
    }

    for key, expected in frozen.items():
        need(
            ident[key] == expected,
            f"Frozen identity drift: {key}",
        )

    selected = mi.select_files(
        contract,
        "smoke",
        ident["doc_ids"],
    )

    selection = {
        "release": spec.release,
        "manifest_sha256": spec.manifest_sha256,
        "snapshot_sha256": spec.metadata_snapshot_sha256,
        "doc_ids": sorted(ident["doc_ids"]),
        "file_ids": sorted(f.file_id for f in selected),
    }

    need(
        cc.sha256(mi._json_bytes(selection)) == acceptance["selection_sha256"],
        "Subset drift",
    )

    need(
        ident["file_ids"] == selection["file_ids"],
        "File identity drift",
    )

    effective = {k: v for k, v in cfg.items() if k not in {"_config_path", "_base_path"}}

    need(
        cc.sha256(mi._json_bytes(effective)) == ident["config_sha256"],
        "Ingestion config drift",
    )

    for path, digest in ident["source"]["source_sha256"].items():
        need(
            cc.sha256((repo / path).read_bytes()) == digest,
            f"Ingestion source drift: {path}",
        )

    for package, expected in ident["packages"].items():
        need(
            version(package) == expected,
            f"Build dependency drift: {package}",
        )

    model = ident["embedding"]

    snapshot, model_identity = mi.resolve_cached_model(
        Path(model["cache_dir"]),
        model["revision"],
    )

    need(
        model
        == {
            **mi.EMBEDDINGS,
            **model_identity,
            "dimension": 384,
        }
        and model_identity["inventory_sha256"] == acceptance["model_inventory_sha256"],
        "Model drift",
    )

    for marker in ("FAILED.json", "READY.pending.json"):
        need(
            not (target / marker).exists() and not (target / marker).is_symlink(),
            "Invalid build marker",
        )

    cc._contained(
        target,
        "chroma/chroma.sqlite3",
        directory=False,
    )

    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(
        path=str(target / "chroma"),
        settings=Settings(anonymized_telemetry=False),
    )

    need(
        mi.verify_index_records(target, client) == ready,
        "Independent storage mismatch",
    )

    names = ident["collections"]

    vectors = mi._read_build_json(
        target,
        "embedding_inventory.json",
        ready["embedding_inventory_sha256"],
    )

    expected = mi._read_build_json(
        target,
        "chunk_inventory.json",
        ready["chunk_inventory_sha256"],
    )

    rows: dict[str, list[RetrievedNode]] = {s: [] for s in STREAMS}

    for s in STREAMS:
        seen: dict[str, str] = {}

        for doc in mi._read_collection(
            client,
            names[s],
            vectors,
            384,
        ):
            cid = doc.metadata["chunk_id"]

            need(
                cid not in seen,
                "Duplicate stored ID",
            )

            seen[cid] = mi._chunk_digest(doc)

            rows[s].append(
                _node(
                    cid,
                    doc.page_content,
                    doc.metadata,
                    0.0,
                )
            )

        need(
            seen == expected[s],
            "BM25 source inventory mismatch",
        )

    # Lazy loading: empty scopes never require model inference.
    embedder: Callable[[list[str]], list[list[float]]] | None = None

    def embed(query: str) -> list[float]:
        nonlocal embedder

        if embedder is None:
            embedder = mi.load_local_embedder(snapshot)

        vectors = embedder([query])

        need(
            len(vectors) == 1,
            "Query embedding count mismatch",
        )

        mi.vector_digest(vectors[0], 384)

        return vectors[0]

    return RetrievalSession(
        contract,
        frozenset(ident["doc_ids"]),
        {
            s: client.get_collection(
                name=names[s],
                embedding_function=None,
            )
            for s in STREAMS
        },
        rows,
        embed,
    )


# ============================================================
# 9. LIVE SELF-QUERY PROVIDER ADAPTER
# ============================================================

SELF_QUERY_PROMPT = """
Anda adalah ekstraktor metadata untuk sistem retrieval dokumen skripsi.

Keluarkan HANYA satu objek JSON dengan tepat enam field:
{
  "semantic_query": "topik pencarian",
  "tahun": null,
  "prodi": null,
  "penulis": null,
  "pembimbing": null,
  "unsupported": false
}

ATURAN EKSTRAKSI:

1. tahun:
   Tahun publikasi skripsi yang diminta, berupa integer.
   Jangan mengambil tahun artikel atau referensi sebagai tahun skripsi.

2. prodi:
   Nama program studi skripsi.
   Frasa prodi, program studi, dan jurusan dapat menandai
   constraint program studi apabila secara eksplisit
   membatasi skripsi yang dicari.
   Salin nilai yang disebut pengguna.

3. penulis:
   Nama penulis skripsi.
   Frasa karya, tulisan, ditulis oleh, penulis, dan
   pengarang dapat menandai constraint penulis skripsi.
   Jangan mengambil penulis artikel referensi.

4. pembimbing:
   Nama dosen pembimbing skripsi.
   Field ini mencocokkan Pembimbing I ATAU Pembimbing II.
   Tidak dapat membatasi posisi pembimbing tertentu.

5. Beberapa field berbeda boleh digunakan bersamaan.
   Semua constraint tersebut diterapkan dengan logika AND.
   Jangan menghilangkan satu pun constraint eksplisit.

6. unsupported:
   Isi true apabila terdapat constraint metadata yang
   tidak dapat direpresentasikan oleh schema ini.
   Termasuk rentang tahun, negasi metadata, OR,
   beberapa nilai untuk satu field, dan pembatasan
   khusus Pembimbing I atau Pembimbing II.
   Jangan menyederhanakan constraint unsupported
   menjadi constraint yang lebih luas.
   Jika unsupported=true, pertahankan maksud pertanyaan
   dan isi seluruh field metadata dengan null.

7. semantic_query:
   Pertahankan topik, tujuan, metode, objek penelitian,
   dan informasi referensi yang relevan.
   Pisahkan hanya metadata skripsi yang sudah diekstrak.
   Tahun atau nama penulis referensi tetap dipertahankan
   jika menjadi bagian penting dari topik pencarian.

8. Jika metadata tidak disebut, gunakan null.
   Jangan menebak, mengarang, atau melengkapi nama.
   Jangan menolak pertanyaan hanya karena metadata
   tidak disebut atau nilai metadata belum dikenal.

CONTOH:

Input: Bagaimana pengujian skripsi karya Sinta Ilustrasi?
Output:
{"semantic_query":"pengujian skripsi","tahun":null,"prodi":null,"penulis":"Sinta Ilustrasi","pembimbing":null,"unsupported":false}

Input: Apa algoritma skripsi dari program studi Matematika?
Output:
{"semantic_query":"algoritma skripsi","tahun":null,"prodi":"Matematika","penulis":null,"pembimbing":null,"unsupported":false}

Input: Jelaskan metode skripsi dibimbing Raka Ilustrasi.
Output:
{"semantic_query":"metode skripsi","tahun":null,"prodi":null,"penulis":null,"pembimbing":"Raka Ilustrasi","unsupported":false}

Input: Apa hasil penelitian dengan Raka Ilustrasi khusus sebagai pembimbing pertama?
Output:
{"semantic_query":"hasil penelitian dengan Raka Ilustrasi khusus sebagai pembimbing pertama","tahun":null,"prodi":null,"penulis":null,"pembimbing":null,"unsupported":true}

Input: Apa metode skripsi tahun 2023 yang mengutip artikel tahun 2018?
Output:
{"semantic_query":"metode skripsi yang mengutip artikel tahun 2018","tahun":2023,"prodi":null,"penulis":null,"pembimbing":null,"unsupported":false}
"""


RUNTIME_POLICY_SHA256 = "71678ecabd5302af2248a144fcca0b94cef2b97b5222e2b0c5748d06d6a2093b"


def runtime_policy_digest(policy: Mapping[str, Any]) -> str:
    """Fingerprint canonical policy content, independent of formatting."""
    return cc.sha256(
        json.dumps(
            dict(policy),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    )


def load_runtime_policy(repo: Path) -> dict[str, Any]:
    """Separate development LLM policy; never merge into ingestion config."""
    path = cc._contained(
        repo.resolve(strict=True),
        "configs/manifest_llm.json",
        directory=False,
    )

    value = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=cc._unique_object,
        parse_constant=cc._reject_constant,
    )

    if not isinstance(value, dict) or runtime_policy_digest(value) != RUNTIME_POLICY_SHA256:
        raise cc.ContractError("Unapproved manifest LLM policy")

    return value


def _runtime_llm(
    repo: Path,
    policy: Mapping[str, Any],
) -> Any:
    """Explicit model and endpoint; credentials only from environment/.env."""
    import os

    from dotenv import dotenv_values
    from langchain_groq import ChatGroq

    key = os.getenv("GROQ_API_KEY") or dotenv_values(repo / ".env").get("GROQ_API_KEY")

    if not key:
        raise cc.ContractError("GROQ_API_KEY not configured")

    sq = policy["self_query"]

    kwargs: dict[str, Any] = {
        "model": policy["model"],
        "api_key": key,
        "base_url": policy["api_base"],
        "temperature": sq["temperature"],
        "max_tokens": sq["max_tokens"],
        "timeout": policy["timeout_seconds"],
        "max_retries": policy["max_retries"],
    }

    return ChatGroq(**kwargs)


def self_query_response_format() -> dict[str, Any]:
    """Strict provider schema; nullable fields are still required."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "thesis_self_query_v1",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "semantic_query": {"type": "string"},
                    "tahun": {"type": ["integer", "null"]},
                    "prodi": {"type": ["string", "null"]},
                    "penulis": {"type": ["string", "null"]},
                    "pembimbing": {"type": ["string", "null"]},
                    "unsupported": {"type": "boolean"},
                },
                "required": [
                    "semantic_query",
                    "tahun",
                    "prodi",
                    "penulis",
                    "pembimbing",
                    "unsupported",
                ],
                "additionalProperties": False,
            },
        },
    }


def extract_live(
    repo: Path,
    policy: Mapping[str, Any],
    query: str,
) -> tuple[str, dict[str, Any]]:
    """Explicit live extraction; never fall back to unrestricted search."""
    need(
        runtime_policy_digest(policy) == RUNTIME_POLICY_SHA256,
        "Unapproved manifest LLM policy",
    )

    need(bool(query.strip()), "Empty query")

    # Reject known unsupported expressions before any provider request.
    validate_query_constraints(query)

    sq = policy["self_query"]
    response_format = self_query_response_format()

    try:
        llm = _runtime_llm(repo, policy)

    except Exception as exc:
        raise cc.ContractError(f"Self-query initialization error: {type(exc).__name__}") from None

    need(
        llm.model_name == policy["model"]
        and llm.groq_api_base == policy["api_base"]
        and llm.max_tokens == sq["max_tokens"]
        and llm.max_retries == policy["max_retries"]
        and llm.request_timeout == policy["timeout_seconds"]
        and llm.temperature in (0.0, 1e-8),
        "Effective self-query configuration mismatch",
    )

    try:
        response = llm.invoke(
            [
                ("system", SELF_QUERY_PROMPT),
                ("human", query),
            ],
            reasoning_effort=sq["reasoning_effort"],
            response_format=response_format,
        )

    except Exception as exc:
        status = getattr(exc, "status_code", None)

        raise cc.ContractError(
            f"Self-query provider error: " f"{type(exc).__name__}, HTTP {status}"
        ) from None

    meta = response.response_metadata or {}

    need(
        meta.get("finish_reason") == "stop",
        "Incomplete self-query response",
    )

    need(
        meta.get("model_name") == policy["model"],
        "Reported self-query model mismatch",
    )

    raw = response.content

    if not isinstance(raw, str):
        raise cc.ContractError("Invalid self-query response type")

    extracted = parse_extraction(raw)

    validate_query_constraints(query, extracted)

    return raw, {
        "provider_class": type(llm).__name__,
        "model": llm.model_name,
        "reported_model": meta["model_name"],
        "temperature": llm.temperature,
        "max_tokens": llm.max_tokens,
        "max_retries": llm.max_retries,
        "reasoning_effort": sq["reasoning_effort"],
        "response_format": sq["response_format"],
        "response_format_sha256": runtime_policy_digest(response_format),
        "finish_reason": meta["finish_reason"],
        "system_fingerprint": meta.get("system_fingerprint"),
        "usage": (response.usage_metadata or meta.get("token_usage")),
        "runtime_policy_sha256": runtime_policy_digest(policy),
        "prompt_sha256": cc.sha256(SELF_QUERY_PROMPT.encode("utf-8")),
    }
