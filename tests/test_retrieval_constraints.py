"""Synthetic DP3 tests; never use the production index or an LLM."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

from src.rag import corpus_contract as cc
from src.rag import manifest_retrieval as mr

A = "UNS_INF_L0199999"
B = "UNS_INF_L0199998"
C = "UNS_INF_L0199997"


def extraction(**changes):
    return json.dumps(
        dict(
            semantic_query="metode",
            tahun=None,
            prodi=None,
            penulis=None,
            pembimbing=None,
            unsupported=False,
        )
        | changes
    )


def fixture() -> cc.CorpusContract:
    records: dict[str, dict[str, Any]] = {}
    files: list[cc.CorpusFile] = []

    for doc, year, author, p1, p2 in (
        (
            A,
            2024,
            "Penulis Alpha",
            "Dr. Pembimbing Satu, M.Kom.",
            None,
        ),
        (
            B,
            2025,
            "Penulis Beta",
            "Pembimbing Dua",
            "Prof. Pembimbing Satu, S.T.",
        ),
        (
            C,
            2026,
            "Penulis Gamma",
            "Pembimbing Tiga",
            None,
        ),
    ):
        records[doc] = dict(
            nim=doc[-8:],
            tahun=year,
            pembimbing_1=p1,
            pembimbing_2=p2,
            normalized={
                "penulis": mr.normal(author),
                "prodi": "informatika",
            },
        )

        for part, (filename, stream, bab) in cc.PARTS.items():
            files.append(
                cc.CorpusFile(
                    f"{doc}__{part}",
                    doc,
                    doc[-8:],
                    1,
                    part,
                    f"{doc}/{filename}",
                    "a" * 64,
                    1,
                    2,
                    "ORIGINAL_RETAINED",
                    stream,
                    bab,
                )
            )

    return cc.CorpusContract(
        spec=cc.CorpusSpec(
            release="synthetic",
            manifest_sha256="a" * 64,
            metadata_snapshot_sha256="a" * 64,
            metadata_meta_sha256="a" * 64,
            effective_inventory_sha256="a" * 64,
            expected_docs=3,
            expected_files=18,
            expected_bytes=18,
            expected_pages=36,
        ),
        files=tuple(files),
        metadata=records,
    )


# Metadata-only replay reconstructed from the actual GPT-OSS 120B
# Prompt V2 screening records. This is not a new inference result.
SCREENING_REPLAY = (
    (
        "SQ01",
        "Jelaskan metode skripsi karya Alya Contoh",
        {"penulis": "Alya Contoh"},
        {"penulis": "Alya Contoh"},
    ),
    (
        "SQ02",
        "Apa metode skripsi yang dibimbing Bima Contoh?",
        {"pembimbing": "Bima Contoh"},
        {"pembimbing": "Bima Contoh"},
    ),
    (
        "SQ03",
        "Jelaskan metode skripsi program studi Informatika",
        {"prodi": "Informatika"},
        {"prodi": "Informatika"},
    ),
    (
        "SQ04",
        "Jelaskan metode skripsi tahun 2024 prodi Informatika "
        "penulis Alya Contoh dibimbing Bima Contoh",
        {
            "tahun": 2024,
            "prodi": "Informatika",
            "penulis": "Alya Contoh",
            "pembimbing": "Bima Contoh",
        },
        {
            "tahun": 2024,
            "prodi": "Informatika",
            "penulis": "Alya Contoh",
            "pembimbing": "Bima Contoh",
        },
    ),
    (
        "SQ05",
        "Bagaimana evaluasi performa metode klasifikasi?",
        {},
        {},
    ),
    (
        "SQ06",
        "Jelaskan metode pada skripsi tahun 2024 " "yang mengutip artikel tahun 2020",
        {"tahun": 2024},
        {"tahun": 2024},
    ),
    (
        "SQ07",
        "Jelaskan metode penelitian skripsi tahun 2001",
        {"tahun": 2001},
        {"tahun": 2001},
    ),
    (
        "SQ08",
        "Jelaskan metode penelitian skripsi tahun 2015",
        {"tahun": 2015},
        {"tahun": 2015},
    ),
    (
        "SQ09",
        "Jelaskan metode skripsi antara tahun 2020 dan 2024",
        {"unsupported": True},
        {"unsupported": True},
    ),
    (
        "SQ10",
        "Jelaskan metode skripsi tahun 2022 atau 2024",
        {"unsupported": True},
        {"unsupported": True},
    ),
    (
        "SQ11",
        "Jelaskan metode skripsi selain tahun 2024",
        {"unsupported": True},
        {"unsupported": True},
    ),
    (
        "SQ12",
        "Jelaskan metode skripsi dengan Bima Contoh "
        "khusus sebagai pembimbing II, bukan pembimbing I",
        {"unsupported": True},
        {"unsupported": True},
    ),
    (
        "SQ13",
        "Apa teknik yang digunakan dalam skripsi tulisan Nara Rekaan?",
        {"penulis": "Nara Rekaan"},
        {"penulis": "Nara Rekaan"},
    ),
    (
        "SQ14",
        "Bagaimana pengujian pada skripsi dari program studi Informatika?",
        {"prodi": "Informatika"},
        {"prodi": "Informatika"},
    ),
    (
        "SQ15",
        "Jelaskan metode skripsi yang pembimbing pertamanya Damar Rekaan",
        {"unsupported": True},
        {"pembimbing": "Damar Rekaan"},
    ),
    (
        "SQ16",
        "Apa metode yang disebut dalam artikel tahun 2019?",
        {},
        {},
    ),
)


class RetrievalTests(unittest.TestCase):

    def setUp(self):
        self.contract = fixture()
        self.indexed = frozenset({A, B})

        self.rows: dict[str, list[mr.RetrievedNode]] = {s: [] for s in mr.STREAMS}

        for f in self.contract.files:
            if f.doc_id not in self.indexed:
                continue

            cid = f.file_id + "#p0#c000000"

            self.rows[f.stream].append(
                mr._node(
                    cid,
                    ("pengembangan metode" if f.doc_id == A else "analisis data"),
                    dict(
                        chunk_id=cid,
                        doc_id=f.doc_id,
                        file_id=f.file_id,
                        stream=f.stream,
                        bab_label=f.bab_label,
                    ),
                    0.0,
                )
            )

        self.cols = {s: Mock() for s in mr.STREAMS}

        for s in mr.STREAMS:
            self.cols[s].count.return_value = len(self.rows[s])

        self.embed = Mock(return_value=[1.0, 0.0])

        self.session = mr.RetrievalSession(
            self.contract,
            self.indexed,
            self.cols,
            self.rows,
            self.embed,
        )

    def plan(self, query, raw=None):
        return self.session.plan(
            query,
            enabled=raw is not None,
            raw=raw,
        )

    def test_disabled_and_no_constraint(self):
        for raw in (
            None,
            extraction(semantic_query="rewrite"),
        ):
            p = self.plan("metode umum", raw)

            self.assertIsNone(p.scope.docs)

            self.assertEqual(
                p.semantic,
                "metode umum",
            )

    def test_supervisor_either_and_combined(self):
        p = self.plan(
            "metode dibimbing Pembimbing Satu",
            extraction(pembimbing="Pembimbing Satu"),
        )

        self.assertEqual(
            p.scope.docs,
            self.indexed,
        )

        p = self.plan(
            "metode tahun 2025 prodi Informatika " "penulis Penulis Beta dibimbing Pembimbing Satu",
            extraction(
                tahun=2025,
                prodi="Informatika",
                penulis="Penulis Beta",
                pembimbing="Pembimbing Satu",
            ),
        )

        self.assertEqual(
            p.scope.docs,
            frozenset({B}),
        )

    def test_no_match_and_outside_index(self):
        for year, status in (
            (2001, "no_match"),
            (2026, "out_of_index"),
        ):
            p = self.plan(
                f"metode skripsi tahun {year}",
                extraction(tahun=year),
            )

            self.assertEqual(p.status, status)
            self.assertEqual(p.scope.docs, frozenset())

            self.assertFalse(
                self.session.search(
                    p,
                    stream="narasi",
                    mode="hybrid",
                    dense_k=3,
                    sparse_k=3,
                    top_k=3,
                ).nodes
            )

        self.embed.assert_not_called()

        self.cols["narasi"].query.assert_not_called()

    def test_invalid_extraction(self):
        with self.assertRaises(cc.ContractError):
            self.session.plan(
                "metode",
                enabled=True,
            )

        for raw in (
            "{}",
            extraction(tahun=True),
            extraction(tahun="2024"),
            extraction(unsupported=True),
            extraction(penulis="Penulis Gamma"),
            extraction()[:-1] + ',"tahun":2024}',
        ):
            with self.assertRaises(cc.ContractError):
                self.plan(
                    "metode tahun 2024",
                    raw,
                )

    def test_canonical_focus_and_narrowing(self):
        f = A + "__BAB_1"

        p = self.plan(f"metode pada {A}/bab_1.pdf")

        self.assertEqual(
            p.scope,
            mr.Scope(
                frozenset({A}),
                frozenset({f}),
            ),
        )

        self.assertNotIn(A, p.semantic)

        self.assertEqual(
            p.expand(
                "detail metode",
                mr.Scope(frozenset({B})),
            ).scope.docs,
            frozenset(),
        )

        self.assertEqual(
            self.plan("metode L0199999").scope.docs,
            frozenset({A}),
        )

        for ref in (
            "bab_1.pdf",
            "UNS_INF_UNKNOWN",
            A + " dan " + B,
        ):
            with self.assertRaises(cc.ContractError):
                self.plan("metode " + ref)

    def test_page_utility_scope(self):
        self.assertEqual(
            mr.page_summary(
                self.contract,
                self.indexed,
                A,
                scope=mr.Scope(),
            )["physical_core_pages"],
            12,
        )

        with self.assertRaises(cc.ContractError):
            mr.page_summary(
                self.contract,
                self.indexed,
                A,
                scope=mr.Scope(frozenset({B})),
            )

    def test_dense_where_and_depth(self):
        p = self.plan(f"metode pada {A}__BAB_1")

        row = next(n for n in self.rows["narasi"] if p.scope.allows(n))

        col = self.cols["narasi"]

        col.query.return_value = {
            "ids": [[row.chunk_id]],
            "documents": [[row.text]],
            "metadatas": [[row.metadata]],
            "distances": [[0.5]],
        }

        result = self.session.search(
            p,
            stream="narasi",
            mode="dense",
            dense_k=10,
            sparse_k=5,
            top_k=1,
        )

        self.assertEqual(
            result.nodes[0].chunk_id,
            row.chunk_id,
        )

        self.assertEqual(
            col.query.call_args.kwargs["where"],
            {
                "$and": [
                    {"doc_id": {"$in": [A]}},
                    {"file_id": {"$in": [A + "__BAB_1"]}},
                ]
            },
        )

        self.assertEqual(
            col.query.call_args.kwargs["n_results"],
            1,
        )

        # A backend that ignores the scope must be rejected.
        other = next(n for n in self.rows["narasi"] if n.doc_id == B)

        col.query.return_value = {
            "ids": [[other.chunk_id]],
            "documents": [[other.text]],
            "metadatas": [[other.metadata]],
            "distances": [[0.2]],
        }

        with self.assertRaises(cc.ContractError):
            self.session.search(
                p,
                stream="narasi",
                mode="dense",
                dense_k=10,
                sparse_k=5,
                top_k=1,
            )

    def test_sparse_mask_and_negative_overlap(self):
        a, b = self.rows["sitasi"]

        self.assertEqual(
            mr.rank_sparse(
                [9.0, -1.0],
                [{"x"}, {"x"}],
                {"x"},
                [a, b],
                {b.chunk_id},
                1,
            ),
            [1],
        )

        self.assertEqual(
            mr.rank_sparse(
                [0.0, 0.0],
                [{"x"}, {"y"}],
                {"z"},
                [a, b],
                {a.chunk_id, b.chunk_id},
                2,
            ),
            [],
        )

    def test_rrf_unique_tie_and_conflict(self):
        a, b = self.rows["sitasi"]

        result = mr.strict_fusion(
            [a, b],
            [b, a],
            2,
        )

        self.assertEqual(
            [n.chunk_id for n in result],
            sorted([a.chunk_id, b.chunk_id]),
        )

        with self.assertRaises(cc.ContractError):
            mr.strict_fusion(
                [a, a],
                [],
                2,
            )

        with self.assertRaises(cc.ContractError):
            mr.strict_fusion(
                [a],
                [replace(a, text="drift")],
                2,
            )

    def test_unaccepted_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "acceptance.json"

            path.write_text(
                "{}",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                cc.ContractError,
                "Unaccepted G3 evidence",
            ):
                mr.open_smoke(
                    Path(directory),
                    path,
                )

    def test_real_tokenizer_and_global_cache(self):
        """Actual local tokenizer/BM25, synthetic data only."""
        from src.rag import retrieve_sparse as rs

        self.assertEqual(
            rs._tokenize(
                "pengembangan",
                use_sastrawi=True,
            ),
            ["kembang"],
        )

        rows = self.rows["narasi"]

        ids = {r.chunk_id for r in rows}

        full = self.session._sparse(
            "narasi",
            "pengembangan",
            ids,
            400,
        )

        cached = self.session._bm25["narasi"]

        subset = {r.chunk_id for r in rows if r.doc_id == A}

        scoped = self.session._sparse(
            "narasi",
            "pengembangan",
            subset,
            400,
        )

        self.assertTrue(full)

        self.assertEqual(
            [(n.chunk_id, n.score) for n in scoped],
            [(n.chunk_id, n.score) for n in full if n.chunk_id in subset],
        )

        self.assertIs(
            cached,
            self.session._bm25["narasi"],
        )

        self.assertEqual(
            self.session._sparse(
                "narasi",
                "zzzxxyyqqq",
                ids,
                5,
            ),
            [],
        )

    def test_screening_metadata_replay(self):
        for case, query, expected, actual in SCREENING_REPLAY:
            with self.subTest(case=case):
                raw = extraction(**actual)

                if expected.get("unsupported"):
                    with self.assertRaisesRegex(
                        cc.ContractError,
                        "Unsupported metadata expression",
                    ):
                        self.plan(query, raw)

                else:
                    p = self.plan(query, raw)

                    self.assertEqual(
                        dict(p.constraints),
                        expected,
                    )

                    if not expected:
                        self.assertIsNone(p.scope.docs)

                    elif case in {"SQ03", "SQ14"}:
                        self.assertEqual(
                            p.scope.docs,
                            self.indexed,
                        )

                    elif case == "SQ06":
                        self.assertEqual(
                            p.scope.docs,
                            frozenset({A}),
                        )

                    else:
                        self.assertEqual(
                            p.scope.docs,
                            frozenset(),
                        )

    def test_guard_omissions_and_reference_context(self):
        for query, raw in (
            (
                "metode skripsi karya Alya Contoh",
                extraction(),
            ),
            (
                "metode skripsi program studi Informatika",
                extraction(),
            ),
            (
                "metode skripsi dibimbing Bima Contoh",
                extraction(),
            ),
            (
                "metode skripsi tahun 2024",
                extraction(),
            ),
            (
                "metode skripsi tahun 2024 " "yang mengutip artikel tahun 2020",
                extraction(tahun=2020),
            ),
            (
                "metode yang dikutip dari artikel tahun 2020",
                extraction(tahun=2020),
            ),
            (
                "metode yang dikutip dari artikel karya Alya Contoh",
                extraction(penulis="Alya Contoh"),
            ),
            (
                "metode skripsi",
                extraction(semantic_query="   "),
            ),
        ):
            with self.subTest(query=query):
                with self.assertRaises(cc.ContractError):
                    self.plan(query, raw)

        p = self.plan(
            "metode yang dikutip dari artikel tahun 2020",
            extraction(),
        )

        self.assertIsNone(p.scope.docs)
        self.assertEqual(p.status, "no_constraint")

    def test_guard_unsupported_and_disabled(self):
        for query in (
            "metode skripsi dengan pembimbing kedua Bima Contoh",
            "metode skripsi pembimbing ke-2 Bima Contoh",
            "metode skripsi pembimbing_1 Bima Contoh",
            "metode skripsi tahun 2020-2024",
            "metode skripsi prodi Informatika atau Matematika",
            "metode skripsi bukan tahun 2024",
        ):
            with self.subTest(query=query):
                with self.assertRaisesRegex(
                    cc.ContractError,
                    "Unsupported metadata expression",
                ):
                    self.plan(query, extraction())

                # The metadata guard must remain disabled for E1/E2.
                p = self.plan(query)

                self.assertEqual(p.status, "disabled")
                self.assertIsNone(p.scope.docs)

        self.embed.assert_not_called()

    def test_strict_response_schema(self):
        fmt = mr.self_query_response_format()

        self.assertEqual(
            fmt["type"],
            "json_schema",
        )

        contract = fmt["json_schema"]

        self.assertIs(contract["strict"], True)

        schema = contract["schema"]

        self.assertEqual(schema["type"], "object")

        self.assertIs(
            schema["additionalProperties"],
            False,
        )

        self.assertEqual(
            schema["properties"],
            {
                "semantic_query": {"type": "string"},
                "tahun": {"type": ["integer", "null"]},
                "prodi": {"type": ["string", "null"]},
                "penulis": {"type": ["string", "null"]},
                "pembimbing": {"type": ["string", "null"]},
                "unsupported": {"type": "boolean"},
            },
        )

        self.assertCountEqual(
            schema["required"],
            schema["properties"],
        )

        valid = json.loads(extraction())

        missing = dict(valid)
        del missing["tahun"]

        for obj, expected_error in (
            (
                missing,
                r"missing=\['tahun'\]; extra_count=0",
            ),
            (
                dict(valid, extra=True),
                r"missing=\[\]; extra_count=1",
            ),
        ):
            with self.subTest(expected_error=expected_error):
                with self.assertRaisesRegex(
                    cc.ContractError,
                    expected_error,
                ):
                    mr.parse_extraction(json.dumps(obj))

        self.assertEqual(
            mr.parse_extraction(json.dumps(valid)),
            valid,
        )

    def test_runtime_policy_and_provider(self):
        repo = Path(__file__).resolve().parents[1]
        policy = mr.load_runtime_policy(repo)

        wrong = dict(
            policy,
            model="llama-3.1-8b-instant",
        )

        with patch.object(mr, "_runtime_llm") as factory:
            with self.assertRaisesRegex(
                cc.ContractError,
                "Unapproved manifest LLM policy",
            ):
                mr.extract_live(
                    repo,
                    wrong,
                    "metode",
                )

            with self.assertRaisesRegex(
                cc.ContractError,
                "Unsupported metadata expression",
            ):
                mr.extract_live(
                    repo,
                    policy,
                    "metode skripsi pembimbing pertamanya Damar Rekaan",
                )

            factory.assert_not_called()

            llm = factory.return_value
            llm.model_name = policy["model"]
            llm.groq_api_base = policy["api_base"]
            llm.max_tokens = 1024
            llm.max_retries = 0
            llm.request_timeout = 60
            llm.temperature = 1e-8

            response = llm.invoke.return_value
            response.content = extraction(tahun=2024)

            response.response_metadata = {
                "finish_reason": "stop",
                "model_name": policy["model"],
            }

            response.usage_metadata = None

            raw, evidence = mr.extract_live(
                repo,
                policy,
                "metode skripsi tahun 2024",
            )

            self.assertEqual(
                mr.parse_extraction(raw)["tahun"],
                2024,
            )

            self.assertEqual(
                evidence["runtime_policy_sha256"],
                mr.RUNTIME_POLICY_SHA256,
            )

            self.assertEqual(
                llm.invoke.call_args.kwargs,
                {
                    "reasoning_effort": "low",
                    "response_format": mr.self_query_response_format(),
                },
            )

            # Reject truncated output.
            response.response_metadata["finish_reason"] = "length"

            with self.assertRaisesRegex(
                cc.ContractError,
                "Incomplete self-query response",
            ):
                mr.extract_live(
                    repo,
                    policy,
                    "metode skripsi tahun 2024",
                )

            # Reject unexpected adapter-reported model.
            response.response_metadata["finish_reason"] = "stop"
            response.response_metadata["model_name"] = "unexpected"

            with self.assertRaisesRegex(
                cc.ContractError,
                "Reported self-query model mismatch",
            ):
                mr.extract_live(
                    repo,
                    policy,
                    "metode skripsi tahun 2024",
                )

            # Provider failures must not become unrestricted retrieval.
            response.response_metadata["model_name"] = policy["model"]
            llm.invoke.side_effect = RuntimeError("secret test")

            with self.assertRaisesRegex(
                cc.ContractError,
                "Self-query provider error: RuntimeError, HTTP None",
            ):
                mr.extract_live(
                    repo,
                    policy,
                    "metode skripsi tahun 2024",
                )


if __name__ == "__main__":
    unittest.main()
