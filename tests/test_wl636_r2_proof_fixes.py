"""Regression tests for Proof WL-000636 review findings (r2)."""

from pathlib import Path
import sqlite3
import stat
import tempfile
import time
import unittest

from foliolamp import split_identifier_terms
from foliolamp_adapter import SqliteCollection, allowed_reference, find
from foliolamp_markdown import markdown_to_documents
from foliolamp_sqlite import build_sqlite_collection


class ProofR2RegressionTests(unittest.TestCase):
    def test_medium1_split_identifier_terms_linear_on_60kb_adversarial_input(self):
        # Proof 보통1: "A"*60000 + "가" must complete in well under 0.5s (linear O(n))
        payload = "A" * 60000 + "가"
        t0 = time.perf_counter()
        whole, parts = split_identifier_terms(payload)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.5, f"too slow: {elapsed:.3f}s")
        self.assertIn("가", parts)
        self.assertTrue(whole)

    def test_medium2_sqlite_typo_vocab_ignores_private_and_unauthorized_docs(self):
        # Proof 보통2: query "kernol", public doc has "kernal", private docs have 6x "kernel"
        docs = {
            "pub": {
                "visibility": "shared",
                "title": "Public Kernal Guide",
                "text": "kernal tuning notes",
                "reference": "docs/pub.md",
            }
        }
        for i in range(6):
            docs[f"priv-{i}"] = {
                "visibility": "private",
                "title": f"Secret Kernel {i}",
                "text": "kernel internal secret",
                "reference": f"docs/priv-{i}.md",
            }
        docs["unauth-shared"] = {
            "visibility": "shared",
            "title": "Unauthorized Kernel",
            "text": "kernel outside allow list",
            "reference": "docs/unauth.md",
        }
        with tempfile.TemporaryDirectory() as td:
            db_path = build_sqlite_collection(docs, Path(td) / "idx.sqlite")
            adapter = SqliteCollection(db_path, allowed_ids={"pub"}, typo_fallback=True)
            res = find(adapter, "kernol", limit=3)
            self.assertEqual(res["status"], "ok")
            self.assertEqual([r["id"] for r in res["references"]], ["pub"])

    def test_medium3_markdown_to_documents_long_base_id_no_collision(self):
        # Proof 보통3: 70-char base_id + 5 sections must keep all 5 unique valid IDs <= 80 chars
        base_id = "doc-" + "a" * 66
        self.assertEqual(len(base_id), 70)
        md = "\n".join(f"## Section {i}\nBody {i}\n" for i in range(1, 6))
        docs = markdown_to_documents(base_id, "docs/long.md", md)
        self.assertEqual(len(docs), 5)
        for doc_id, rec in docs.items():
            self.assertLessEqual(len(doc_id), 80)
            self.assertTrue(allowed_reference({"id": doc_id, "reference": rec["reference"]}), doc_id)

    def test_minor1_sqlite_errors_return_unavailable(self):
        # Proof 사소1: corrupt DB and missing docs_vocab return 'unavailable' instead of raising
        with tempfile.TemporaryDirectory() as td:
            corrupt = Path(td) / "corrupt.sqlite"
            corrupt.write_bytes(b"not a sqlite file at all")
            res1 = find(SqliteCollection(corrupt, allowed_ids={"a"}), "hello", limit=3)
            self.assertEqual(res1["status"], "unavailable")

            incomplete = Path(td) / "incomplete.sqlite"
            con = sqlite3.connect(str(incomplete))
            con.execute("CREATE TABLE documents (rowid INTEGER PRIMARY KEY, id TEXT, reference TEXT, visibility TEXT)")
            con.commit()
            con.close()
            res2 = find(SqliteCollection(incomplete, allowed_ids={"a"}), "hello", limit=3)
            self.assertEqual(res2["status"], "unavailable")

    def test_minor2_builder_creates_db_mode_0600(self):
        # Proof 사소2: builder must set 0600 permissions because DB may hold private rows
        docs = {
            "priv": {
                "visibility": "private",
                "title": "Private",
                "text": "secret",
                "reference": "docs/p.md",
            }
        }
        with tempfile.TemporaryDirectory() as td:
            db_path = build_sqlite_collection(docs, Path(td) / "priv.sqlite")
            mode = stat.S_IMODE(db_path.stat().st_mode)
            self.assertEqual(mode, 0o600, oct(mode))

    def test_minor3_docs_fts_passes_integrity_check_and_rebuild(self):
        # Proof 사소3: content='documents' matches indexed columns so integrity-check & rebuild pass
        docs = {
            "d1": {
                "visibility": "shared",
                "title": "SessionRouter Guide",
                "text": "camelCaseToken 한글검색 테스트",
                "reference": "docs/d1.md",
            }
        }
        with tempfile.TemporaryDirectory() as td:
            db_path = build_sqlite_collection(docs, Path(td) / "fts.sqlite")
            con = sqlite3.connect(str(db_path))
            try:
                con.execute("INSERT INTO docs_fts(docs_fts) VALUES('integrity-check')")
                con.execute("INSERT INTO docs_fts(docs_fts) VALUES('rebuild')")
                con.execute("INSERT INTO docs_fts(docs_fts) VALUES('integrity-check')")
                con.commit()
            finally:
                con.close()

    def test_r3_medium1_4000_docs_6_terms_miss_linear_and_fast(self):
        # Proof 회차2 보통1: 4,000건 + 안 맞는 6낱말 질의가 단일 스캔으로 빠르게 끝나야 함(기존 17.6초 -> <1.0초)
        docs = {
            f"d-{i:04d}": {
                "visibility": "shared",
                "title": f"Document {i} alpha beta",
                "text": f"common text token{i % 50} shared record {i}",
                "reference": f"docs/d-{i:04d}.md",
            }
            for i in range(4000)
        }
        with tempfile.TemporaryDirectory() as td:
            db_path = build_sqlite_collection(docs, Path(td) / "scale.sqlite")
            adapter = SqliteCollection(db_path, allowed_ids=set(docs.keys()), typo_fallback=True)
            t0 = time.perf_counter()
            res = find(adapter, "zzzzq1 zzzzq2 zzzzq3 zzzzq4 zzzzq5 zzzzq6", limit=3)
            elapsed = time.perf_counter() - t0
            self.assertEqual(res["status"], "no_results")
            self.assertLess(elapsed, 1.0, f"too slow on 4000 docs x 6 terms: {elapsed:.3f}s")

    def test_r3_minor2_user_version_mismatch_returns_unavailable(self):
        # Proof 회차2 사소2: PRAGMA user_version != 2 (예: 구판 DB 0) -> unavailable
        docs = {
            "d1": {
                "visibility": "shared",
                "title": "Hello",
                "text": "world",
                "reference": "docs/d1.md",
            }
        }
        with tempfile.TemporaryDirectory() as td:
            db_path = build_sqlite_collection(docs, Path(td) / "oldver.sqlite")
            con = sqlite3.connect(str(db_path))
            con.execute("PRAGMA user_version = 0")
            con.commit()
            con.close()
            res = find(SqliteCollection(db_path, allowed_ids={"d1"}), "hello", limit=3)
            self.assertEqual(res["status"], "unavailable")


if __name__ == "__main__":
    unittest.main(verbosity=2)
