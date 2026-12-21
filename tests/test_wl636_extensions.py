"""Unit and integration tests for FolioLamp priorities 1-5 (WL-000636)."""

import tempfile
import unittest
from pathlib import Path

from foliolamp import (
    interleave_fusion,
    rank_rrf_fusion,
    search,
    select_high_selectivity_terms,
    split_identifier_terms,
    trigram_similarity,
    trigrams,
)
from foliolamp_adapter import SqliteCollection, allowed_reference, find
from foliolamp_markdown import chunk_markdown_sections, markdown_to_documents, slugify_anchor
from foliolamp_sqlite import build_sqlite_collection, cjk_bigrams


def doc(title, text="body", visibility="shared", reference="docs/a.md#sec"):
    return {
        "visibility": visibility,
        "title": title,
        "text": text,
        "reference": reference,
    }


class GuardedPrivateRow:
    def get(self, key, default=None):
        return "private" if key == "visibility" else default

    def __getitem__(self, key):
        raise AssertionError("private document field must not be read")


class Priority1FusionTests(unittest.TestCase):
    def test_rank_rrf_fusion_boosts_higher_divisor_without_k_distortion(self):
        arm_exact = [("doc-exact", "docs/e.md#1"), ("doc-2", "docs/2.md#1")]
        arm_fuzzy = [("doc-fuzzy", "docs/f.md#1"), ("doc-2", "docs/2.md#1")]
        res = rank_rrf_fusion([(2.0, arm_exact), (1.0, arm_fuzzy)], limit=3)
        self.assertEqual([r["id"] for r in res], ["doc-2", "doc-exact", "doc-fuzzy"])
        for row in res:
            self.assertEqual(set(row), {"id", "reference"})

    def test_interleave_fusion_preserves_top1_across_arms_no_duplicates(self):
        a1 = [("d1", "a.md#1"), ("d2", "a.md#2")]
        a2 = [("d3", "b.md#1"), ("d1", "a.md#1")]
        res = interleave_fusion([(2.0, a1), (1.0, a2)], limit=3)
        self.assertEqual([r["id"] for r in res], ["d1", "d3", "d2"])


class Priority2TrigramTypoTests(unittest.TestCase):
    def test_trigrams_and_similarity(self):
        self.assertGreater(trigram_similarity("orchard", "orchrd"), 0.45)
        self.assertLess(trigram_similarity("orchard", "quantum"), 0.2)
        self.assertIn("  b", trigrams("blue"))

    def test_typo_fallback_finds_misspelled_query_only_when_enabled(self):
        docs = {
            "orchard-1": doc("Blue Orchard", "apple trees", reference="docs/o.md#1"),
            "priv-1": GuardedPrivateRow(),
        }
        self.assertEqual(search(docs, {"orchard-1", "priv-1"}, "blue orchrd"), [])
        hits = search(
            docs,
            {"orchard-1", "priv-1"},
            "blue orchrd",
            typo_fallback=True,
        )
        self.assertEqual(hits, [{"id": "orchard-1", "reference": "docs/o.md#1"}])


class Priority3SelectivityAndIdentifierTests(unittest.TestCase):
    def test_split_identifier_terms_handles_camel_snake_kebab_path(self):
        whole, split = split_identifier_terms("src/userAuth_handler-v2.py")
        self.assertIn("user", split)
        self.assertIn("auth", split)
        self.assertIn("handler", split)
        self.assertIn("v2", split)
        self.assertIn("src", whole)

    def test_identifier_search_ranks_whole_symbol_above_partial_split(self):
        docs = {
            "split-only": doc("user auth guide", "handler details", reference="docs/s.md#1"),
            "exact-sym": doc("userAuthHandler", "auth module", reference="docs/e.md#1"),
            "priv": GuardedPrivateRow(),
        }
        hits = search(
            docs,
            {"split-only", "exact-sym", "priv"},
            "userAuthHandler",
            split_identifiers=True,
        )
        self.assertEqual([h["id"] for h in hits], ["exact-sym", "split-only"])

    def test_select_rare_terms_handles_over_12_terms_without_reading_private(self):
        common_words = "common alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
        docs = {
            "d1": doc("common alpha", f"{common_words} raretoken", reference="docs/1.md#1"),
            "d2": doc("common beta", common_words, reference="docs/2.md#1"),
            "d3": doc("common gamma", common_words, reference="docs/3.md#1"),
            "priv": GuardedPrivateRow(),
        }
        long_query = f"{common_words} raretoken extra1 extra2"
        # Default strict mode still returns [] for >12 terms
        self.assertEqual(search(docs, set(docs), long_query), [])
        # Rare-term selection mode picks raretoken and matches d1 without touching priv
        hits = search(docs, set(docs), long_query, select_rare_terms=True)
        self.assertEqual(hits, [{"id": "d1", "reference": "docs/1.md#1"}])

    def test_select_high_selectivity_keeps_at_least_one_term(self):
        picked = select_high_selectivity_terms(
            {"shared", "word"}, [{"shared", "word"}, {"shared", "word"}], max_doc_freq_ratio=0.5
        )
        self.assertEqual(len(picked), 1)


class Priority4SqliteAdapterTests(unittest.TestCase):
    def test_sqlite_dual_fts5_readonly_permissions_cjk_and_typo(self):
        docs = {
            "sym-1": doc("userAuthHandler", "Handles OAuth2 token refresh", reference="docs/auth.md#handler"),
            "ko-1": doc("전력망 확충 계획", "국가 송전망 보강 로드맵", reference="docs/grid.md#plan"),
            "priv-1": doc("userAuthHandler secret", "private token", visibility="private", reference="docs/priv.md#1"),
            "unlisted-1": doc("userAuthHandler unlisted", "not allowed", reference="docs/un.md#1"),
        }
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "catalog.sqlite"
            build_sqlite_collection(docs, db_path)
            before = (db_path.read_bytes(), db_path.stat().st_mtime_ns)

            adapter = SqliteCollection(db_path, allowed_ids={"sym-1", "ko-1", "priv-1"})

            # 1) Identifier + Porter match, private & unlisted excluded
            res = find(adapter, "user auth")
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["references"], [{"id": "sym-1", "reference": "docs/auth.md#handler"}])

            # 2) Trigram substring match
            res_tri = find(adapter, "AuthHand")
            self.assertEqual(res_tri["status"], "ok")
            self.assertEqual(res_tri["references"], [{"id": "sym-1", "reference": "docs/auth.md#handler"}])

            # 3) Korean CJK bigram match
            res_ko = find(adapter, "전력망 보강")
            self.assertEqual(res_ko["status"], "ok")
            self.assertEqual(res_ko["references"], [{"id": "ko-1", "reference": "docs/grid.md#plan"}])

            # 4) fts5vocab Levenshtein<=2 typo recovery ("refersh" -> "refresh")
            res_typo = find(adapter, "refersh")
            self.assertEqual(res_typo["status"], "ok")
            self.assertEqual(res_typo["references"], [{"id": "sym-1", "reference": "docs/auth.md#handler"}])

            # 5) Private doc is never returned even if in allowed_ids
            res_priv = find(adapter, "secret")
            self.assertEqual(res_priv["status"], "no_results")

            # 6) Strictly read-only: DB untouched and no WAL/SHM sidecars created
            after = (db_path.read_bytes(), db_path.stat().st_mtime_ns)
            self.assertEqual(before, after)
            self.assertFalse(Path(f"{db_path}-wal").exists())
            self.assertFalse(Path(f"{db_path}-shm").exists())

    def test_cjk_bigrams(self):
        self.assertEqual(cjk_bigrams("전력망"), "전력 력망")


class Priority5MarkdownChunkerTests(unittest.TestCase):
    def test_heading_hierarchy_and_code_fence_immunity(self):
        md = (
            "# Guide\n"
            "Intro text.\n\n"
            "## Install\n"
            "```bash\n"
            "# Not a heading inside code fence\n"
            "echo ok\n"
            "```\n\n"
            "### 한국어 소제목\n"
            "여기는 본문입니다.\n"
        )
        sections = chunk_markdown_sections(md)
        paths = [s["heading_path"] for s in sections]
        self.assertEqual(paths, ["Guide", "Guide > Install", "Guide > Install > 한국어 소제목"])
        self.assertIn("# Not a heading inside code fence", sections[1]["text"])

        docs = markdown_to_documents("guide", "docs/guide.md", md)
        for doc_id, row in docs.items():
            self.assertTrue(
                allowed_reference({"id": doc_id, "reference": row["reference"]}),
                f"invalid reference generated: {doc_id} -> {row['reference']}",
            )

    def test_oversized_section_splits_with_balanced_fences(self):
        big_code = "```python\n" + ("x = 1234567890\n" * 40) + "```\n"
        md = f"# Code\n{big_code}"
        sections = chunk_markdown_sections(md, max_chunk_bytes=180)
        self.assertGreater(len(sections), 1)
        for sec in sections:
            self.assertEqual(sec["text"].count("```") % 2, 0)

    def test_slugify_anchor_deterministic_and_safe(self):
        a1 = slugify_anchor("Guide > 설치 방법")
        a2 = slugify_anchor("Guide > 설치 방법")
        self.assertEqual(a1, a2)
        self.assertTrue(allowed_reference({"id": "doc1", "reference": f"docs/a.md#{a1}"}))


if __name__ == "__main__":
    unittest.main()
