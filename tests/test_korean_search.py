import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from foliolamp import _term_options, search, terms
from foliolamp_adapter import JsonCollection, find

ROOT = Path(__file__).resolve().parents[1]


def row(title, text="자료", visibility="shared", reference="examples/ko.json#doc"):
    return {"visibility": visibility, "title": title, "text": text, "reference": reference}


class GuardedPrivateRow:
    """비공개 문서의 제목·본문에 닿으면 즉시 실패하는 객체."""

    def get(self, key, default=None):
        return "private" if key == "visibility" else default

    def __getitem__(self, key):
        raise AssertionError("private document field must not be read")


class KoreanSearchTests(unittest.TestCase):
    def documents(self, **rows):
        return {name: row(title, text) for name, (title, text) in rows.items()}

    def test_suffix_variant_matches_document(self):
        docs = self.documents(
            exact=("전력망 확충", "계획"),
            variant=("전력망을 확충하는 사업", "국책과제"),
        )
        self.assertEqual([m["id"] for m in search(docs, sorted(docs), "전력망 확충")],
                         ["exact", "variant"])

    def test_does_not_match_different_word_with_same_stem(self):
        docs = self.documents(check=("전력망을 점검하는 사업", "x"))
        self.assertEqual(search(docs, {"check"}, "전력망 확충"), [])

    def test_single_korean_term_preserved(self):
        docs = self.documents(home=("집", "거주"))
        self.assertEqual([m["id"] for m in search(docs, {"home"}, "집")], ["home"])

    def test_single_latin_term_still_dropped(self):
        self.assertEqual(terms("a"), set())
        self.assertEqual(search(self.documents(doc=("AI 연구", "모델")), {"doc"}, "a"), [])

    def test_and_condition_still_required(self):
        docs = self.documents(
            only_grid=("전력망만 있는 문서", "x"),
            only_expand=("확충만 있는 문서", "x"),
        )
        self.assertEqual(search(docs, sorted(docs), "전력망 확충"), [])

    def test_single_term_false_positive_fixed(self):
        docs = self.documents(ai=("AI 연구", "모델"))
        self.assertEqual(search(docs, {"ai"}, "집 AI"), [])

    def test_korean_substring_false_positives(self):
        docs = self.documents(
            edit=("편집 모집 집중", "x"),
            achievement=("성과 보고서", "x"),
            definition=("정의서", "x"),
        )
        self.assertEqual(search(docs, {"edit"}, "집"), [])
        self.assertEqual(search(docs, {"achievement"}, "성"), [])
        self.assertEqual(search(docs, {"definition"}, "정"), [])

    def test_english_numeric_mixed_exact_unchanged(self):
        docs = self.documents(model=("GPT-4o model", "x"), partial=("GPT-4o only", "x"))
        self.assertEqual([m["id"] for m in search(docs, {"model"}, "GPT-4o model")], ["model"])
        self.assertEqual([m["id"] for m in search(docs, {"partial"}, "GPT-4o")], ["partial"])

    def test_nfkc_fullwidth_and_case(self):
        docs = self.documents(ai=("AI 전력망", "x"))
        self.assertEqual([m["id"] for m in search(docs, {"ai"}, "ＡＩ")], ["ai"])
        self.assertEqual([m["id"] for m in search(docs, {"ai"}, "전력망 ai")], ["ai"])

    def test_nfkc_jamo_composition(self):
        self.assertEqual(terms("\u110c\u1165\u11ab"), {"전"})

    def test_term_options_unit(self):
        self.assertEqual(_term_options("집"), {"집"})
        self.assertEqual(_term_options("성"), {"성"})
        options = _term_options("전력망")
        for variant in ("전력망", "전력망을", "전력망은", "전력망에서"):
            self.assertIn(variant, options)

    def test_max_terms_twelve_ok_thirteen_empty(self):
        words = "전력망 확충 배전망 점검 사업 계획 예산 인력 안전 기록 감사 승인 검토".split()
        docs = {"doc": row(" ".join(words), " ".join(words))}
        self.assertEqual([m["id"] for m in search(docs, {"doc"}, " ".join(words[:12]))], ["doc"])
        self.assertEqual(search(docs, {"doc"}, " ".join(words)), [])

    def test_repeated_terms_count_once(self):
        docs = self.documents(doc=("전력망 확충", "x"))
        self.assertEqual([m["id"] for m in search(docs, {"doc"}, "전력망 전력망 확충")], ["doc"])

    def test_limit_range_enforced(self):
        docs = self.documents(doc=("전력망 확충", "x"))
        self.assertEqual(search(docs, {"doc"}, "전력망 확충", limit=0), [])
        self.assertEqual(search(docs, {"doc"}, "전력망 확충", limit=4), [])

    def test_ranking_exact_before_variant(self):
        docs = {
            "a-variant": row("전력망을 확충하는 사업"),
            "b-exact": row("전력망 확충"),
        }
        self.assertEqual([m["id"] for m in search(docs, sorted(docs), "전력망 확충", limit=1)],
                         ["b-exact"])
        self.assertEqual([m["id"] for m in search(docs, sorted(docs), "전력망 확충")],
                         ["b-exact", "a-variant"])

    def test_ranking_exact_title_count_then_id(self):
        docs = {
            "x": row("전력망 확충 사업 계획"),
            "y": row("사업 전력망 확충"),
        }
        self.assertEqual([m["id"] for m in search(docs, sorted(docs), "전력망 확충 사업")],
                         ["x", "y"])
        docs = {"m-2": row("확충 전력망"), "m-1": row("전력망 확충")}
        self.assertEqual([m["id"] for m in search(docs, sorted(docs), "전력망 확충")],
                         ["m-1", "m-2"])

    def test_ranking_variant_uses_matched_title_count(self):
        docs = {
            "v-2": row("전력망을 검토하는 사업", text="확충 계획"),
            "v-1": row("전력망을 점검하는 확충 사업"),
        }
        self.assertEqual([m["id"] for m in search(docs, sorted(docs), "전력망 확충")],
                         ["v-1", "v-2"])

    def test_private_and_unlisted_skipped(self):
        docs = {"priv": row("전력망 확충", visibility="private"),
                "pub": row("전력망 확충")}
        self.assertEqual(search(docs, {"priv"}, "전력망 확충"), [])
        self.assertEqual(search(docs, {"other"}, "전력망 확충"), [])

    def test_private_document_never_read(self):
        docs = {"priv": GuardedPrivateRow(), "pub": row("전력망 확충")}
        self.assertEqual(search(docs, {"priv", "pub"}, "전력망 확충"),
                         [{"id": "pub", "reference": "examples/ko.json#doc"}])

    def test_returns_only_id_and_reference(self):
        docs = self.documents(doc=("전력망 확충", "x"))
        for match in search(docs, {"doc"}, "전력망 확충"):
            self.assertEqual(set(match), {"id", "reference"})

    def test_jibeseo_not_expanded(self):
        docs = self.documents(at_home=("집에서", "x"))
        self.assertEqual(search(docs, {"at_home"}, "집"), [])

    def test_reverse_stemming_unsupported(self):
        docs = self.documents(doc=("전력망 확충", "x"))
        self.assertEqual(search(docs, {"doc"}, "전력망을 확충하는"), [])

    def test_sentence_question_not_reduced(self):
        docs = self.documents(doc=("전력망 확충", "x"))
        self.assertEqual(search(docs, {"doc"}, "전력망 확충에 대해 알려줘"), [])


class KoreanAdapterTests(unittest.TestCase):
    def collection(self, directory, visibility="shared"):
        path = Path(directory) / "ko.json"
        path.write_text(json.dumps({
            "allowed_ids": ["grid-1"],
            "documents": {"grid-1": row("전력망을 확충하는 사업", visibility=visibility)},
        }, ensure_ascii=False), encoding="utf-8")
        return path

    def test_adapter_korean_query_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.collection(directory)
            self.assertEqual(find(JsonCollection(path), "전력망 확충"), {
                "version": 1, "operation": "search", "status": "ok",
                "references": [{"id": "grid-1", "reference": "examples/ko.json#doc"}],
            })

    def test_korean_query_byte_boundary(self):
        adapter = Mock()
        adapter.search.return_value = []
        self.assertNotEqual(find(adapter, "전" * 341 + "x")["status"], "invalid_request")
        adapter.search.assert_called_once()
        adapter.search.reset_mock()
        self.assertEqual(find(adapter, "전" * 342)["status"], "invalid_request")
        adapter.search.assert_not_called()

    def test_revocation_reflected_next_query(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.collection(directory)
            adapter = JsonCollection(path)
            self.assertEqual(find(adapter, "전력망 확충")["status"], "ok")
            self.collection(directory, visibility="private")
            self.assertEqual(find(adapter, "전력망 확충")["status"], "no_results")

    def test_catalog_left_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.collection(directory)
            before = (path.read_bytes(), path.stat().st_mtime_ns)
            find(JsonCollection(path), "전력망 확충")
            self.assertEqual(before, (path.read_bytes(), path.stat().st_mtime_ns))


if __name__ == "__main__":
    unittest.main()