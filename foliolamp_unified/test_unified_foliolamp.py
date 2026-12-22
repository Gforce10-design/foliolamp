"""Comprehensive unit & regression tests for FolioLamp Unified r3 (U-1..U-15)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from model_provider import (  # noqa: E402
    ModelConfig,
    ModelProvider,
    ProviderConfigError,
    ProviderUnavailableError,
)
from unified_foliolamp import (  # noqa: E402
    CanonicalRecord,
    MAX_EMBED_CANDIDATES,
    MAX_MODEL_RECORD_CHARS,
    UnifiedFolioLamp,
    parse_recorded_at_epoch,
    validate_reference,
)


class _MockModelState:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reverse_embed_order = False
        self.empty_chat = False
        self.redirect_chat = False
        self.orthogonal_unrelated = False


def _start_mock_server() -> tuple[ThreadingHTTPServer, _MockModelState, int]:
    state = _MockModelState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw) if raw else {}
            state.calls.append({"path": self.path, "headers": dict(self.headers), "body": body})

            if self.path == "/v1/embeddings":
                inputs = body.get("input", [])
                rows = []
                for idx, text in enumerate(inputs):
                    if state.orthogonal_unrelated and "UNRELATED_QUERY" in text:
                        vec = [0.0, 1.0]
                    elif "FolioLamp" in text or "결정" in text:
                        vec = [1.0, 0.0]
                    else:
                        vec = [1.0, 0.0] if state.orthogonal_unrelated else [0.0, 1.0]
                    rows.append({"index": idx, "embedding": vec})
                if state.reverse_embed_order:
                    rows.reverse()
                self._send_json({"data": rows})
                return

            if self.path == "/v1/chat/completions":
                if state.redirect_chat:
                    self.send_response(302)
                    self.send_header("Location", "http://127.0.0.1:9/evil")
                    self.end_headers()
                    return
                content = "   " if state.empty_chat else "LOCAL_SYNTHESIS_OK: 2026-12-21 r3 pass"
                self._send_json({"choices": [{"message": {"content": content}}]})
                return

            if self.path == "/v1/messages":
                self._send_json({"content": [{"type": "text", "text": "ANTHROPIC_OK"}]})
                return

            if ":generateContent" in self.path:
                self._send_json(
                    {"candidates": [{"content": {"parts": [{"text": "GEMINI_OK"}]}}]}
                )
                return

            self.send_response(404)
            self.end_headers()

        def _send_json(self, obj: dict) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, state, port


class UnifiedFolioLampR3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.srv, self.state, self.port = _start_mock_server()
        self.base_url = f"http://127.0.0.1:{self.port}"
        os.environ["TEST_CLOUD_API_KEY"] = "test-dummy-key-123"

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        os.environ.pop("TEST_CLOUD_API_KEY", None)

    def _seed(self, engine: UnifiedFolioLamp) -> None:
        engine.upsert_record(
            CanonicalRecord(
                id="rec-public",
                reference="notes/wl638-foliolamp.md#r3",
                title="폴리오램프 3차 검수 합격 (FolioLamp r3 release)",
                content="2026-12-21 폴리오램프 3차 검수 합격 및 FolioLamp r3 passed 82/82 tests.",
                recorded_at="2026-12-21T09:41:00+09:00",
                local_only=False,
            )
        )
        engine.upsert_record(
            CanonicalRecord(
                id="rec-policy",
                reference="notes/local-model-policy.md",
                title="로컬 모델 정책 결론",
                content="맥북에서 Qwen4 35B와 GLM-5.3 Flash를 병행 운용하는 로컬 모델 정책 결론.",
                recorded_at="2026-12-21T09:50:00+09:00",
                local_only=False,
            )
        )
        engine.upsert_record(
            CanonicalRecord(
                id="rec-secret",
                reference="private/payroll.md",
                title="Local-only internal note",
                content="CONFIDENTIAL_PAYLOAD_NEVER_CLOUD",
                recorded_at="2026-12-21T10:00:00+09:00",
                local_only=True,
            )
        )

    def test_1_limit_1_to_10_batching_with_public_core(self) -> None:
        """U-2: search must return hits for limits 1..10 (including default 5) without changing core."""
        engine = UnifiedFolioLamp(ModelConfig(mode="none"))
        for i in range(8):
            engine.upsert_record(
                CanonicalRecord(
                    id=f"doc-{i:02d}",
                    reference=f"notes/doc-{i:02d}.md",
                    title=f"FolioLamp note {i}",
                    content=f"FolioLamp searchable item {i}",
                    recorded_at=f"2026-12-21T0{i}:00:00Z",
                    local_only=False,
                )
            )
        all_ids = engine.all_ids()
        for lim in (1, 2, 3, 4, 5, 7, 8, 10):
            refs, _ = engine.search("FolioLamp", allowed_ids=all_ids, limit=lim)
            self.assertEqual(len(refs), min(lim, 8), f"failed at limit={lim}")

    def test_2_sentence_questions_and_unrelated_zero(self) -> None:
        """U-9: Natural-language Korean/English questions match; unrelated sentences return 0."""
        engine = UnifiedFolioLamp(ModelConfig(mode="none"))
        self._seed(engine)
        allowed = engine.all_ids()
        for q, expected_id in (
            ("폴리오램프 3차 검수 언제 합격했어?", "rec-public"),
            ("FolioLamp r3 release when did it pass?", "rec-public"),
            ("로컬 모델 정책 결론이 뭐야?", "rec-policy"),
        ):
            refs, _ = engine.search(q, allowed_ids=allowed, limit=5, exclude_local_only=True)
            self.assertTrue(refs, f"no hits for sentence query: {q}")
            self.assertEqual(refs[0]["id"], expected_id)

        refs_unrel, _ = engine.search("오늘 점심 메뉴 추천해줘", allowed_ids=allowed, limit=5, exclude_local_only=True)
        self.assertEqual(refs_unrel, [])

    def test_3_embedding_bounded_candidates_and_similarity_threshold(self) -> None:
        """U-5: With 50 public records + embeddings enabled, unrelated query never sends all 50
        and never fabricates an answer below similarity threshold."""
        self.state.orthogonal_unrelated = True
        engine = UnifiedFolioLamp(
            ModelConfig(
                mode="cloud",
                protocol="openai_compat",
                base_url=self.base_url,
                chat_model="gpt-4o-mini",
                embed_model="text-embedding-3-small",
                api_key_env="TEST_CLOUD_API_KEY",
                allow_cloud=True,
                allow_insecure_loopback_for_test=True,
            )
        )
        for i in range(50):
            engine.upsert_record(
                CanonicalRecord(
                    id=f"pub-{i:02d}",
                    reference=f"notes/pub-{i:02d}.md",
                    title=f"Record {i}",
                    content=f"Normal operational note number {i}",
                    recorded_at=f"2026-12-21T00:{i:02d}:00Z",
                    local_only=False,
                )
            )
        out = engine.query("UNRELATED_QUERY xyzzy", allowed_ids=engine.all_ids(), limit=1)
        self.assertIsNone(out["synthesis"])
        self.assertEqual(out["degraded_reason"], "no_relevant_records")
        self.assertEqual(out["references"], [])
        embed_calls = [c for c in self.state.calls if c["path"] == "/v1/embeddings"]
        chat_calls = [c for c in self.state.calls if c["path"] == "/v1/chat/completions"]
        self.assertEqual(len(chat_calls), 0)
        for ec in embed_calls:
            self.assertLessEqual(len(ec["body"]["input"]), MAX_EMBED_CANDIDATES)

    def test_4_cloud_blocks_local_only_cgnat_redirect_and_missing_key_fallback(self) -> None:
        """U-11, U-12, U-14: Cloud blocks local_only (no count oracle), blocks 100.64.0.0/10,
        falls back to Layer-1 on missing API key, and caps context length."""
        # U-12: 100.64.0.1 (CGNAT/Tailscale) must be blocked in cloud mode
        provider = ModelProvider(
            ModelConfig(
                mode="cloud",
                protocol="openai_compat",
                base_url="https://api.example.com",
                chat_model="gpt-4o-mini",
                api_key_env="TEST_CLOUD_API_KEY",
                allow_cloud=True,
            )
        )
        for bad_ip in ("100.64.0.1", "169.254.169.254", "10.0.0.5"):
            with mock.patch("model_provider.socket.getaddrinfo", return_value=[(2, 1, 6, "", (bad_ip, 443))]):
                with self.assertRaises(ProviderConfigError):
                    provider.chat(system_prompt="s", user_prompt="u")

        # U-14: Missing API key falls back cleanly to Layer-1 instead of raising
        os.environ.pop("MISSING_KEY_ENV_XYZ", None)
        engine_no_key = UnifiedFolioLamp(
            ModelConfig(
                mode="cloud",
                protocol="openai_compat",
                base_url=self.base_url,
                chat_model="gpt-4o-mini",
                api_key_env="MISSING_KEY_ENV_XYZ",
                allow_cloud=True,
                allow_insecure_loopback_for_test=True,
            )
        )
        self._seed(engine_no_key)
        out_fb = engine_no_key.query("FolioLamp r3", allowed_ids=engine_no_key.all_ids())
        self.assertEqual(out_fb["degraded_reason"], "provider_config_missing")
        self.assertIsNone(out_fb["synthesis"])
        self.assertEqual(len(out_fb["references"]), 1)
        self.assertNotIn("excluded_local_only_count", out_fb)

        # U-14: 200k-char record is truncated to MAX_MODEL_RECORD_CHARS before chat()
        engine_cap = UnifiedFolioLamp(
            ModelConfig(
                mode="local",
                protocol="openai_compat",
                base_url=self.base_url,
                chat_model="local:qwen4",
            )
        )
        engine_cap.upsert_record(
            CanonicalRecord(
                id="huge-1",
                reference="notes/huge.md",
                title="Huge FolioLamp doc",
                content="FolioLamp " + ("A" * 200_000),
                recorded_at="2026-12-21T00:00:00Z",
                local_only=False,
            )
        )
        out_cap = engine_cap.query("FolioLamp", allowed_ids={"huge-1"})
        self.assertIn("LOCAL_SYNTHESIS_OK", out_cap["synthesis"])
        chat_call = [c for c in self.state.calls if c["path"] == "/v1/chat/completions"][-1]
        sent_user = chat_call["body"]["messages"][1]["content"]
        self.assertLessEqual(len(sent_user), MAX_MODEL_RECORD_CHARS + 512)

    def test_5_redirect_embedding_order_and_empty_chat(self) -> None:
        self.state.reverse_embed_order = True
        provider = ModelProvider(
            ModelConfig(
                mode="local",
                protocol="openai_compat",
                base_url=self.base_url,
                chat_model="local:qwen4",
                embed_model="local:embed",
            )
        )
        vecs = provider.embed(["FolioLamp doc", "other doc"])
        self.assertEqual(vecs[0], [1.0, 0.0])
        self.assertEqual(vecs[1], [0.0, 1.0])

        self.state.empty_chat = True
        with self.assertRaises(ProviderUnavailableError):
            provider.chat(system_prompt="s", user_prompt="u")

        self.state.empty_chat = False
        self.state.redirect_chat = True
        with self.assertRaises(ProviderUnavailableError):
            provider.chat(system_prompt="s", user_prompt="u")

    def test_6_reference_validation_schemes_and_percent_encoding(self) -> None:
        """U-13: Reject URI schemes and percent-encoded path traversal."""
        for bad in (
            "/etc/passwd",
            "../secret.md",
            "https://evil.example/a.md",
            "file:///etc/passwd",
            "file:secret.md",
            "notes/%2e%2e/secret.md",
            "notes/%2E%2E/secret.md",
            "a\\b.md",
            "a\x00b.md",
        ):
            with self.assertRaises(ValueError, msg=f"should reject {bad!r}"):
                validate_reference(bad)

    def test_7_embedding_preserves_exact_layer1_hit_even_with_low_similarity(self) -> None:
        """V-5: Exact Layer-1 hits are never dropped even if embedding cosine similarity is low."""
        self.state.orthogonal_unrelated = True
        engine = UnifiedFolioLamp(
            ModelConfig(
                mode="local",
                protocol="openai_compat",
                base_url=self.base_url,
                chat_model="local:qwen4",
                embed_model="local:embed",
            )
        )
        engine.upsert_record(
            CanonicalRecord(
                id="exact-1",
                reference="notes/exact.md",
                title="Exact UNRELATED_QUERY note",
                content="Contains exact keyword UNRELATED_QUERY for Layer-1 match.",
                recorded_at="2026-12-21T00:00:00Z",
                local_only=False,
            )
        )
        out = engine.query("UNRELATED_QUERY", allowed_ids={"exact-1"}, limit=1)
        self.assertIn("LOCAL_SYNTHESIS_OK", out["synthesis"])
        self.assertEqual([r["id"] for r in out["references"]], ["exact-1"])

    def test_8_timezone_sort_and_privacy_hash(self) -> None:
        self.assertLess(
            parse_recorded_at_epoch("2026-12-21T10:00:00+09:00"),
            parse_recorded_at_epoch("2026-12-21T02:00:00Z"),
        )
        engine = UnifiedFolioLamp(ModelConfig(mode="none"))
        r1 = engine.upsert_record(
            CanonicalRecord(
                id="r1", reference="a.md", title="T", content="C",
                recorded_at="2026-12-21T00:00:00Z", local_only=True,
            )
        )
        r2 = engine.upsert_record(
            CanonicalRecord(
                id="r1", reference="a.md", title="T", content="C",
                recorded_at="2026-12-21T00:00:00Z", local_only=False,
            ),
            preserve_local_only_if_omitted=True,
            local_only_explicit=False,
        )
        self.assertTrue(r2["local_only"])
        self.assertFalse(r2["updated"])
        self.assertEqual(r1["sha256"], r2["sha256"])


if __name__ == "__main__":
    unittest.main()
