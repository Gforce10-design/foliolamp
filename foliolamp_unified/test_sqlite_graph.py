"""Comprehensive tests for SQLite FTS5, persistent local vectors, causal graph, and hybrid RRF recall."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import stat
import sys
import tempfile
import threading
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from foliolamp_mcp_server import PersistentUnifiedStore  # noqa: E402
from model_provider import ModelConfig  # noqa: E402
from sqlite_graph_store import SCHEMA_VERSION, SQLiteGraphStore, extract_rule_entities  # noqa: E402
from test_foliolamp_mcp import _MCPProcClient  # noqa: E402
from unified_foliolamp import CanonicalRecord, UnifiedFolioLamp  # noqa: E402


class _FakeEmbedChatProvider:
    """Deterministic local fake provider for testing SQLite embedding persistence and RRF."""

    def __init__(self) -> None:
        self.embed_calls: list[list[str]] = []
        self.chat_calls: int = 0

    def _vec_for(self, text: str) -> list[float]:
        low = text.lower()
        if "semantic-alpha" in low or "meaning-synonym" in low:
            return [1.0, 0.0, 0.0]
        if "bridge" in low or "gateway" in low:
            return [0.8, 0.6, 0.0]
        if "secret" in low:
            return [1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed(self, texts: list[str], *, local_only: bool = False) -> list[list[float]]:
        self.embed_calls.append(list(texts))
        return [self._vec_for(t) for t in texts]

    def chat(self, *, system_prompt: str, user_prompt: str, local_only: bool = False) -> str:
        self.chat_calls += 1
        return "Synthesized grounded answer"


class SQLiteHybridGraphTests(unittest.TestCase):
    def test_1_fail_closed_legacy_json_migration_all_shapes(self) -> None:
        """All malformed/missing local_only or missing sha256 shapes migrate as local_only=True
        and never leak to cloud hosts; duplicate IDs abort without leaking ID."""
        with tempfile.TemporaryDirectory() as td:
            legacy_json = Path(td) / "store.json"
            sqlite_path = Path(td) / "store.sqlite"

            valid_pub = CanonicalRecord(
                id="ok-pub", reference="notes/ok.md", title="WL-000101 OK",
                content="Public record", recorded_at="2026-12-20T09:00:00Z", local_only=False,
            )
            bad_shapes = [
                {"id": "s-missing-flag", "reference": "p/1.md", "title": "WL-000101 S1", "content": "SECRET_1", "recorded_at": "2026-12-20T10:00:00Z"},
                {"id": "s-none-flag", "reference": "p/2.md", "title": "WL-000101 S2", "content": "SECRET_2", "recorded_at": "2026-12-20T10:01:00Z", "local_only": None},
                {"id": "s-str-false", "reference": "p/3.md", "title": "WL-000101 S3", "content": "SECRET_3", "recorded_at": "2026-12-20T10:02:00Z", "local_only": "false"},
                {"id": "s-int-zero", "reference": "p/4.md", "title": "WL-000101 S4", "content": "SECRET_4", "recorded_at": "2026-12-20T10:03:00Z", "local_only": 0},
                {"id": "s-empty-str", "reference": "p/5.md", "title": "WL-000101 S5", "content": "SECRET_5", "recorded_at": "2026-12-20T10:04:00Z", "local_only": ""},
                {"id": "s-no-sha", "reference": "p/6.md", "title": "WL-000101 S6", "content": "SECRET_6", "recorded_at": "2026-12-20T10:05:00Z", "local_only": False},
            ]
            records_payload = [
                {
                    "id": valid_pub.id, "reference": valid_pub.reference, "title": valid_pub.title,
                    "content": valid_pub.content, "recorded_at": valid_pub.recorded_at,
                    "local_only": False, "revision": 1, "sha256": valid_pub.sha256,
                },
                *bad_shapes,
            ]
            legacy_json.write_text(json.dumps({"version": 2, "records": records_payload}), encoding="utf-8")

            store = SQLiteGraphStore(sqlite_path)
            self.assertTrue(store.migrated_from_legacy)
            self.assertEqual(stat.S_IMODE(sqlite_path.stat().st_mode), 0o600)
            by_id = {r.id: r for r in store.load_all_records()}
            self.assertFalse(by_id["ok-pub"].local_only)
            for shape in bad_shapes:
                self.assertTrue(by_id[shape["id"]].local_only, f"not fail-closed: {shape['id']}")

            # Cloud timeline and FTS5 search must expose ONLY ok-pub (0 leaks from all 6 shapes)
            tl = store.get_timeline(entity="WL-000101", exclude_local_only=True)
            self.assertEqual([r.id for r in tl["records"]], ["ok-pub"])
            fts = store.fts_search("WL-000101", exclude_local_only=True)
            self.assertEqual([r.id for r, _ in fts], ["ok-pub"])

            # Duplicate IDs in legacy JSON -> rejected with no ID leak and 0 rows written
            dup_json = Path(td) / "dup.json"
            dup_db = Path(td) / "dup.sqlite"
            dup_json.write_text(json.dumps({"version": 2, "records": [records_payload[0], records_payload[0]]}), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                SQLiteGraphStore(dup_db)
            self.assertNotIn("ok-pub", str(ctx.exception))

    def test_2_atomic_migration_all_or_nothing(self) -> None:
        """A single corrupt record mid-file must roll back all rows (0 partial rows)
        so a second open also fails rather than opening with partial records."""
        with tempfile.TemporaryDirectory() as td:
            legacy_json = Path(td) / "corrupt.json"
            sqlite_path = Path(td) / "corrupt.sqlite"
            recs = []
            for i in range(20):
                r = CanonicalRecord(
                    id=f"r-{i:02d}", reference=f"notes/{i:02d}.md", title=f"Doc {i}",
                    content=f"Body {i}", recorded_at=f"2026-12-20T00:{i:02d}:00Z", local_only=False,
                )
                recs.append({
                    "id": r.id, "reference": r.reference, "title": r.title, "content": r.content,
                    "recorded_at": r.recorded_at, "local_only": False, "revision": 1,
                    "sha256": ("0" * 64) if i == 10 else r.sha256,
                })
            legacy_json.write_text(json.dumps({"version": 2, "records": recs}), encoding="utf-8")

            with self.assertRaises(ValueError) as ctx1:
                SQLiteGraphStore(sqlite_path)
            self.assertNotIn("r-10", str(ctx1.exception))

            con = sqlite3.connect(str(sqlite_path))
            try:
                cnt = con.execute("SELECT COUNT(*) FROM records").fetchone()[0]
                self.assertEqual(cnt, 0)
            finally:
                con.close()

            with self.assertRaises(ValueError):
                SQLiteGraphStore(sqlite_path)

    def test_3_korean_particles_pr_normalization_and_no_bad_tags(self) -> None:
        """Korean particles, 'PR #2' lookup normalization, and no numeric garbage tags."""
        ents = dict(extract_rule_entities("WL-000101을 검수하고 PR #2에서 통과", "WL-000101에서 R-WL0101의 #foliolamp 적용"))
        self.assertIn("WL-000101", ents)
        self.assertIn("R-WL0101", ents)
        self.assertIn("PR#2", ents)
        self.assertIn("foliolamp", ents)
        self.assertNotIn("2에서", ents)

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "store.sqlite"
            cli = _MCPProcClient(db, {"FOLIOLAMP_HOST_TRUST": "cloud"})
            try:
                cli.call("initialize", {})
                cli.tool(
                    "foliolamp_record_save",
                    {
                        "id": "k-1",
                        "reference": "notes/k1.md",
                        "title": "WL-000101을 PR #2에서 반영",
                        "content": "WL-000101에서 최종 CI 통과.",
                        "recorded_at": "2026-12-22T04:10:00Z",
                    },
                )
                for q_ent in ("WL-000101", "PR #2", "PR#2", "pr #2"):
                    err, tl = cli.tool("foliolamp_timeline", {"entity": q_ent})
                    self.assertFalse(err, f"failed for {q_ent}: {tl}")
                    self.assertEqual([r["id"] for r in tl["timeline"]], ["k-1"])
            finally:
                cli.close()

    def test_4_latest_timeline_truncation_and_explicit_entities_preserved(self) -> None:
        """Timeline returns latest N records chronologically with truncated/total_matched,
        and omitting entities on re-save preserves prior explicit entities."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "store.sqlite"
            cli = _MCPProcClient(db, {"FOLIOLAMP_HOST_TRUST": "cloud"})
            try:
                cli.call("initialize", {})
                for i in range(25):
                    cli.tool(
                        "foliolamp_record_save",
                        {
                            "id": f"ev-{i:02d}",
                            "reference": f"notes/ev-{i:02d}.md",
                            "title": f"WL-000101 Event {i}",
                            "content": f"Decision step {i}",
                            "recorded_at": f"2026-12-21T00:{i:02d}:00Z",
                            "entities": ["alpha-proj"] if i == 24 else None,
                        },
                    )
                err, tl = cli.tool("foliolamp_timeline", {"entity": "WL-000101"})
                self.assertFalse(err)
                self.assertEqual([r["id"] for r in tl["timeline"]], [f"ev-{i:02d}" for i in range(15, 25)])
                self.assertEqual(tl["total_matched"], 25)
                self.assertTrue(tl["truncated"])

                cli.tool(
                    "foliolamp_record_save",
                    {
                        "id": "ev-24",
                        "reference": "notes/ev-24.md",
                        "title": "WL-000101 Event 24 updated",
                        "content": "Updated final decision",
                        "recorded_at": "2026-12-21T00:24:00Z",
                    },
                )
                err, tl_ent = cli.tool("foliolamp_timeline", {"entity": "alpha-proj"})
                self.assertFalse(err)
                self.assertEqual([r["id"] for r in tl_ent["timeline"]], ["ev-24"])
            finally:
                cli.close()

    def test_5_date_false_positives_legacy_json_error_and_public_mcp_config(self) -> None:
        """Korean date false positives return 0 hits, .json rejects entities/links, mcp.json stays generic."""
        engine = UnifiedFolioLamp(ModelConfig(mode="none"))
        engine.upsert_record(
            CanonicalRecord(
                id="pub-1", reference="notes/p.md", title="2026년 12월 21일 결과 확인",
                content="12월 21일 FolioLamp 작업 문서 검토 결과 보고",
                recorded_at="2026-12-21T00:00:00Z", local_only=False,
            )
        )
        for q in (
            "12월 21일 회의실 예약했어?",
            "2026년 12월 21일 점심 메뉴 알려줘",
            "이번 작업 문서 상태 확인 결과",
        ):
            refs, _ = engine.search(q, allowed_ids={"pub-1"}, limit=5, exclude_local_only=True)
            self.assertEqual(refs, [], f"false positive for: {q}")

        with tempfile.TemporaryDirectory() as td:
            jpath = Path(td) / "legacy.json"
            pstore = PersistentUnifiedStore(UnifiedFolioLamp(ModelConfig(mode="none")), jpath)
            with self.assertRaises(ValueError):
                pstore.atomic_upsert(
                    CanonicalRecord(
                        id="j-1", reference="notes/j1.md", title="T", content="C",
                        recorded_at="2026-12-22T00:00:00Z",
                    ),
                    local_only_explicit=True,
                    entities=["custom-tag"],
                )

        mcp_raw = (_HERE / "mcp.json").read_text(encoding="utf-8")
        self.assertNotIn("18344", mcp_raw)
        self.assertNotIn("qwen4", mcp_raw)

    def test_6_causal_cloud_zero_leak_and_concurrent_writes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "store.sqlite"
            errors: list[Exception] = []

            def worker(prefix: str, local_only: bool) -> None:
                try:
                    store = SQLiteGraphStore(db)
                    for i in range(40):
                        store.upsert(
                            CanonicalRecord(
                                id=f"{prefix}-{i:03d}",
                                reference=f"notes/{prefix}-{i:03d}.md",
                                title=f"WL-000101 {prefix} {i}",
                                content=f"Content {prefix} {i}",
                                recorded_at="2026-12-22T00:00:00Z",
                                local_only=local_only,
                            ),
                            local_only_explicit=True,
                        )
                except Exception as exc:
                    errors.append(exc)

            t1 = threading.Thread(target=worker, args=("pub", False))
            t2 = threading.Thread(target=worker, args=("priv", True))
            t1.start()
            t2.start()
            t1.join()
            t2.join()
            self.assertEqual(errors, [])
            recs = SQLiteGraphStore(db).load_all_records()
            self.assertEqual(len(recs), 80)
            self.assertEqual(sum(1 for r in recs if r.local_only), 40)

    def test_7_long_records_keep_latest_anchor_and_matching_edges(self) -> None:
        """Long records fill budget from latest first, queried record_id is always kept,
        and returned edges never reference records omitted from timeline."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "long.sqlite"
            cli = _MCPProcClient(db, {"FOLIOLAMP_HOST_TRUST": "cloud"})
            try:
                cli.call("initialize", {})
                for i in range(12):
                    links = [{"target_id": f"long-{i-1:02d}", "relation": "follows"}] if i > 0 else None
                    cli.tool(
                        "foliolamp_record_save",
                        {
                            "id": f"long-{i:02d}",
                            "reference": f"notes/long-{i:02d}.md",
                            "title": f"WL-000101 Long {i}",
                            "content": f"BODY_{i:02d}_" + ("X" * 3980),
                            "recorded_at": f"2026-12-21T00:{i:02d}:00Z",
                            "links": links,
                        },
                    )
                err, tl = cli.tool("foliolamp_timeline", {"entity": "WL-000101", "limit": 10})
                self.assertFalse(err)
                ids = [r["id"] for r in tl["timeline"]]
                self.assertEqual(ids[-1], "long-11")
                self.assertEqual(ids, sorted(ids))
                self.assertTrue(tl["truncated"])
                id_set = set(ids)
                for e in tl["edges"]:
                    self.assertIn(e["src_id"], id_set)
                    self.assertIn(e["dst_id"], id_set)

                cli.tool(
                    "foliolamp_record_save",
                    {
                        "id": "anchor-old",
                        "reference": "notes/old.md",
                        "title": "Old Anchor",
                        "content": "Initial decision",
                        "recorded_at": "2026-12-01T00:00:00Z",
                    },
                )
                for j in range(12):
                    cli.tool(
                        "foliolamp_record_save",
                        {
                            "id": f"new-nb-{j:02d}",
                            "reference": f"notes/nb-{j:02d}.md",
                            "title": f"Newer Neighbor {j}",
                            "content": f"Follow-up {j}",
                            "recorded_at": f"2026-12-22T01:{j:02d}:00Z",
                            "links": [{"target_id": "anchor-old", "relation": "caused_by"}],
                        },
                    )
                err, tl_old = cli.tool("foliolamp_timeline", {"record_id": "anchor-old", "limit": 10})
                self.assertFalse(err)
                old_ids = [r["id"] for r in tl_old["timeline"]]
                self.assertIn("anchor-old", old_ids)
                self.assertEqual(old_ids[0], "anchor-old")
                self.assertIn("new-nb-11", old_ids)
                self.assertEqual(len(tl_old["edges"]), 9)
                for e in tl_old["edges"]:
                    self.assertIn(e["src_id"], set(old_ids))
                    self.assertIn(e["dst_id"], set(old_ids))
            finally:
                cli.close()

    def test_8_private_neighbor_zero_leak_and_entity_precision(self) -> None:
        """Letter-only R- IDs, compound Korean hashtag particles (#검수에서도), and private neighbor blocking."""
        ents = dict(
            extract_rule_entities(
                "#검수에서도 #배포까지도 #정확도 #전문가 통과",
                "check r-values, R-SAMPLE, R-DEMO01, and R-WL0101은 완료",
            )
        )
        self.assertIn("검수", ents)
        self.assertIn("배포", ents)
        self.assertIn("정확도", ents)
        self.assertIn("전문가", ents)
        self.assertIn("R-SAMPLE", ents)
        self.assertIn("R-DEMO01", ents)
        self.assertIn("R-WL0101", ents)
        self.assertNotIn("R-VALUES", ents)
        self.assertNotIn("r-values", ents)

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "priv.sqlite"
            cli_local = _MCPProcClient(db, {"FOLIOLAMP_HOST_TRUST": "local"})
            try:
                cli_local.call("initialize", {})
                cli_local.tool(
                    "foliolamp_record_save",
                    {
                        "id": "evt-1", "reference": "notes/e1.md", "title": "WL-000101 r2 hold",
                        "content": "Hold due to limit bug.", "recorded_at": "2026-12-21T09:00:00Z",
                        "local_only": False,
                    },
                )
                cli_local.tool(
                    "foliolamp_record_save",
                    {
                        "id": "evt-2", "reference": "notes/e2.md", "title": "WL-000101 r4 pass",
                        "content": "Fixed batching and passed review.", "recorded_at": "2026-12-22T03:08:00Z",
                        "local_only": False,
                        "links": [
                            {"target_id": "evt-1", "relation": "supersedes"},
                            {"target_id": "evt-priv", "relation": "related_to"},
                        ],
                    },
                )
                cli_local.tool(
                    "foliolamp_record_save",
                    {
                        "id": "evt-priv", "reference": "private/e3.md", "title": "WL-000101 private audit",
                        "content": "SECRET_LINKED_NEIGHBOR_BODY", "recorded_at": "2026-12-21T12:00:00Z",
                        "local_only": True,
                        "links": [{"target_id": "evt-2", "relation": "caused_by"}],
                    },
                )
            finally:
                cli_local.close()

            cli_cloud = _MCPProcClient(db, {"FOLIOLAMP_HOST_TRUST": "cloud"})
            try:
                cli_cloud.call("initialize", {})
                err, tl = cli_cloud.tool("foliolamp_timeline", {"entity": "WL-000101"})
                self.assertFalse(err)
                self.assertEqual([r["id"] for r in tl["timeline"]], ["evt-1", "evt-2"])
                self.assertEqual(tl["edges"], [{"src_id": "evt-2", "dst_id": "evt-1", "relation": "supersedes"}])
                self.assertNotIn("evt-priv", json.dumps(tl))
                self.assertNotIn("SECRET_LINKED_NEIGHBOR_BODY", json.dumps(tl))

                err, prep = cli_cloud.tool("foliolamp_prepare_synthesis", {"question": "batching passed review"})
                self.assertFalse(err)
                self.assertEqual([r["id"] for r in prep["canonical_records"]], ["evt-2"])
                self.assertEqual([r["id"] for r in prep["linked_records"]], ["evt-1"])
                self.assertIn("fts5", prep["recall_signals"])
                self.assertIn("graph", prep["recall_signals"])
                self.assertNotIn("evt-priv", json.dumps(prep))
            finally:
                cli_cloud.close()

    def test_9_schema_v1_to_v2_atomic_upgrade_and_fts_backfill(self) -> None:
        """Existing v1 SQLite stores upgrade atomically to v2 with FTS5 backfill and 0600 perms."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "v1.sqlite"
            pub = CanonicalRecord(
                id="v1-pub", reference="notes/v1.md", title="브릿지포트 v1 기록",
                content="구버전 스키마에서 저장된 공개 문서입니다.", recorded_at="2026-12-20T01:00:00Z",
                local_only=False,
            )
            priv = CanonicalRecord(
                id="v1-priv", reference="private/v1.md", title="브릿지포트 비공개",
                content="SECRET_V1_BODY", recorded_at="2026-12-20T02:00:00Z",
                local_only=True,
            )
            con = sqlite3.connect(str(db))
            try:
                con.executescript(
                    """
                    CREATE TABLE records (
                        id TEXT PRIMARY KEY NOT NULL,
                        reference TEXT NOT NULL,
                        title TEXT NOT NULL,
                        content TEXT NOT NULL,
                        recorded_at TEXT NOT NULL,
                        recorded_at_epoch REAL NOT NULL,
                        local_only INTEGER NOT NULL DEFAULT 0,
                        revision INTEGER NOT NULL DEFAULT 1,
                        sha256 TEXT NOT NULL
                    );
                    CREATE TABLE entities (
                        record_id TEXT NOT NULL,
                        entity TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        PRIMARY KEY (record_id, entity)
                    );
                    CREATE TABLE edges (
                        src_id TEXT NOT NULL,
                        dst_id TEXT NOT NULL,
                        relation TEXT NOT NULL,
                        PRIMARY KEY (src_id, dst_id, relation)
                    );
                    PRAGMA user_version = 1;
                    """
                )
                for r in (pub, priv):
                    con.execute(
                        "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (r.id, r.reference, r.title, r.content, r.recorded_at, 1766192400.0, 1 if r.local_only else 0, 1, r.sha256),
                    )
                con.commit()
            finally:
                con.close()

            store = SQLiteGraphStore(db)
            self.assertEqual(stat.S_IMODE(db.stat().st_mode), 0o600)
            con = sqlite3.connect(str(db))
            try:
                self.assertEqual(con.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION)
            finally:
                con.close()

            # Backfilled FTS5 matches compound Korean word via CJK bigrams and blocks local_only
            hits = store.fts_search("브릿지", exclude_local_only=True)
            self.assertEqual([r.id for r, _ in hits], ["v1-pub"])

    def test_10_fts5_cjk_bigrams_injection_safety_and_false_positive_guard(self) -> None:
        """FTS5 matches Korean compound words, resists FTS5 syntax injection, and rejects date-only noise."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "fts.sqlite"
            store = SQLiteGraphStore(db)
            store.upsert(
                CanonicalRecord(
                    id="doc-ko", reference="notes/ko.md", title="2026년 12월 21일 브릿지포트설정",
                    content="12월 21일 비공개차단 규칙과 FolioLamp 작업 문서 검토 완료",
                    recorded_at="2026-12-21T08:00:00Z", local_only=False,
                ),
                local_only_explicit=True,
            )
            store.upsert(
                CanonicalRecord(
                    id="doc-priv", reference="private/ko.md", title="브릿지포트설정 기밀",
                    content="SECRET_FTS_PRIVATE", recorded_at="2026-12-21T09:00:00Z", local_only=True,
                ),
                local_only_explicit=True,
            )

            # CJK bigram compound match
            hits = store.fts_search("브릿지", exclude_local_only=True)
            self.assertEqual([r.id for r, _ in hits], ["doc-ko"])
            hits2 = store.fts_search("비공개", exclude_local_only=True)
            self.assertEqual([r.id for r, _ in hits2], ["doc-ko"])

            # FTS5 adversarial syntax must never raise OperationalError
            for bad_q in (
                'AND OR NOT NEAR/5 (title_text:foo) "unclosed',
                "foo* -bar^2 :baz",
                "((( ))) \"\"\" '' ; DROP TABLE records; --",
            ):
                res = store.fts_search(bad_q, exclude_local_only=True)
                self.assertIsInstance(res, list)

            # Date-only unrelated question must return 0 hits
            self.assertEqual(store.fts_search("12월 21일 회의실 예약했어?", exclude_local_only=True), [])

    def test_11_sqlite_embeddings_persistence_invalidation_and_privacy(self) -> None:
        """Embeddings persist across instances, invalidate on content update, and enforce SQL local_only=0."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "vec.sqlite"
            store = SQLiteGraphStore(db)
            pub = CanonicalRecord(
                id="v-pub", reference="notes/vp.md", title="Alpha",
                content="Public doc", recorded_at="2026-12-21T01:00:00Z", local_only=False,
            )
            priv = CanonicalRecord(
                id="v-priv", reference="private/vp.md", title="Secret",
                content="Private doc", recorded_at="2026-12-21T02:00:00Z", local_only=True,
            )
            store.upsert(pub, local_only_explicit=True)
            store.upsert(priv, local_only_explicit=True)
            store.save_embeddings([
                (pub.id, pub.sha256, "local-embed-v1", [0.9, 0.1, 0.0]),
                (priv.id, priv.sha256, "local-embed-v1", [1.0, 0.0, 0.0]),
            ])

            # Reject NaN/Inf
            with self.assertRaises(ValueError):
                store.save_embeddings([(pub.id, pub.sha256, "local-embed-v1", [float("nan"), 0.0])])

            # Re-open from disk and verify SQL privacy filter blocks v-priv even though similarity=1.0
            store2 = SQLiteGraphStore(db)
            vhits = store2.vector_search([1.0, 0.0, 0.0], model_id="local-embed-v1", exclude_local_only=True)
            self.assertEqual([r.id for r, _ in vhits], ["v-pub"])

            # Updating v-pub invalidates its stale embedding
            pub_v2 = CanonicalRecord(
                id="v-pub", reference="notes/vp.md", title="Alpha",
                content="Public doc updated", recorded_at="2026-12-21T03:00:00Z", local_only=False,
            )
            store2.upsert(pub_v2, local_only_explicit=True)
            loaded = store2.load_embeddings("local-embed-v1", exclude_local_only=True)
            self.assertEqual(loaded, {})

    def test_12_three_signal_rrf_hybrid_recall_and_cached_query(self) -> None:
        """3-signal RRF fuses FTS5 + SQLite vector + 1-hop graph; UnifiedFolioLamp.query reuses SQLite cache."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "hybrid.sqlite"
            store = SQLiteGraphStore(db)
            recs = [
                CanonicalRecord(
                    id="doc-a", reference="notes/a.md", title="Bridge gateway alpha",
                    content="semantic-alpha bridge gateway design", recorded_at="2026-12-21T10:00:00Z", local_only=False,
                ),
                CanonicalRecord(
                    id="doc-b", reference="notes/b.md", title="Bridge note",
                    content="bridge only lexical match", recorded_at="2026-12-21T09:00:00Z", local_only=False,
                ),
                CanonicalRecord(
                    id="doc-c", reference="notes/c.md", title="Unrelated wording",
                    content="meaning-synonym zero lexical overlap", recorded_at="2026-12-21T11:00:00Z", local_only=False,
                ),
                CanonicalRecord(
                    id="doc-d", reference="notes/d.md", title="Root cause incident",
                    content="Original port mismatch incident", recorded_at="2026-12-20T08:00:00Z", local_only=False,
                ),
                CanonicalRecord(
                    id="doc-priv", reference="private/p.md", title="Bridge secret",
                    content="secret semantic-alpha", recorded_at="2026-12-21T12:00:00Z", local_only=True,
                ),
            ]
            for r in recs:
                links = [{"target_id": "doc-d", "relation": "caused_by"}] if r.id == "doc-a" else None
                store.upsert(r, local_only_explicit=True, links=links)

            store.save_embeddings([
                (recs[0].id, recs[0].sha256, "embed-1", [1.0, 0.0, 0.0]),
                (recs[1].id, recs[1].sha256, "embed-1", [0.0, 0.0, 1.0]),
                (recs[2].id, recs[2].sha256, "embed-1", [0.95, 0.1, 0.0]),
                (recs[4].id, recs[4].sha256, "embed-1", [1.0, 0.0, 0.0]),
            ])

            res = store.hybrid_recall(
                "bridge gateway",
                exclude_local_only=True,
                limit=3,
                query_vec=[1.0, 0.0, 0.0],
                model_id="embed-1",
                include_graph=True,
                promote_graph_neighbors=False,
            )
            top_ids = [r.id for r in res["records"]]
            self.assertEqual(top_ids[0], "doc-a")
            self.assertIn("doc-c", top_ids)  # recalled via SQLite vector despite 0 keyword overlap
            self.assertNotIn("doc-priv", top_ids)
            self.assertEqual([r.id for r in res["linked_records"]], ["doc-d"])
            self.assertEqual(res["causal_edges"], [{"src_id": "doc-a", "dst_id": "doc-d", "relation": "caused_by"}])
            self.assertEqual(res["signals_used"], ["fts5", "vector", "graph"])

            # End-to-end UnifiedFolioLamp.query with SQLite cache reuse
            cfg = ModelConfig(mode="local", base_url="http://127.0.0.1:11434/v1", chat_model="m1", embed_model="embed-2")
            engine = UnifiedFolioLamp(cfg)
            fake = _FakeEmbedChatProvider()
            engine.provider = fake  # type: ignore[assignment]
            engine.replace_all_records(store.load_all_records())

            q1 = engine.query(
                "bridge gateway",
                allowed_ids=engine.all_ids(),
                limit=3,
                exclude_local_only=True,
                graph_store=store,
            )
            self.assertEqual(q1["synthesis"], "Synthesized grounded answer")
            self.assertNotIn("doc-priv", [r["id"] for r in q1["references"]])
            calls_after_q1 = len(fake.embed_calls)
            # Second identical query must reuse SQLite embeddings (only 1 call for the query itself)
            q2 = engine.query(
                "bridge gateway",
                allowed_ids=engine.all_ids(),
                limit=3,
                exclude_local_only=True,
                graph_store=store,
            )
            self.assertEqual(q2["synthesis"], "Synthesized grounded answer")
            self.assertEqual(len(fake.embed_calls) - calls_after_q1, 1)

    def test_13_scale_fts5_500_records(self) -> None:
        """FTS5 handles 500 records cleanly with SQL local_only filtering."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "scale.sqlite"
            store = SQLiteGraphStore(db)
            for i in range(500):
                is_target = i in (123, 456)
                is_priv = i == 456
                store.upsert(
                    CanonicalRecord(
                        id=f"rec-{i:04d}",
                        reference=f"notes/rec-{i:04d}.md",
                        title=f"Entry {i} {'특수타겟모듈' if is_target else '일반항목'}",
                        content=f"Payload number {i} {'성능검증통과' if is_target else '보통본문'}",
                        recorded_at=f"2026-12-21T00:{i // 60:02d}:{i % 60:02d}Z",
                        local_only=is_priv,
                    ),
                    local_only_explicit=True,
                )
            hits = store.fts_search("특수타겟", exclude_local_only=True, limit=5)
            self.assertEqual([r.id for r, _ in hits], ["rec-0123"])

    def test_14_numbered_and_dated_queries_rank_exact_first(self) -> None:
        """Numbered/dated queries ('3차 검수 결과', '83건 통과', '12월 3일 회의') return exact record #1
        across search, prepare_synthesis, and query while keeping unrelated date queries at 0."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "numbered.sqlite"
            cli = _MCPProcClient(db, {"FOLIOLAMP_HOST_TRUST": "cloud"})
            try:
                cli.call("initialize", {})
                for i in range(1, 13):
                    cli.tool(
                        "foliolamp_record_save",
                        {
                            "id": f"n{i}",
                            "reference": f"notes/r{i}.md",
                            "title": f"{i}차 검수 결과",
                            "content": f"{i}차 검수 결과 요약: {80 + i}건 통과, 12월 {i}일 회의 정리.",
                            "recorded_at": f"2026-12-{i:02d}T10:00:00Z",
                        },
                    )
                for tool_name, arg_key, q in (
                    ("foliolamp_search", "query", "3차 검수 결과"),
                    ("foliolamp_prepare_synthesis", "question", "3차 검수 결과"),
                    ("foliolamp_query", "question", "3차 검수 결과"),
                ):
                    err, res = cli.tool(tool_name, {arg_key: q, "limit": 3})
                    self.assertFalse(err, f"{tool_name} failed: {res}")
                    ids = [r["id"] for r in (res.get("references") or res.get("canonical_records") or [])]
                    self.assertTrue(ids, f"{tool_name} empty for {q}")
                    self.assertEqual(ids[0], "n3", f"{tool_name} expected n3 first, got {ids}")

                for q, expected_id in (("83건 통과", "n3"), ("12월 3일 회의", "n3")):
                    err, res = cli.tool("foliolamp_search", {"query": q, "limit": 3})
                    self.assertFalse(err)
                    ids = [r["id"] for r in res["references"]]
                    self.assertEqual(ids[0], expected_id, f"expected {expected_id} first for {q}, got {ids}")

                # Unrelated date query must still return 0
                err, res_empty = cli.tool("foliolamp_search", {"query": "12월 3일 회의실 예약했어?", "limit": 5})
                self.assertFalse(err)
                self.assertEqual(res_empty["references"], [])
            finally:
                cli.close()

    def test_15_long_korean_15000_chars_tail_keyword_not_truncated(self) -> None:
        """A 15,000-char Korean record is searchable by a keyword at its very end alongside a short record."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "long_ko.sqlite"
            store = SQLiteGraphStore(db)
            filler = "가나다라마바사아자차카타파하 문서 본문 채우기 문장입니다. " * 480  # >15,000 chars
            self.assertGreaterEqual(len(filler), 15000)
            store.upsert(
                CanonicalRecord(
                    id="long", reference="notes/long.md", title="긴 한국어 기록",
                    content=filler + " 마지막꼬리표키워드 등대등불",
                    recorded_at="2026-12-21T10:00:00Z", local_only=False,
                ),
                local_only_explicit=True,
            )
            store.upsert(
                CanonicalRecord(
                    id="short", reference="notes/short.md", title="짧은 기록",
                    content="마지막꼬리표키워드 등대등불",
                    recorded_at="2026-12-21T11:00:00Z", local_only=False,
                ),
                local_only_explicit=True,
            )
            hits = store.fts_search("마지막꼬리표키워드", exclude_local_only=True, limit=5)
            hit_ids = {r.id for r, _ in hits}
            self.assertEqual(hit_ids, {"long", "short"})

    def test_16_hub_nodes_never_evict_rank1_exact_hit(self) -> None:
        """A rank-1 lexical hit with 0 edges stays #1 in prepare_synthesis and query even against hub nodes."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "hub.sqlite"
            cli = _MCPProcClient(db, {"FOLIOLAMP_HOST_TRUST": "cloud"})
            try:
                cli.call("initialize", {})
                # 6 hub nodes heavily interlinked, weaker lexical match
                for i in range(6):
                    links = [
                        {"target_id": f"n{j}", "relation": "related_to"}
                        for j in range(6) if j != i
                    ]
                    cli.tool(
                        "foliolamp_record_save",
                        {
                            "id": f"n{i}",
                            "reference": f"notes/n{i}.md",
                            "title": f"Hub node {i}",
                            "content": f"General discussion mentioning budget and approved and harbor among many other unrelated paragraphs {'extra ' * 40}",
                            "recorded_at": f"2026-12-21T12:0{i}:00Z",
                            "links": links,
                        },
                    )
                # Exact #1 hit with 0 edges
                cli.tool(
                    "foliolamp_record_save",
                    {
                        "id": "exact",
                        "reference": "notes/exact.md",
                        "title": "budget approved harbor",
                        "content": "budget approved harbor final sign-off.",
                        "recorded_at": "2026-12-20T09:00:00Z",
                    },
                )
                err1, prep = cli.tool("foliolamp_prepare_synthesis", {"question": "budget approved harbor", "limit": 5})
                self.assertFalse(err1)
                self.assertEqual(prep["canonical_records"][0]["id"], "exact")

                err2, qres = cli.tool("foliolamp_query", {"question": "budget approved harbor", "limit": 3})
                self.assertFalse(err2)
                self.assertEqual(qres["canonical_records"][0]["id"], "exact")
            finally:
                cli.close()

    def test_17_overflow_vector_degrades_gracefully_and_large_allowed_ids_over_500(self) -> None:
        """Oversized float32 (1e39) degrades gracefully in query; allowed_ids > 500 never drops matches."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "edge.sqlite"
            store = SQLiteGraphStore(db)
            rec = CanonicalRecord(
                id="r-ovf", reference="notes/ovf.md", title="Overflow guard",
                content="Unique overflow token alpha", recorded_at="2026-12-21T00:00:00Z", local_only=False,
            )
            store.upsert(rec, local_only_explicit=True)
            with self.assertRaises(ValueError):
                store.save_embeddings([(rec.id, rec.sha256, "m1", [1e39, 0.0])])

            class _OverflowProvider(_FakeEmbedChatProvider):
                def embed(self, texts: list[str], *, local_only: bool = False) -> list[list[float]]:
                    return [[1e39, 0.0, 0.0] for _ in texts]

            cfg = ModelConfig(mode="local", base_url="http://127.0.0.1:11434/v1", chat_model="m1", embed_model="m1")
            engine = UnifiedFolioLamp(cfg)
            engine.provider = _OverflowProvider()  # type: ignore[assignment]
            engine.replace_all_records(store.load_all_records())
            res = engine.query("Unique overflow token", allowed_ids={"r-ovf"}, limit=3, exclude_local_only=True, graph_store=store)
            self.assertEqual(res["synthesis"], "Synthesized grounded answer")
            self.assertEqual([r["id"] for r in res["references"]], ["r-ovf"])

            # >500 allowed_ids: insert 700 matching records where first 100 are disallowed and next 600 allowed
            db2 = Path(td) / "allow600.sqlite"
            store2 = SQLiteGraphStore(db2)
            allowed_600: set[str] = set()
            for i in range(700):
                rid = f"m-{i:04d}"
                # Make disallowed records score higher in title so premature LIMIT would miss allowed ones
                title = "harborcheck harborcheck" if i < 100 else "harborcheck"
                store2.upsert(
                    CanonicalRecord(
                        id=rid, reference=f"notes/{rid}.md", title=title,
                        content="harborcheck body", recorded_at="2026-12-21T00:00:00Z", local_only=False,
                    ),
                    local_only_explicit=True,
                )
                if i >= 100:
                    allowed_600.add(rid)
            hits = store2.fts_search("harborcheck", allowed_ids=allowed_600, exclude_local_only=True, limit=5)
            self.assertEqual(len(hits), 5)
            for r, _ in hits:
                self.assertIn(r.id, allowed_600)


if __name__ == "__main__":
    unittest.main()
