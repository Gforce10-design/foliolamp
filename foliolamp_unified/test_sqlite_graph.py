"""Comprehensive tests for Phase 2A r2 (based on d8cf8113, covering X-1..X-11)."""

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
from sqlite_graph_store import SQLiteGraphStore, extract_rule_entities  # noqa: E402
from test_foliolamp_mcp import _MCPProcClient  # noqa: E402
from unified_foliolamp import CanonicalRecord, UnifiedFolioLamp  # noqa: E402


class Phase2AR2SQLiteGraphTests(unittest.TestCase):
    def test_1_x1_fail_closed_legacy_json_migration_all_shapes(self) -> None:
        """X-1: All malformed/missing local_only or missing sha256 shapes migrate as local_only=True
        and never leak to cloud hosts; duplicate IDs abort without leaking ID."""
        with tempfile.TemporaryDirectory() as td:
            legacy_json = Path(td) / "store.json"
            sqlite_path = Path(td) / "store.sqlite"

            valid_pub = CanonicalRecord(
                id="ok-pub", reference="notes/ok.md", title="WL-000638 OK",
                content="Public record", recorded_at="2026-12-20T09:00:00Z", local_only=False,
            )
            bad_shapes = [
                {"id": "s-missing-flag", "reference": "p/1.md", "title": "WL-000638 S1", "content": "SECRET_1", "recorded_at": "2026-12-20T10:00:00Z"},
                {"id": "s-none-flag", "reference": "p/2.md", "title": "WL-000638 S2", "content": "SECRET_2", "recorded_at": "2026-12-20T10:01:00Z", "local_only": None},
                {"id": "s-str-false", "reference": "p/3.md", "title": "WL-000638 S3", "content": "SECRET_3", "recorded_at": "2026-12-20T10:02:00Z", "local_only": "false"},
                {"id": "s-int-zero", "reference": "p/4.md", "title": "WL-000638 S4", "content": "SECRET_4", "recorded_at": "2026-12-20T10:03:00Z", "local_only": 0},
                {"id": "s-empty-str", "reference": "p/5.md", "title": "WL-000638 S5", "content": "SECRET_5", "recorded_at": "2026-12-20T10:04:00Z", "local_only": ""},
                {"id": "s-no-sha", "reference": "p/6.md", "title": "WL-000638 S6", "content": "SECRET_6", "recorded_at": "2026-12-20T10:05:00Z", "local_only": False},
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

            # Cloud timeline must expose ONLY ok-pub (0 leaks from all 6 shapes)
            tl = store.get_timeline(entity="WL-000638", exclude_local_only=True)
            self.assertEqual([r.id for r in tl["records"]], ["ok-pub"])

            # Duplicate IDs in legacy JSON -> rejected with no ID leak and 0 rows written
            dup_json = Path(td) / "dup.json"
            dup_db = Path(td) / "dup.sqlite"
            dup_json.write_text(json.dumps({"version": 2, "records": [records_payload[0], records_payload[0]]}), encoding="utf-8")
            with self.assertRaises(ValueError) as ctx:
                SQLiteGraphStore(dup_db)
            self.assertNotIn("ok-pub", str(ctx.exception))

    def test_2_x2_atomic_migration_all_or_nothing(self) -> None:
        """X-2: A single corrupt record mid-file must roll back all rows (0 partial rows)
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

            # Verify 0 rows committed in SQLite
            con = sqlite3.connect(str(sqlite_path))
            try:
                cnt = con.execute("SELECT COUNT(*) FROM records").fetchone()[0]
                self.assertEqual(cnt, 0)
            finally:
                con.close()

            # Second open must STILL fail (never silently open with partial rows)
            with self.assertRaises(ValueError):
                SQLiteGraphStore(sqlite_path)

    def test_3_x3_x8_x9_korean_particles_pr_normalization_and_no_bad_tags(self) -> None:
        """X-3 Korean particles, X-8 'PR #2' lookup normalization, X-9 no '#2에서' garbage tags."""
        ents = dict(extract_rule_entities("WL-000638을 검수하고 PR #2에서 통과", "WL-000638에서 R-WL0638의 #foliolamp 적용"))
        self.assertIn("WL-000638", ents)
        self.assertIn("R-WL0638", ents)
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
                        "title": "WL-000638을 PR #2에서 반영",
                        "content": "WL-000638에서 최종 CI 통과.",
                        "recorded_at": "2026-12-22T04:10:00Z",
                    },
                )
                for q_ent in ("WL-000638", "PR #2", "PR#2", "pr #2"):
                    err, tl = cli.tool("foliolamp_timeline", {"entity": q_ent})
                    self.assertFalse(err, f"failed for {q_ent}: {tl}")
                    self.assertEqual([r["id"] for r in tl["timeline"]], ["k-1"])
            finally:
                cli.close()

    def test_4_x4_x5_latest_timeline_truncation_and_explicit_entities_preserved(self) -> None:
        """X-4: Timeline returns latest N records chronologically with truncated/total_matched.
        X-5: Omitting entities on re-save preserves prior explicit entities."""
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
                            "title": f"WL-000638 Event {i}",
                            "content": f"Decision step {i}",
                            "recorded_at": f"2026-12-21T00:{i:02d}:00Z",
                            "entities": ["alpha-proj"] if i == 24 else None,
                        },
                    )
                # Default limit=10 must return the LATEST 10 (ev-15..ev-24) in chronological ASC order
                err, tl = cli.tool("foliolamp_timeline", {"entity": "WL-000638"})
                self.assertFalse(err)
                self.assertEqual([r["id"] for r in tl["timeline"]], [f"ev-{i:02d}" for i in range(15, 25)])
                self.assertEqual(tl["total_matched"], 25)
                self.assertTrue(tl["truncated"])

                # X-5: Update ev-24 omitting entities -> explicit 'alpha-proj' must survive!
                cli.tool(
                    "foliolamp_record_save",
                    {
                        "id": "ev-24",
                        "reference": "notes/ev-24.md",
                        "title": "WL-000638 Event 24 updated",
                        "content": "Updated final decision",
                        "recorded_at": "2026-12-21T00:24:00Z",
                    },
                )
                err, tl_ent = cli.tool("foliolamp_timeline", {"entity": "alpha-proj"})
                self.assertFalse(err)
                self.assertEqual([r["id"] for r in tl_ent["timeline"]], ["ev-24"])
            finally:
                cli.close()

    def test_5_x7_x10_w1_w2_w3_regressions(self) -> None:
        """X-7 Korean date false positives, X-10 .json store rejects entities/links, W-1/W-3."""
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
            self.assertEqual(refs, [], f"X-7/W-2 false positive for: {q}")

        # X-10: legacy .json store must error when entities/links are passed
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

        # W-3: no internal port/model in public mcp.json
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
                                title=f"WL-000638 {prefix} {i}",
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

    def test_7_y1_long_records_keep_latest_anchor_and_matching_edges(self) -> None:
        """Y-1: Long records fill budget from latest first, queried record_id is always kept,
        and returned edges never reference records omitted from timeline."""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "y1.sqlite"
            cli = _MCPProcClient(db, {"FOLIOLAMP_HOST_TRUST": "cloud"})
            try:
                cli.call("initialize", {})
                # 12 records x 4,000 chars linked sequentially
                for i in range(12):
                    links = [{"target_id": f"long-{i-1:02d}", "relation": "follows"}] if i > 0 else None
                    cli.tool(
                        "foliolamp_record_save",
                        {
                            "id": f"long-{i:02d}",
                            "reference": f"notes/long-{i:02d}.md",
                            "title": f"WL-000638 Long {i}",
                            "content": f"BODY_{i:02d}_" + ("X" * 3980),
                            "recorded_at": f"2026-12-21T00:{i:02d}:00Z",
                            "links": links,
                        },
                    )
                err, tl = cli.tool("foliolamp_timeline", {"entity": "WL-000638", "limit": 10})
                self.assertFalse(err)
                ids = [r["id"] for r in tl["timeline"]]
                # Latest record long-11 MUST be included, in chronological ASC order
                self.assertEqual(ids[-1], "long-11")
                self.assertEqual(ids, sorted(ids))
                self.assertTrue(tl["truncated"])
                # Every edge endpoint MUST exist in returned timeline
                id_set = set(ids)
                for e in tl["edges"]:
                    self.assertIn(e["src_id"], id_set)
                    self.assertIn(e["dst_id"], id_set)

                # Querying an OLD record_id with 12 newer neighbors MUST still include the anchor + edges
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

    def test_8_y2_y3_z1_z2_private_neighbor_zero_leak_and_entity_precision(self) -> None:
        """Z-1 (R-XSMKCY/R-CNPE0R/R-WL0638은 match, r-values filtered),
        Z-2 (#정확도 keeps 정확도 and #검수는 matches 검수), and Y-3 private neighbor 0-byte block."""
        ents = dict(
            extract_rule_entities(
                "#검수는 #정확도 #전문가 통과",
                "check r-values, R-XSMKCY, R-CNPE0R, and R-WL0638은 완료",
            )
        )
        self.assertIn("검수", ents)
        self.assertIn("정확도", ents)
        self.assertIn("전문가", ents)
        self.assertIn("R-XSMKCY", ents)
        self.assertIn("R-CNPE0R", ents)
        self.assertIn("R-WL0638", ents)
        self.assertNotIn("R-VALUES", ents)
        self.assertNotIn("r-values", ents)

        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "y3.sqlite"
            cli_local = _MCPProcClient(db, {"FOLIOLAMP_HOST_TRUST": "local"})
            try:
                cli_local.call("initialize", {})
                cli_local.tool(
                    "foliolamp_record_save",
                    {
                        "id": "evt-1", "reference": "notes/e1.md", "title": "WL-000638 r2 hold",
                        "content": "Hold due to limit bug.", "recorded_at": "2026-12-21T09:00:00Z",
                        "local_only": False,
                    },
                )
                cli_local.tool(
                    "foliolamp_record_save",
                    {
                        "id": "evt-2", "reference": "notes/e2.md", "title": "WL-000638 r4 pass",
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
                        "id": "evt-priv", "reference": "private/e3.md", "title": "WL-000638 private audit",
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
                err, tl = cli_cloud.tool("foliolamp_timeline", {"entity": "WL-000638"})
                self.assertFalse(err)
                self.assertEqual([r["id"] for r in tl["timeline"]], ["evt-1", "evt-2"])
                self.assertEqual(tl["edges"], [{"src_id": "evt-2", "dst_id": "evt-1", "relation": "supersedes"}])
                self.assertNotIn("evt-priv", json.dumps(tl))
                self.assertNotIn("SECRET_LINKED_NEIGHBOR_BODY", json.dumps(tl))

                err, prep = cli_cloud.tool("foliolamp_prepare_synthesis", {"question": "batching passed review"})
                self.assertFalse(err)
                self.assertEqual([r["id"] for r in prep["canonical_records"]], ["evt-2"])
                self.assertEqual([r["id"] for r in prep["linked_records"]], ["evt-1"])
                self.assertNotIn("evt-priv", json.dumps(prep))
            finally:
                cli_cloud.close()


if __name__ == "__main__":
    unittest.main()
