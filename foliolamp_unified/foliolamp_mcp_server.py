#!/usr/bin/env python3
"""FolioLamp Unified MCP Server (stdio JSON-RPC 2.0, Python stdlib only).

Security & consistency guarantees:
- Host trust is determined server-side via FOLIOLAMP_HOST_TRUST ("cloud" by default,
  fail-closed). Untrusted/cloud hosts NEVER receive local_only content, IDs, paths,
  hashes, or existence counts from any tool, and cannot overwrite existing local_only records.
- Multi-process consistency: file-locked (fcntl.flock) read-modify-write transactions
  with automatic disk reload before every read/write, symlink rejection, and atomic 0o600
  persistence. Failed writes roll back in-memory state.
- Default store path lives outside the source tree (~/.local/share/foliolamp/store.sqlite).
- Resilient stdio loop: rejects oversized lines, deeply nested JSON, huge integers, and
  unpaired Unicode surrogates without ever terminating the server process.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Iterator

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from model_provider import ModelConfig  # noqa: E402
from sqlite_graph_store import ALLOWED_RELATIONS, SQLiteGraphStore  # noqa: E402
from unified_foliolamp import CanonicalRecord, UnifiedFolioLamp  # noqa: E402


SERVER_INFO = {"name": "foliolamp-unified", "version": "0.5.0"}
PROTOCOL_VERSION = "2024-11-05"
MAX_JSONRPC_LINE_BYTES = 1024 * 1024  # 1 MiB
MAX_RECORD_CHARS = 4000
MAX_TOTAL_CONTEXT_CHARS = 16000


def _default_store_path() -> Path:
    env_store = os.environ.get("FOLIOLAMP_STORE", "").strip()
    if env_store:
        return Path(env_store).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".local" / "share")
    return base / "foliolamp" / "store.sqlite"


def _contains_surrogate(obj: Any) -> bool:
    """Iterative check for unpaired UTF-16 surrogates (safe against deep nesting)."""
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            for ch in cur:
                if 0xD800 <= ord(ch) <= 0xDFFF:
                    return True
        elif isinstance(cur, dict):
            stack.extend(cur.keys())
            stack.extend(cur.values())
        elif isinstance(cur, list):
            stack.extend(cur)
    return False


def _load_config_from_env() -> tuple[ModelConfig, str, bool]:
    raw_mode = os.environ.get("FOLIOLAMP_MODE", "host_subscription").strip().lower()
    raw_trust = os.environ.get("FOLIOLAMP_HOST_TRUST", "cloud").strip().lower()
    host_is_cloud = raw_trust != "local"

    if raw_mode in ("", "host_subscription", "subscription", "none"):
        return ModelConfig(mode="none"), "host_subscription", host_is_cloud

    cfg = ModelConfig(
        mode=raw_mode,
        protocol=os.environ.get("FOLIOLAMP_PROTOCOL", "openai_compat").strip().lower(),
        base_url=os.environ.get("FOLIOLAMP_BASE_URL", "").strip(),
        chat_model=os.environ.get("FOLIOLAMP_CHAT_MODEL", "").strip(),
        embed_model=os.environ.get("FOLIOLAMP_EMBED_MODEL", "").strip(),
        api_key_env=os.environ.get("FOLIOLAMP_API_KEY_ENV", "").strip(),
        allow_cloud=os.environ.get("FOLIOLAMP_ALLOW_CLOUD", "").strip() in ("1", "true", "yes"),
        timeout_sec=float(os.environ.get("FOLIOLAMP_TIMEOUT_SEC", "15")),
        allow_insecure_loopback_for_test=os.environ.get(
            "FOLIOLAMP_TEST_ALLOW_INSECURE_LOOPBACK", ""
        ).strip()
        in ("1", "true", "yes"),
    )
    return cfg, raw_mode, host_is_cloud


class PersistentUnifiedStore:
    """Unified persistence layer supporting SQLite+Graph (.sqlite/.db, default) and legacy JSON."""

    def __init__(self, engine: UnifiedFolioLamp, store_path: Path | None):
        self.engine = engine
        self.store_path = store_path
        self._last_sig: tuple[int, int, int] | None = None
        self.graph_store: SQLiteGraphStore | None = None
        if self.store_path:
            self._reject_symlink(self.store_path)
            if self.store_path.suffix.lower() in (".sqlite", ".sqlite3", ".db"):
                self.graph_store = SQLiteGraphStore(self.store_path)
                self.engine.replace_all_records(self.graph_store.load_all_records())
            elif self.store_path.exists():
                with self._file_lock(exclusive=False):
                    self._load_unlocked()

    @staticmethod
    def _reject_symlink(path: Path) -> None:
        if path.is_symlink():
            raise ValueError("symlink store path is not allowed")

    def _lock_path(self) -> Path:
        assert self.store_path is not None
        return self.store_path.with_name(self.store_path.name + ".lock")

    @contextmanager
    def _file_lock(self, *, exclusive: bool) -> Iterator[None]:
        if not self.store_path:
            yield
            return
        self._reject_symlink(self.store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        lp = self._lock_path()
        self._reject_symlink(lp)
        fd = os.open(str(lp), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _disk_signature(self) -> tuple[int, int, int] | None:
        if not self.store_path:
            return None
        self._reject_symlink(self.store_path)
        if not self.store_path.exists():
            return None
        st = self.store_path.lstat()
        return (st.st_ino, st.st_mtime_ns, st.st_size)

    def _load_unlocked(self) -> None:
        if not self.store_path:
            return
        self._reject_symlink(self.store_path)
        if not self.store_path.exists():
            self.engine.replace_all_records([])
            self._last_sig = None
            return
        raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        loaded: list[CanonicalRecord] = []
        seen_ids: set[str] = set()
        for item in raw.get("records", []):
            raw_local = item.get("local_only")
            stored_sha = item.get("sha256")
            has_sha = isinstance(stored_sha, str) and bool(stored_sha.strip())
            # Fail-closed: missing or non-boolean local_only, or missing sha256 (e.g. legacy imports),
            # is always treated as private (local_only=True) so it never leaks to cloud references.
            if not isinstance(raw_local, bool) or not has_sha:
                effective_local_only = True
            else:
                effective_local_only = raw_local
            rec = CanonicalRecord(
                id=str(item["id"]),
                reference=str(item["reference"]),
                title=str(item["title"]),
                content=str(item["content"]),
                recorded_at=str(item["recorded_at"]),
                local_only=effective_local_only,
                revision=int(item.get("revision", 1)),
            )
            if rec.id in seen_ids:
                # Never leak record IDs in integrity error messages.
                raise ValueError("store integrity verification failed")
            if has_sha and stored_sha != rec.sha256:
                # Never leak record IDs in integrity error messages.
                raise ValueError("store integrity verification failed")
            seen_ids.add(rec.id)
            loaded.append(rec)
        self.engine.replace_all_records(loaded)
        self._last_sig = self._disk_signature()

    def reload_if_changed(self) -> None:
        if not self.store_path:
            return
        if self.graph_store is not None:
            self.engine.replace_all_records(self.graph_store.load_all_records())
            return
        with self._file_lock(exclusive=False):
            sig = self._disk_signature()
            if sig != self._last_sig:
                self._load_unlocked()

    def _write_unlocked(self) -> None:
        if not self.store_path:
            return
        self._reject_symlink(self.store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        records = sorted(self.engine.list_records(exclude_local_only=False), key=lambda x: x.id)
        payload = {
            "version": 2,
            "records": [
                {
                    "id": r.id,
                    "reference": r.reference,
                    "title": r.title,
                    "content": r.content,
                    "recorded_at": r.recorded_at,
                    "local_only": r.local_only,
                    "revision": r.revision,
                    "sha256": r.sha256,
                }
                for r in records
            ],
        }
        serialized = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=".foliolamp_store_", suffix=".tmp", dir=str(self.store_path.parent)
        )
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
                fh.flush()
                os.fsync(fh.fileno())
            self._reject_symlink(self.store_path)
            os.replace(tmp_name, self.store_path)
            os.chmod(self.store_path, 0o600)
            self._last_sig = self._disk_signature()
        except Exception:
            try:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def atomic_upsert(
        self,
        record: CanonicalRecord,
        *,
        local_only_explicit: bool,
        reject_overwrite_local_only: bool = False,
        entities: list[str] | None = None,
        links: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], int]:
        """Locked read-modify-write upsert; rolls back memory on disk failure."""
        if self.graph_store is not None:
            saved, total = self.graph_store.upsert(
                record,
                local_only_explicit=local_only_explicit,
                reject_overwrite_local_only=reject_overwrite_local_only,
                entities=entities,
                links=links,
            )
            self.engine.replace_all_records(self.graph_store.load_all_records())
            return saved, total
        # X-10: Do not silently drop entities/links on legacy .json stores.
        if entities or links:
            raise ValueError("entities and links require a SQLite store (.sqlite)")
        with self._file_lock(exclusive=True):
            if self.store_path and self._disk_signature() != self._last_sig:
                self._load_unlocked()
            existing = self.engine.get_record(record.id)
            if reject_overwrite_local_only and existing is not None and existing.local_only:
                raise PermissionError("write rejected by privacy policy")
            snapshot_before = list(self.engine.list_records(exclude_local_only=False))
            try:
                res = self.engine.upsert_record(
                    record,
                    preserve_local_only_if_omitted=True,
                    local_only_explicit=local_only_explicit,
                )
                self._write_unlocked()
                return res, self.engine.record_count()
            except Exception:
                self.engine.replace_all_records(snapshot_before)
                raise

    def all_ids(self) -> set[str]:
        return self.engine.all_ids()


TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "name": "foliolamp_record_save",
        "description": (
            "Save or update a canonical work/decision record. Omitting local_only "
            "preserves an existing record's privacy setting. Cloud hosts cannot "
            "overwrite existing local_only records."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "Stable record ID"},
                "reference": {"type": "string", "description": "Relative Obsidian/canonical path with optional #anchor"},
                "title": {"type": "string", "description": "Short record title"},
                "content": {"type": "string", "description": "Canonical facts, dates, decisions, and reasons"},
                "recorded_at": {"type": "string", "description": "ISO-8601 timestamp (defaults to current UTC)"},
                "local_only": {
                    "type": "boolean",
                    "description": "True for sensitive records that must never be sent to cloud models",
                },
                "entities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit entity tags (preserved on update if omitted; requires .sqlite store)",
                },
                "links": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "target_id": {"type": "string"},
                            "relation": {"type": "string", "enum": sorted(ALLOWED_RELATIONS)},
                        },
                        "required": ["target_id", "relation"],
                    },
                    "description": "Optional causal/temporal links to other record IDs (requires .sqlite store)",
                },
            },
            "required": ["id", "reference", "title", "content"],
        },
    },
    {
        "name": "foliolamp_search",
        "description": (
            "Model-free Layer-1 exact source search supporting keywords and natural-language "
            "questions (limit 1..10). Enforces server-side local_only protection."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keywords or natural-language question"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 3},
                "allowed_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional explicit allow-list of record IDs",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "foliolamp_session_context",
        "description": (
            "Return recent canonical records with exact dates, hashes, and relative references "
            "for session start context injection."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                "host_is_cloud": {
                    "type": "boolean",
                    "description": "Can only tighten privacy; server FOLIOLAMP_HOST_TRUST=cloud always enforces blocking.",
                },
            },
        },
    },
    {
        "name": "foliolamp_prepare_synthesis",
        "description": (
            "Subscription-model friendly synthesis handoff (zero extra API keys). "
            "Gathers grounded canonical records + citation anchors for the host subscribed AI."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Natural-language or keyword question"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                "host_is_cloud": {
                    "type": "boolean",
                    "description": "Can only tighten privacy; server FOLIOLAMP_HOST_TRUST=cloud always enforces blocking.",
                },
                "allowed_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["question"],
        },
    },
    {
        "name": "foliolamp_query",
        "description": (
            "Unified single-entry query: runs Layer-1 exact search plus Layer-2 synthesis "
            "via configured local/cloud API model, or returns a grounded handoff package "
            "for host subscription models."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 3},
                "host_is_cloud": {
                    "type": "boolean",
                    "description": "Can only tighten privacy; server FOLIOLAMP_HOST_TRUST=cloud always enforces blocking.",
                },
                "allowed_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["question"],
        },
    },
    {
        "name": "foliolamp_timeline",
        "description": (
            "Retrieve the latest matching chronological records for an entity (e.g. WL-000101) "
            "or 1-hop causal/temporal event chains around a record_id. Enforces server-side "
            "local_only blocking in SQL."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": "Entity or work ID to trace over time"},
                "record_id": {"type": "string", "description": "Record ID to expand 1-hop causal/temporal neighbors"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 10},
                "host_is_cloud": {
                    "type": "boolean",
                    "description": "Can only tighten privacy; server FOLIOLAMP_HOST_TRUST=cloud always enforces blocking.",
                },
                "allowed_ids": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
]

_TOOL_NAMES = frozenset(t["name"] for t in TOOLS_SCHEMA)


def _require_int_in_range(args: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    if key not in args or args[key] is None:
        return default
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{key} must be an integer")
    if val < lo or val > hi:
        raise ValueError(f"{key} must be between {lo} and {hi}")
    return val


def _require_str(args: dict[str, Any], key: str, *, allow_empty: bool = False) -> str:
    if key not in args or not isinstance(args[key], str):
        raise ValueError(f"{key} must be a string")
    if not allow_empty and not args[key].strip():
        raise ValueError(f"{key} must be non-empty")
    return args[key]


def _truncate_content(text: str, remaining_budget: int) -> tuple[str, bool]:
    cap = min(MAX_RECORD_CHARS, max(0, remaining_budget))
    if len(text) <= cap:
        return text, False
    return text[:cap], True


class FolioLampMCPServer:
    def __init__(
        self,
        store: PersistentUnifiedStore,
        configured_mode: str,
        *,
        server_host_is_cloud: bool = True,
        rate_limit_per_sec: int = 100,
    ):
        self.store = store
        self.configured_mode = configured_mode
        self.server_host_is_cloud = server_host_is_cloud
        self.rate_limit_per_sec = max(1, rate_limit_per_sec)
        self._call_times: deque[float] = deque()
        self._initialized = False

    def _check_rate_limit(self) -> None:
        now = time.monotonic()
        cutoff = now - 1.0
        while self._call_times and self._call_times[0] < cutoff:
            self._call_times.popleft()
        if len(self._call_times) >= self.rate_limit_per_sec:
            raise RuntimeError("rate limit exceeded")
        self._call_times.append(now)

    def _effective_host_is_cloud(self, args: dict[str, Any]) -> bool:
        if self.server_host_is_cloud:
            return True
        raw = args.get("host_is_cloud")
        if raw is None:
            return False
        if not isinstance(raw, bool):
            raise ValueError("host_is_cloud must be a boolean")
        return raw

    def _resolve_allowed(self, args: dict[str, Any]) -> set[str]:
        if "allowed_ids" not in args or args["allowed_ids"] is None:
            return self.store.all_ids()
        raw = args["allowed_ids"]
        if not isinstance(raw, list) or not all(isinstance(x, str) for x in raw):
            raise ValueError("allowed_ids must be an array of strings")
        return set(raw) & self.store.all_ids()

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise ValueError("tool arguments must be a JSON object")

        if name == "foliolamp_record_save":
            rec_id = _require_str(args, "id")
            reference = _require_str(args, "reference")
            title = _require_str(args, "title")
            content = _require_str(args, "content", allow_empty=True)
            raw_ts = args.get("recorded_at")
            if raw_ts is None or raw_ts == "":
                recorded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            elif isinstance(raw_ts, str):
                recorded_at = raw_ts
            else:
                raise ValueError("recorded_at must be a string")

            local_only_explicit = "local_only" in args and args["local_only"] is not None
            if local_only_explicit:
                if not isinstance(args["local_only"], bool):
                    raise ValueError("local_only must be a boolean")
                local_only_val = args["local_only"]
            else:
                local_only_val = False

            raw_entities = args.get("entities")
            if raw_entities is not None:
                if not isinstance(raw_entities, list) or not all(isinstance(x, str) for x in raw_entities):
                    raise ValueError("entities must be an array of strings")
            raw_links = args.get("links")

            rec = CanonicalRecord(
                id=rec_id,
                reference=reference,
                title=title,
                content=content,
                recorded_at=recorded_at,
                local_only=local_only_val,
            )
            saved, total = self.store.atomic_upsert(
                rec,
                local_only_explicit=local_only_explicit,
                reject_overwrite_local_only=self.server_host_is_cloud,
                entities=raw_entities,
                links=raw_links,
            )
            out_save: dict[str, Any] = {"status": "ok", "saved": saved}
            if not self.server_host_is_cloud:
                out_save["total_records"] = total
            return out_save

        self.store.reload_if_changed()

        if name == "foliolamp_timeline":
            if self.store.graph_store is None:
                raise ValueError("foliolamp_timeline requires a SQLite store (.sqlite)")
            raw_ent = args.get("entity")
            raw_rid = args.get("record_id")
            if raw_ent is not None and not isinstance(raw_ent, str):
                raise ValueError("entity must be a string")
            if raw_rid is not None and not isinstance(raw_rid, str):
                raise ValueError("record_id must be a string")
            if not (raw_ent and raw_ent.strip()) and not (raw_rid and raw_rid.strip()):
                raise ValueError("either entity or record_id must be non-empty")
            limit = _require_int_in_range(args, "limit", 10, 1, 20)
            host_is_cloud = self._effective_host_is_cloud(args)
            allowed = self._resolve_allowed(args)
            tl = self.store.graph_store.get_timeline(
                entity=raw_ent.strip() if raw_ent else None,
                record_id=raw_rid.strip() if raw_rid else None,
                allowed_ids=allowed,
                exclude_local_only=host_is_cloud,
                limit=limit,
            )
            # Y-1: Fill the 16,000-char context budget starting from the queried record_id
            # (if any) and then the LATEST records, then reverse back to chronological ASC order,
            # and filter edges strictly to records present in the final returned timeline.
            anchor_rid = raw_rid.strip() if (raw_rid and raw_rid.strip()) else None
            all_tl_recs = tl["records"]
            ordered_for_budget: list[CanonicalRecord] = []
            if anchor_rid:
                for r in all_tl_recs:
                    if r.id == anchor_rid:
                        ordered_for_budget.append(r)
                        break
            for r in reversed(all_tl_recs):
                if anchor_rid and r.id == anchor_rid:
                    continue
                ordered_for_budget.append(r)

            rank_index = {r.id: idx for idx, r in enumerate(all_tl_recs)}
            picked: list[tuple[int, dict[str, Any]]] = []
            budget = MAX_TOTAL_CONTEXT_CHARS
            for r in ordered_for_budget:
                if budget <= 0:
                    break
                snippet, truncated = _truncate_content(r.content, budget)
                budget -= len(snippet)
                picked.append(
                    (
                        rank_index[r.id],
                        {
                            "id": r.id,
                            "reference": r.reference,
                            "title": r.title,
                            "recorded_at": r.recorded_at,
                            "sha256": r.sha256,
                            "revision": r.revision,
                            "content": snippet,
                            "truncated": truncated,
                        },
                    )
                )
            picked.sort(key=lambda pair: pair[0])
            items = [item for _, item in picked]
            kept_ids = {item["id"] for item in items}
            filtered_edges = [
                e for e in tl["edges"] if e["src_id"] in kept_ids and e["dst_id"] in kept_ids
            ]
            return {
                "status": "ok" if items else "no_results",
                "host_is_cloud": host_is_cloud,
                "timeline": items,
                "edges": filtered_edges,
                "total_matched": tl["total_matched"],
                "truncated": tl["truncated"] or (len(items) < len(all_tl_recs)),
            }

        if name == "foliolamp_search":
            query = _require_str(args, "query")
            limit = _require_int_in_range(args, "limit", 3, 1, 10)
            allowed = self._resolve_allowed(args)
            block_local = self._effective_host_is_cloud(args) or self.store.engine.config.mode == "cloud"
            refs: list[dict[str, Any]] = []
            excluded_count = 0
            if self.store.graph_store is not None:
                fts_hits = self.store.graph_store.fts_search(
                    query,
                    allowed_ids=allowed,
                    exclude_local_only=block_local,
                    limit=limit,
                )
                if fts_hits:
                    refs = [
                        {
                            "id": rec.id,
                            "reference": rec.reference,
                            "recorded_at": rec.recorded_at,
                            "sha256": rec.sha256,
                            "local_only": rec.local_only,
                            "revision": rec.revision,
                        }
                        for rec, _ in fts_hits
                    ]
                    if not block_local:
                        excluded_count = 0
            if not refs:
                refs, excluded_count = self.store.engine.search(
                    query,
                    allowed_ids=allowed,
                    limit=limit,
                    exclude_local_only=block_local,
                )
            out_search: dict[str, Any] = {
                "status": "ok" if refs else "no_results",
                "mode": self.configured_mode,
                "references": refs,
            }
            if not block_local:
                out_search["excluded_local_only_count"] = excluded_count
            return out_search

        if name == "foliolamp_session_context":
            limit = _require_int_in_range(args, "limit", 5, 1, 20)
            host_is_cloud = self._effective_host_is_cloud(args)
            all_recs = self.store.engine.list_records(exclude_local_only=False)
            injected = []
            excluded_count = 0
            budget = MAX_TOTAL_CONTEXT_CHARS
            for r in all_recs:
                if host_is_cloud and r.local_only:
                    excluded_count += 1
                    continue
                if len(injected) < limit and budget > 0:
                    snippet, truncated = _truncate_content(r.content, budget)
                    budget -= len(snippet)
                    injected.append(
                        {
                            "id": r.id,
                            "reference": r.reference,
                            "title": r.title,
                            "recorded_at": r.recorded_at,
                            "sha256": r.sha256,
                            "revision": r.revision,
                            "content": snippet,
                            "truncated": truncated,
                        }
                    )
            out_ctx: dict[str, Any] = {
                "status": "ok",
                "host_is_cloud": host_is_cloud,
                "injected_records": injected,
            }
            if not host_is_cloud:
                out_ctx["excluded_local_only_count"] = excluded_count
            return out_ctx

        if name == "foliolamp_prepare_synthesis":
            question = _require_str(args, "question")
            limit = _require_int_in_range(args, "limit", 5, 1, 10)
            host_is_cloud = self._effective_host_is_cloud(args)
            allowed = self._resolve_allowed(args)

            eligible: list[dict[str, Any]] = []
            linked_records: list[dict[str, Any]] = []
            causal_edges: list[dict[str, str]] = []
            signals_used: list[str] = []
            excluded_count = 0
            budget = MAX_TOTAL_CONTEXT_CHARS

            if self.store.graph_store is not None:
                hybrid = self.store.graph_store.hybrid_recall(
                    question,
                    allowed_ids=allowed,
                    exclude_local_only=host_is_cloud,
                    limit=limit,
                    include_graph=True,
                    promote_graph_neighbors=False,
                )
                primary_recs = hybrid["records"]
                neighbor_recs = hybrid["linked_records"]
                raw_edges = hybrid["causal_edges"]
                signals_used = list(hybrid["signals_used"])
                if not primary_recs:
                    layer1, excluded_count = self.store.engine.search(
                        question,
                        allowed_ids=allowed,
                        limit=limit,
                        exclude_local_only=host_is_cloud,
                    )
                    primary_recs = [
                        rec for ref in layer1
                        if (rec := self.store.engine.get_record(ref["id"])) is not None
                        and not (host_is_cloud and rec.local_only)
                    ]
                    if primary_recs:
                        signals_used = ["layer1_fallback"]
                        neighbor_recs, raw_edges = self.store.graph_store.get_linked_neighbors(
                            [r.id for r in primary_recs],
                            allowed_ids=allowed,
                            exclude_local_only=host_is_cloud,
                            limit=min(limit, 5),
                        )
                        if neighbor_recs or raw_edges:
                            signals_used.append("graph")

                for rec in primary_recs:
                    if host_is_cloud and rec.local_only:
                        continue
                    if len(eligible) < limit and budget > 0:
                        snippet, truncated = _truncate_content(rec.content, budget)
                        budget -= len(snippet)
                        eligible.append(
                            {
                                "id": rec.id,
                                "reference": rec.reference,
                                "title": rec.title,
                                "recorded_at": rec.recorded_at,
                                "sha256": rec.sha256,
                                "revision": rec.revision,
                                "content": snippet,
                                "truncated": truncated,
                            }
                        )
                for rec in neighbor_recs:
                    if host_is_cloud and rec.local_only:
                        continue
                    if budget <= 0:
                        break
                    snippet, truncated = _truncate_content(rec.content, budget)
                    budget -= len(snippet)
                    linked_records.append(
                        {
                            "id": rec.id,
                            "reference": rec.reference,
                            "title": rec.title,
                            "recorded_at": rec.recorded_at,
                            "sha256": rec.sha256,
                            "revision": rec.revision,
                            "content": snippet,
                            "truncated": truncated,
                        }
                    )
                visible_ids = {r["id"] for r in eligible} | {r["id"] for r in linked_records}
                causal_edges = [
                    e for e in raw_edges if e["src_id"] in visible_ids and e["dst_id"] in visible_ids
                ]
            else:
                layer1, excluded_count = self.store.engine.search(
                    question,
                    allowed_ids=allowed,
                    limit=limit,
                    exclude_local_only=host_is_cloud,
                )
                if layer1:
                    signals_used = ["layer1"]
                for ref in layer1:
                    rec = self.store.engine.get_record(ref["id"])
                    if rec is None or (host_is_cloud and rec.local_only):
                        continue
                    if len(eligible) < limit and budget > 0:
                        snippet, truncated = _truncate_content(rec.content, budget)
                        budget -= len(snippet)
                        eligible.append(
                            {
                                "id": rec.id,
                                "reference": rec.reference,
                                "title": rec.title,
                                "recorded_at": rec.recorded_at,
                                "sha256": rec.sha256,
                                "revision": rec.revision,
                                "content": snippet,
                                "truncated": truncated,
                            }
                        )

            out_prep: dict[str, Any] = {
                "status": "ok" if eligible else "no_results",
                "execution_mode": "host_subscription_handoff",
                "host_is_cloud": host_is_cloud,
                "question": question,
                "grounding_instruction": (
                    "Answer strictly from canonical_records (and linked_records if present) below. "
                    "Preserve exact recorded_at dates, numbers, and reference paths. Do not invent facts."
                ),
                "canonical_records": eligible,
                "linked_records": linked_records,
                "causal_edges": causal_edges,
                "recall_signals": signals_used,
            }
            if not host_is_cloud:
                out_prep["excluded_local_only_count"] = excluded_count
            return out_prep

        if name == "foliolamp_query":
            question = _require_str(args, "question")
            limit = _require_int_in_range(args, "limit", 3, 1, 10)
            host_is_cloud = self._effective_host_is_cloud(args)
            allowed = self._resolve_allowed(args)
            if self.store.engine.config.mode == "none":
                handoff = self._call_tool(
                    "foliolamp_prepare_synthesis",
                    {
                        "question": question,
                        "limit": limit,
                        "host_is_cloud": host_is_cloud,
                        "allowed_ids": sorted(allowed),
                    },
                )
                handoff["layer1_references"] = [
                    {
                        "id": r["id"],
                        "reference": r["reference"],
                        "recorded_at": r["recorded_at"],
                        "sha256": r["sha256"],
                        "revision": r["revision"],
                    }
                    for r in handoff["canonical_records"]
                ]
                return handoff
            return self.store.engine.query(
                question,
                allowed_ids=allowed,
                limit=limit,
                exclude_local_only=host_is_cloud or self.store.engine.config.mode == "cloud",
                graph_store=self.store.graph_store,
            )

        raise KeyError(f"unknown tool: {name}")

    def handle_message(self, msg: Any) -> dict[str, Any] | None:
        if not isinstance(msg, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: message must be an object"},
            }
        raw_id = msg.get("id")
        safe_id = raw_id if (isinstance(raw_id, (str, int)) and not isinstance(raw_id, bool) and not _contains_surrogate(raw_id)) else None

        if _contains_surrogate(msg):
            return {
                "jsonrpc": "2.0",
                "id": safe_id,
                "error": {"code": -32600, "message": "Invalid Request: unpaired Unicode surrogate"},
            }
        if msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return {
                "jsonrpc": "2.0",
                "id": safe_id,
                "error": {"code": -32600, "message": "Invalid Request"},
            }

        method = msg["method"]
        req_id = msg.get("id")
        params = msg.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, dict):
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": safe_id,
                "error": {"code": -32602, "message": "Invalid params: expected object"},
            }

        if req_id is None:
            return None

        if method == "initialize":
            self._initialized = True
            return {
                "jsonrpc": "2.0",
                "id": safe_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": safe_id, "result": {}}

        if not self._initialized:
            return {
                "jsonrpc": "2.0",
                "id": safe_id,
                "error": {"code": -32002, "message": "Server not initialized"},
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": safe_id, "result": {"tools": TOOLS_SCHEMA}}

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or tool_name not in _TOOL_NAMES:
                return {
                    "jsonrpc": "2.0",
                    "id": safe_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {tool_name!r}"},
                }
            tool_args = params.get("arguments", {})
            if not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": safe_id,
                    "error": {"code": -32602, "message": "Invalid params: arguments must be object"},
                }
            try:
                self._check_rate_limit()
                out = self._call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": safe_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": safe_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": json.dumps({"error": str(exc)}, ensure_ascii=False)}
                        ],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": safe_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    @staticmethod
    def _write_json_line(payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8", errors="replace")
        sys.stdout.buffer.write(encoded)
        sys.stdout.buffer.flush()

    def serve_stdio(self) -> None:
        buf = sys.stdin.buffer
        while True:
            raw = buf.readline(MAX_JSONRPC_LINE_BYTES + 1)
            if not raw:
                break
            if len(raw) > MAX_JSONRPC_LINE_BYTES and not raw.endswith(b"\n"):
                while True:
                    chunk = buf.readline(65536)
                    if not chunk or chunk.endswith(b"\n"):
                        break
                self._write_json_line(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "Request line exceeds size limit"},
                    }
                )
                continue
            try:
                line = raw.decode("utf-8").strip()
            except UnicodeDecodeError:
                self._write_json_line(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error: invalid UTF-8"},
                    }
                )
                continue
            if not line:
                continue
            try:
                def _bounded_int(s: str) -> int:
                    if len(s) > 1000:
                        raise ValueError("integer literal exceeds digit limit")
                    return int(s)
                msg = json.loads(line, parse_int=_bounded_int)
            except (json.JSONDecodeError, ValueError, RecursionError):
                self._write_json_line(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Parse error"},
                    }
                )
                continue
            try:
                reply = self.handle_message(msg)
            except Exception:
                reply = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32603, "message": "Internal error"},
                }
            if reply is not None:
                self._write_json_line(reply)


def main() -> None:
    parser = argparse.ArgumentParser(description="FolioLamp Unified MCP Server (stdio)")
    parser.add_argument(
        "--store",
        type=Path,
        default=_default_store_path(),
        help="Path to canonical SQLite store (defaults to ~/.local/share/foliolamp/store.sqlite)",
    )
    args = parser.parse_args()
    cfg, mode_label, host_is_cloud = _load_config_from_env()
    engine = UnifiedFolioLamp(cfg)
    store = PersistentUnifiedStore(engine, args.store)
    rate_limit = int(os.environ.get("FOLIOLAMP_RATE_LIMIT_PER_SEC", "100"))
    server = FolioLampMCPServer(
        store,
        mode_label,
        server_host_is_cloud=host_is_cloud,
        rate_limit_per_sec=rate_limit,
    )
    server.serve_stdio()


if __name__ == "__main__":
    main()
