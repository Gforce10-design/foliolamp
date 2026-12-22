"""SQLite + Entity/Causal Event Graph store for FolioLamp Unified (Phase 2A r2).

Zero external dependencies (Python stdlib `sqlite3` only).
- Single-file SQLite store (0o600, WAL, fcntl.flock O_NOFOLLOW, symlink rejection)
- Stores canonical records, extracted/explicit entities, and typed causal/temporal edges
  (`caused_by`, `supersedes`, `follows`, `related_to`)
- Enforces `local_only = 0` inside SQL queries whenever `exclude_local_only=True`
- Atomic all-or-nothing legacy JSON migration with fail-closed `local_only` rules
  matching commit d8cf8113 (missing/non-bool local_only or missing sha256 -> local_only=True;
  duplicate IDs or sha256 mismatch -> abort with zero partial rows written)
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator

try:
    from .unified_foliolamp import CanonicalRecord, parse_recorded_at_epoch
except ImportError:
    from unified_foliolamp import CanonicalRecord, parse_recorded_at_epoch  # type: ignore[no-redef]


SCHEMA_VERSION = 1
ALLOWED_RELATIONS = frozenset({"caused_by", "supersedes", "follows", "related_to"})

# Match work IDs even when Korean particles are attached (e.g. "WL-000638을", "WL-000638에서").
# Z-1: R-XXXXXX requires uppercase 'R-' + 6 uppercase alphanumerics (supports letter-only IDs like R-XSMKCY while filtering 'r-values').
_WORK_ID_CI_RE = re.compile(r"(?<![0-9A-Za-z])(WL-\d{3,}|PR\s*#\d+)(?![0-9A-Za-z])", re.IGNORECASE)
_WORK_RID_RE = re.compile(r"(?<![0-9A-Za-z])(R-[A-Z0-9]{6})(?![0-9A-Za-z])")
# Hashtags must start with a letter/Hangul (prevents "#2에서" from "PR #2에서")
_HASHTAG_RE = re.compile(r"(?<![0-9A-Za-z가-힣_])#([A-Za-z가-힣][0-9A-Za-z가-힣_-]{1,39})")
_KO_TAG_SUFFIXES = ("에서", "으로", "까지", "부터", "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만")


def normalize_entity(raw: str) -> str:
    """Normalize entity names so 'PR #2' == 'PR#2' and 'wl-000638' == 'WL-000638'."""
    val = raw.strip()
    if not val:
        return ""
    if _WORK_ID_CI_RE.fullmatch(val) or _WORK_RID_RE.fullmatch(val):
        return re.sub(r"\s+", "", val).upper()
    return val


def _strip_ko_tag_suffix(tag: str) -> str:
    if any("\uac00" <= ch <= "\ud7a3" for ch in tag) and len(tag) >= 3:
        for suf in _KO_TAG_SUFFIXES:
            if tag.endswith(suf) and len(tag) - len(suf) >= 2:
                return tag[: -len(suf)]
    return tag


def extract_rule_entities(
    title: str,
    content: str,
    explicit: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Extract normalized (entity, kind) pairs using zero-model deterministic rules."""
    found: dict[str, str] = {}
    blob = f"{title}\n{content}"
    for m in _WORK_ID_CI_RE.findall(blob):
        norm = re.sub(r"\s+", "", m).upper()
        found[norm] = "work_id"
    for m in _WORK_RID_RE.findall(blob):
        found[m] = "work_id"
    for tag in _HASHTAG_RE.findall(blob):
        raw_tag = tag.strip().lower()
        if raw_tag and raw_tag not in found:
            found[raw_tag] = "tag"
        stripped = _strip_ko_tag_suffix(raw_tag)
        if stripped and stripped not in found:
            found[stripped] = "tag"
    if explicit:
        for raw in explicit:
            if not isinstance(raw, str):
                continue
            norm = normalize_entity(raw)
            if not norm or len(norm) > 80:
                continue
            found[norm] = "explicit"
    return sorted(found.items())


def validate_links(links: list[dict[str, Any]] | None) -> list[tuple[str, str]]:
    """Validate optional causal/temporal edge specs: [{target_id, relation}]."""
    if not links:
        return []
    if not isinstance(links, list):
        raise ValueError("links must be a list of objects")
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in links:
        if not isinstance(item, dict):
            raise ValueError("each link must be an object")
        dst = item.get("target_id")
        rel = item.get("relation")
        if not isinstance(dst, str) or not dst.strip():
            raise ValueError("link target_id must be a non-empty string")
        if not isinstance(rel, str) or rel not in ALLOWED_RELATIONS:
            raise ValueError(f"link relation must be one of {sorted(ALLOWED_RELATIONS)}")
        pair = (dst.strip(), rel)
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out


def parse_legacy_json_records(raw: Any) -> list[CanonicalRecord]:
    """Validate and parse legacy JSON store payload with d8cf8113 fail-closed rules.

    - Missing/non-bool `local_only` or missing/empty `sha256` -> `local_only=True`.
    - Duplicate IDs or mismatched `sha256` -> raise ValueError without leaking IDs.
    """
    if not isinstance(raw, dict):
        raise ValueError("store integrity verification failed")
    items = raw.get("records", [])
    if not isinstance(items, list):
        raise ValueError("store integrity verification failed")

    loaded: list[CanonicalRecord] = []
    seen_ids: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("store integrity verification failed")
        raw_local = item.get("local_only")
        stored_sha = item.get("sha256")
        has_sha = isinstance(stored_sha, str) and bool(stored_sha.strip())
        if not isinstance(raw_local, bool) or not has_sha:
            effective_local_only = True
        else:
            effective_local_only = raw_local
        try:
            rec = CanonicalRecord(
                id=str(item["id"]),
                reference=str(item["reference"]),
                title=str(item["title"]),
                content=str(item["content"]),
                recorded_at=str(item["recorded_at"]),
                local_only=effective_local_only,
                revision=int(item.get("revision", 1)),
            )
        except Exception:
            raise ValueError("store integrity verification failed") from None

        if rec.id in seen_ids:
            raise ValueError("store integrity verification failed")
        if has_sha and stored_sha != rec.sha256:
            raise ValueError("store integrity verification failed")
        seen_ids.add(rec.id)
        loaded.append(rec)
    return loaded


class SQLiteGraphStore:
    """Single-file SQLite + Entity/Causal Graph store (0o600, symlink-safe, flock-serialized)."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.migrated_from_legacy = False
        self._reject_symlink(self.db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._maybe_migrate_legacy_json()

    @staticmethod
    def _reject_symlink(path: Path) -> None:
        if path.is_symlink():
            raise ValueError("symlink store path is not allowed")

    @contextmanager
    def _write_lock(self) -> Iterator[None]:
        self._reject_symlink(self.db_path)
        lp = self.db_path.with_name(self.db_path.name + ".lock")
        self._reject_symlink(lp)
        fd = os.open(str(lp), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _connect(self) -> sqlite3.Connection:
        self._reject_symlink(self.db_path)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(self.db_path) + suffix)
            if sidecar.is_symlink():
                raise ValueError("symlink store sidecar is not allowed")
        con = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout = 5000")
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def _ensure_permissions(self) -> None:
        for p in (
            self.db_path,
            Path(str(self.db_path) + "-wal"),
            Path(str(self.db_path) + "-shm"),
        ):
            if p.exists() and not p.is_symlink():
                try:
                    os.chmod(p, 0o600)
                except OSError:
                    pass

    def _init_schema(self) -> None:
        with self._write_lock():
            if not self.db_path.exists():
                fd = os.open(str(self.db_path), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                os.fchmod(fd, 0o600)
                os.close(fd)
            con = self._connect()
            try:
                con.execute("PRAGMA journal_mode = WAL")
                con.execute("PRAGMA synchronous = FULL")
                uv = con.execute("PRAGMA user_version").fetchone()[0]
                if uv == 0:
                    con.executescript(
                        f"""
                        BEGIN IMMEDIATE;
                        CREATE TABLE IF NOT EXISTS records (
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
                        CREATE TABLE IF NOT EXISTS entities (
                            record_id TEXT NOT NULL,
                            entity TEXT NOT NULL,
                            kind TEXT NOT NULL,
                            PRIMARY KEY (record_id, entity),
                            FOREIGN KEY (record_id) REFERENCES records(id) ON DELETE CASCADE
                        );
                        CREATE INDEX IF NOT EXISTS idx_entities_entity ON entities(entity);
                        CREATE TABLE IF NOT EXISTS edges (
                            src_id TEXT NOT NULL,
                            dst_id TEXT NOT NULL,
                            relation TEXT NOT NULL,
                            PRIMARY KEY (src_id, dst_id, relation),
                            FOREIGN KEY (src_id) REFERENCES records(id) ON DELETE CASCADE
                        );
                        CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id);
                        CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id);
                        PRAGMA user_version = {SCHEMA_VERSION};
                        COMMIT;
                        """
                    )
                elif uv != SCHEMA_VERSION:
                    raise ValueError("unsupported store schema version")
            finally:
                con.close()
            self._ensure_permissions()

    def _maybe_migrate_legacy_json(self) -> None:
        """Atomically migrate sibling legacy .json into an empty SQLite DB (all-or-nothing)."""
        legacy = self.db_path.with_suffix(".json")
        if not legacy.is_file() or legacy.is_symlink():
            return
        with self._write_lock():
            con = self._connect()
            try:
                cnt = con.execute("SELECT COUNT(*) FROM records").fetchone()[0]
                if cnt > 0:
                    return
                raw = json.loads(legacy.read_text(encoding="utf-8"))
                # Validate ALL records before touching the database (X-1 & X-2).
                records = parse_legacy_json_records(raw)
                if not records:
                    return
                con.execute("BEGIN IMMEDIATE")
                for rec in records:
                    epoch = parse_recorded_at_epoch(rec.recorded_at)
                    con.execute(
                        """
                        INSERT INTO records (id, reference, title, content, recorded_at, recorded_at_epoch, local_only, revision, sha256)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            rec.id,
                            rec.reference,
                            rec.title,
                            rec.content,
                            rec.recorded_at,
                            epoch,
                            1 if rec.local_only else 0,
                            rec.revision,
                            rec.sha256,
                        ),
                    )
                    ent_pairs = extract_rule_entities(rec.title, rec.content, None)
                    if ent_pairs:
                        con.executemany(
                            "INSERT INTO entities (record_id, entity, kind) VALUES (?, ?, ?)",
                            [(rec.id, ent, kind) for ent, kind in ent_pairs],
                        )
                con.execute("COMMIT")
                self.migrated_from_legacy = True
            except Exception:
                if con.in_transaction:
                    con.execute("ROLLBACK")
                raise
            finally:
                con.close()
            self._ensure_permissions()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> CanonicalRecord:
        rec = CanonicalRecord(
            id=row["id"],
            reference=row["reference"],
            title=row["title"],
            content=row["content"],
            recorded_at=row["recorded_at"],
            local_only=bool(row["local_only"]),
            revision=int(row["revision"]),
        )
        if row["sha256"] != rec.sha256:
            raise ValueError("store integrity verification failed")
        return rec

    def upsert(
        self,
        record: CanonicalRecord,
        *,
        local_only_explicit: bool,
        reject_overwrite_local_only: bool = False,
        entities: list[str] | None = None,
        links: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, Any], int]:
        validated_links = validate_links(links)
        with self._write_lock():
            return self._upsert_locked(
                record,
                local_only_explicit=local_only_explicit,
                reject_overwrite_local_only=reject_overwrite_local_only,
                entities=entities,
                validated_links=validated_links,
                replace_links=(links is not None),
            )

    def _upsert_locked(
        self,
        record: CanonicalRecord,
        *,
        local_only_explicit: bool,
        reject_overwrite_local_only: bool,
        entities: list[str] | None,
        validated_links: list[tuple[str, str]],
        replace_links: bool,
    ) -> tuple[dict[str, Any], int]:
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT * FROM records WHERE id = ?", (record.id,)).fetchone()
            prev = self._row_to_record(row) if row is not None else None
            if reject_overwrite_local_only and prev is not None and prev.local_only:
                con.execute("ROLLBACK")
                raise PermissionError("write rejected by privacy policy")

            effective_local_only = (
                prev.local_only if (not local_only_explicit and prev is not None) else record.local_only
            )
            next_rev = prev.revision if prev is not None else record.revision
            candidate = CanonicalRecord(
                id=record.id,
                reference=record.reference,
                title=record.title,
                content=record.content,
                recorded_at=record.recorded_at,
                local_only=effective_local_only,
                revision=next_rev,
            )
            changed = prev is None or prev.sha256 != candidate.sha256
            if changed and prev is not None:
                candidate = CanonicalRecord(
                    id=candidate.id,
                    reference=candidate.reference,
                    title=candidate.title,
                    content=candidate.content,
                    recorded_at=candidate.recorded_at,
                    local_only=candidate.local_only,
                    revision=prev.revision + 1,
                )

            epoch = parse_recorded_at_epoch(candidate.recorded_at)
            con.execute(
                """
                INSERT INTO records (id, reference, title, content, recorded_at, recorded_at_epoch, local_only, revision, sha256)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    reference=excluded.reference,
                    title=excluded.title,
                    content=excluded.content,
                    recorded_at=excluded.recorded_at,
                    recorded_at_epoch=excluded.recorded_at_epoch,
                    local_only=excluded.local_only,
                    revision=excluded.revision,
                    sha256=excluded.sha256
                """,
                (
                    candidate.id,
                    candidate.reference,
                    candidate.title,
                    candidate.content,
                    candidate.recorded_at,
                    epoch,
                    1 if candidate.local_only else 0,
                    candidate.revision,
                    candidate.sha256,
                ),
            )

            # X-5: Preserve previously saved explicit entities when `entities` is omitted (None).
            effective_explicit = entities
            if effective_explicit is None and prev is not None:
                prev_explicit_rows = con.execute(
                    "SELECT entity FROM entities WHERE record_id = ? AND kind = 'explicit'",
                    (candidate.id,),
                ).fetchall()
                effective_explicit = [r["entity"] for r in prev_explicit_rows]

            ent_pairs = extract_rule_entities(candidate.title, candidate.content, effective_explicit)
            con.execute("DELETE FROM entities WHERE record_id = ?", (candidate.id,))
            if ent_pairs:
                con.executemany(
                    "INSERT INTO entities (record_id, entity, kind) VALUES (?, ?, ?)",
                    [(candidate.id, ent, kind) for ent, kind in ent_pairs],
                )

            if replace_links:
                con.execute("DELETE FROM edges WHERE src_id = ?", (candidate.id,))
                for dst_id, rel in validated_links:
                    if dst_id != candidate.id:
                        con.execute(
                            "INSERT OR IGNORE INTO edges (src_id, dst_id, relation) VALUES (?, ?, ?)",
                            (candidate.id, dst_id, rel),
                        )

            total = con.execute("SELECT COUNT(*) FROM records").fetchone()[0]
            con.execute("COMMIT")
            self._ensure_permissions()
            return (
                {
                    "id": candidate.id,
                    "reference": candidate.reference,
                    "sha256": candidate.sha256,
                    "local_only": candidate.local_only,
                    "revision": candidate.revision,
                    "updated": changed,
                    "entities": [e for e, _ in ent_pairs],
                    "links_count": len(validated_links),
                },
                int(total),
            )
        except Exception:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    def load_all_records(self) -> list[CanonicalRecord]:
        con = self._connect()
        try:
            rows = con.execute("SELECT * FROM records ORDER BY recorded_at_epoch DESC, id DESC").fetchall()
            return [self._row_to_record(r) for r in rows]
        finally:
            con.close()

    def get_timeline(
        self,
        *,
        entity: str | None = None,
        record_id: str | None = None,
        allowed_ids: set[str] | None = None,
        exclude_local_only: bool = True,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Return the most recent `limit` matching records sorted chronologically (ASC),
        plus `total_matched` and `truncated` so latest decisions are never silently dropped."""
        if not entity and not record_id:
            raise ValueError("either entity or record_id is required")
        con = self._connect()
        try:
            privacy_clause = "AND r.local_only = 0" if exclude_local_only else ""
            matched_ids: set[str] = set()
            edges_out: list[dict[str, str]] = []

            if entity:
                norm_ent = normalize_entity(entity)
                rows = con.execute(
                    f"""
                    SELECT DISTINCT r.id
                    FROM records r
                    JOIN entities e ON e.record_id = r.id
                    WHERE LOWER(e.entity) = LOWER(?) {privacy_clause}
                    """,
                    (norm_ent,),
                ).fetchall()
                matched_ids.update(r["id"] for r in rows)

            if record_id:
                seed_row = con.execute(
                    f"SELECT r.id FROM records r WHERE r.id = ? {privacy_clause}",
                    (record_id,),
                ).fetchone()
                if seed_row is not None:
                    matched_ids.add(seed_row["id"])
                    edge_rows = con.execute(
                        f"""
                        SELECT e.src_id, e.dst_id, e.relation
                        FROM edges e
                        JOIN records r_src ON r_src.id = e.src_id
                        JOIN records r_dst ON r_dst.id = e.dst_id
                        WHERE (e.src_id = ? OR e.dst_id = ?)
                          {"AND r_src.local_only = 0 AND r_dst.local_only = 0" if exclude_local_only else ""}
                        ORDER BY e.src_id, e.relation, e.dst_id
                        """,
                        (record_id, record_id),
                    ).fetchall()
                    for er in edge_rows:
                        matched_ids.add(er["src_id"])
                        matched_ids.add(er["dst_id"])
                        edges_out.append(
                            {
                                "src_id": er["src_id"],
                                "dst_id": er["dst_id"],
                                "relation": er["relation"],
                            }
                        )

            if allowed_ids is not None:
                matched_ids &= allowed_ids
                edges_out = [
                    e for e in edges_out if e["src_id"] in matched_ids and e["dst_id"] in matched_ids
                ]

            total_matched = len(matched_ids)
            if not matched_ids:
                return {"records": [], "edges": [], "total_matched": 0, "truncated": False}

            # X-4 & Y-1: Always include the queried `record_id` (if matched), then fill remaining
            # slots with the LATEST matched records, and return them in chronological ASC order.
            anchor_id = record_id if (record_id and record_id in matched_ids) else None
            if anchor_id is not None:
                others = sorted(matched_ids - {anchor_id})
                selected_ids = {anchor_id}
                if others and limit > 1:
                    ph_o = ",".join("?" for _ in others)
                    other_rows = con.execute(
                        f"""
                        SELECT id FROM records
                        WHERE id IN ({ph_o})
                          {"AND local_only = 0" if exclude_local_only else ""}
                        ORDER BY recorded_at_epoch DESC, id DESC
                        LIMIT ?
                        """,
                        [*others, limit - 1],
                    ).fetchall()
                    selected_ids.update(r["id"] for r in other_rows)
                ph_sel = ",".join("?" for _ in selected_ids)
                rec_rows = con.execute(
                    f"""
                    SELECT * FROM records
                    WHERE id IN ({ph_sel})
                      {"AND local_only = 0" if exclude_local_only else ""}
                    ORDER BY recorded_at_epoch ASC, id ASC
                    """,
                    sorted(selected_ids),
                ).fetchall()
            else:
                placeholders = ",".join("?" for _ in matched_ids)
                rec_rows = con.execute(
                    f"""
                    SELECT * FROM (
                        SELECT * FROM records
                        WHERE id IN ({placeholders})
                          {"AND local_only = 0" if exclude_local_only else ""}
                        ORDER BY recorded_at_epoch DESC, id DESC
                        LIMIT ?
                    )
                    ORDER BY recorded_at_epoch ASC, id ASC
                    """,
                    [*sorted(matched_ids), limit],
                ).fetchall()
            records = [self._row_to_record(r) for r in rec_rows]
            kept_ids = {r.id for r in records}

            if entity and len(kept_ids) >= 2:
                ph2 = ",".join("?" for _ in kept_ids)
                ent_edges = con.execute(
                    f"""
                    SELECT src_id, dst_id, relation
                    FROM edges
                    WHERE src_id IN ({ph2}) AND dst_id IN ({ph2})
                    ORDER BY src_id, relation, dst_id
                    """,
                    [*sorted(kept_ids), *sorted(kept_ids)],
                ).fetchall()
                seen_e = {(e["src_id"], e["dst_id"], e["relation"]) for e in edges_out}
                for er in ent_edges:
                    key = (er["src_id"], er["dst_id"], er["relation"])
                    if key not in seen_e:
                        seen_e.add(key)
                        edges_out.append(
                            {"src_id": er["src_id"], "dst_id": er["dst_id"], "relation": er["relation"]}
                        )
            else:
                edges_out = [
                    e for e in edges_out if e["src_id"] in kept_ids and e["dst_id"] in kept_ids
                ]

            return {
                "records": records,
                "edges": edges_out,
                "total_matched": total_matched,
                "truncated": total_matched > len(records),
            }
        finally:
            con.close()

    def get_linked_neighbors(
        self,
        seed_ids: list[str],
        *,
        allowed_ids: set[str],
        exclude_local_only: bool = True,
        limit: int = 5,
    ) -> tuple[list[CanonicalRecord], list[dict[str, str]]]:
        """Return 1-hop causal/temporal neighbor records for a set of search hits."""
        if not seed_ids or not allowed_ids or limit <= 0:
            return [], []
        con = self._connect()
        try:
            ph = ",".join("?" for _ in seed_ids)
            edge_rows = con.execute(
                f"""
                SELECT e.src_id, e.dst_id, e.relation
                FROM edges e
                JOIN records r_src ON r_src.id = e.src_id
                JOIN records r_dst ON r_dst.id = e.dst_id
                WHERE (e.src_id IN ({ph}) OR e.dst_id IN ({ph}))
                  {"AND r_src.local_only = 0 AND r_dst.local_only = 0" if exclude_local_only else ""}
                ORDER BY e.src_id, e.relation, e.dst_id
                """,
                [*seed_ids, *seed_ids],
            ).fetchall()
            seed_set = set(seed_ids)
            neighbor_ids: set[str] = set()
            edges: list[dict[str, str]] = []
            for er in edge_rows:
                s, d, rel = er["src_id"], er["dst_id"], er["relation"]
                if s in allowed_ids and d in allowed_ids:
                    edges.append({"src_id": s, "dst_id": d, "relation": rel})
                    if s not in seed_set:
                        neighbor_ids.add(s)
                    if d not in seed_set:
                        neighbor_ids.add(d)
            if not neighbor_ids:
                return [], edges
            ph_n = ",".join("?" for _ in neighbor_ids)
            rows = con.execute(
                f"""
                SELECT * FROM (
                    SELECT * FROM records
                    WHERE id IN ({ph_n})
                      {"AND local_only = 0" if exclude_local_only else ""}
                    ORDER BY recorded_at_epoch DESC, id DESC
                    LIMIT ?
                )
                ORDER BY recorded_at_epoch ASC, id ASC
                """,
                [*sorted(neighbor_ids), limit],
            ).fetchall()
            recs = [self._row_to_record(r) for r in rows]
            valid_nodes = seed_set | {r.id for r in recs}
            edges = [e for e in edges if e["src_id"] in valid_nodes and e["dst_id"] in valid_nodes]
            return recs, edges
        finally:
            con.close()
