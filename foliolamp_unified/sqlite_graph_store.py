"""SQLite + FTS5 + Local Vector + Entity/Causal Event Graph store for FolioLamp Unified.

Zero external dependencies (Python stdlib `sqlite3` + `struct` only).
- Single-file SQLite store (0o600, WAL, fcntl.flock O_NOFOLLOW, symlink rejection)
- Schema v2 (atomic migration from v1):
  * `records`, `entities`, `edges` (typed causal/temporal links)
  * `records_fts` (FTS5 virtual table with unicode61 + CJK bigrams + entity text)
  * `embeddings` (persisted float32 vectors keyed by record_id + model_id + sha256)
- 3-signal Reciprocal Rank Fusion (RRF): FTS5 + local SQLite vector cosine + 1-hop graph
- Enforces `local_only = 0` inside SQL queries whenever `exclude_local_only=True`
- Atomic all-or-nothing legacy JSON migration with fail-closed `local_only` rules
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
from typing import Any, Iterator
import unicodedata

try:
    from .unified_foliolamp import (
        CanonicalRecord,
        _cosine,
        _extract_sentence_keywords,
        parse_recorded_at_epoch,
    )
except ImportError:
    from unified_foliolamp import (  # type: ignore[no-redef]
        CanonicalRecord,
        _cosine,
        _extract_sentence_keywords,
        parse_recorded_at_epoch,
    )


SCHEMA_VERSION = 2
RRF_K = 60
ALLOWED_RELATIONS = frozenset({"caused_by", "supersedes", "follows", "related_to"})

# Match work IDs even when Korean particles are attached (e.g. "WL-000101을", "WL-000101에서").
# R-XXXXXX requires uppercase 'R-' + 6 uppercase alphanumerics (supports letter-only IDs like R-SAMPLE while filtering 'r-values').
_WORK_ID_CI_RE = re.compile(r"(?<![0-9A-Za-z])(WL-\d{3,}|PR\s*#\d+)(?![0-9A-Za-z])", re.IGNORECASE)
_WORK_RID_RE = re.compile(r"(?<![0-9A-Za-z])(R-[A-Z0-9]{6})(?![0-9A-Za-z])")
# Hashtags must start with a letter/Hangul (prevents numeric fragments from "PR #2에서")
_HASHTAG_RE = re.compile(r"(?<![0-9A-Za-z가-힣_])#([A-Za-z가-힣][0-9A-Za-z가-힣_-]{1,39})")
_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣_]+")

# Longest-first Korean particles including compound forms (e.g. #검수에서도 -> 검수).
_KO_TAG_SUFFIXES = (
    "에서도", "으로도", "에서는", "으로는", "까지는", "부터는", "까지도", "부터도",
    "에게서", "한테서", "에만", "로만", "에는", "로는", "과는", "와는", "이나", "라도",
    "에서", "으로", "까지", "부터", "에게", "한테", "처럼", "보다",
    "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만",
)


def _has_cjk_or_hangul(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if (
            0xAC00 <= code <= 0xD7A3  # Hangul Syllables
            or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
            or 0x3040 <= code <= 0x30FF  # Hiragana / Katakana
        ):
            return True
    return False


def _cjk_bigrams(token: str) -> list[str]:
    """Generate overlapping 2-character bigrams for CJK/Hangul tokens of length >= 3."""
    if len(token) < 3 or not _has_cjk_or_hangul(token):
        return []
    return [token[i : i + 2] for i in range(len(token) - 1)]


def _tag_variants(raw_tag: str) -> list[str]:
    """Return raw tag plus up to 2 progressive Korean particle-stripped variants."""
    variants = [raw_tag]
    cur = raw_tag
    for _ in range(2):
        if not any("\uac00" <= ch <= "\ud7a3" for ch in cur) or len(cur) < 3:
            break
        stripped = None
        for suf in _KO_TAG_SUFFIXES:
            if cur.endswith(suf) and len(cur) - len(suf) >= 2:
                stripped = cur[: -len(suf)]
                break
        if not stripped or stripped == cur:
            break
        if stripped not in variants:
            variants.append(stripped)
        cur = stripped
    return variants


def normalize_entity(raw: str) -> str:
    """Normalize entity names so 'PR #2' == 'PR#2' and 'wl-000101' == 'WL-000101'."""
    val = raw.strip()
    if not val:
        return ""
    if _WORK_ID_CI_RE.fullmatch(val) or _WORK_RID_RE.fullmatch(val):
        return re.sub(r"\s+", "", val).upper()
    return val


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
        if not raw_tag:
            continue
        for variant in _tag_variants(raw_tag):
            if variant and variant not in found:
                found[variant] = "tag"
    if explicit:
        for raw in explicit:
            if not isinstance(raw, str):
                continue
            norm = normalize_entity(raw)
            if not norm or len(norm) > 80:
                continue
            found[norm] = "explicit"
    return sorted(found.items())


def _build_fts_text(text: str) -> str:
    """Build FTS5-indexable text containing normalized tokens, Korean stems, and CJK bigrams."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text)
    out: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)

    # Preserve normalized work IDs (e.g. WL-000101, R-SAMPLE, PR#2) as single tokens.
    for m in _WORK_ID_CI_RE.findall(norm):
        _add(re.sub(r"\s+", "", m).lower())
    for m in _WORK_RID_RE.findall(norm):
        _add(m.lower())

    for raw_tok in _TOKEN_RE.findall(norm):
        low = raw_tok.lower()
        _add(low)
        for variant in _tag_variants(low)[1:]:
            _add(variant)
        for bg in _cjk_bigrams(low):
            _add(bg)
    return " ".join(out)


def _fts_quote(term: str) -> str:
    """Safely quote a single literal term for SQLite FTS5 MATCH."""
    cleaned = term.replace("\x00", "").strip()
    return '"' + cleaned.replace('"', '""') + '"'


def _fts_term_expr(term: str) -> str:
    """Build an FTS5 clause for one query term (supports CJK compound-word bigram matching)."""
    q_exact = _fts_quote(term)
    bgs = _cjk_bigrams(term)
    if bgs:
        bg_expr = " AND ".join(_fts_quote(bg) for bg in bgs)
        return f"({q_exact} OR ({bg_expr}))"
    return q_exact


_STRICT_DROP_STOPWORDS = frozenset({
    "언제", "어디", "어디서", "어디에", "무엇", "뭐", "어떻게", "왜", "누가", "누구",
    "어느", "얼마", "얼마나", "몇", "있어", "있나요", "있습니까", "없어", "했어", "했나요",
    "됐어", "됐나요", "인가요", "인지", "알려줘", "알려주세요", "보여줘", "찾아줘",
    "해줘", "해주세요", "대해", "관련", "대한", "에서", "으로", "까지", "부터", "하고",
    "그리고", "또는", "a", "an", "the", "is", "are", "was", "were", "did", "do", "does",
    "what", "when", "where", "why", "who", "how", "which", "in", "on", "at", "to", "for",
    "of", "by", "with", "about", "from", "and", "or",
})


def _extract_fts_query_terms(query: str) -> tuple[list[str], list[str], set[str]]:
    """Return (strict_terms, content_terms, work_ids) for FTS5 querying.

    - `strict_terms` keeps numbers/dates/qualifiers (e.g. '3차', '83건', '12월', '3일') so
      numbered/dated queries match the exact record first.
    - `content_terms` excludes bare numbers/dates and generic stopwords so unrelated
      date-only questions (e.g. '12월 21일 회의실 예약했어?') never produce false positives.
    """
    norm = unicodedata.normalize("NFKC", query)
    work_ids: set[str] = set()
    ordered_wids: list[str] = []

    for m in _WORK_ID_CI_RE.findall(norm):
        wid = re.sub(r"\s+", "", m).lower()
        if wid not in work_ids:
            work_ids.add(wid)
            ordered_wids.append(wid)
    for m in _WORK_RID_RE.findall(norm):
        wid = m.lower()
        if wid not in work_ids:
            work_ids.add(wid)
            ordered_wids.append(wid)

    content_terms: list[str] = list(ordered_wids)
    seen_c: set[str] = set(ordered_wids)
    for kw in _extract_sentence_keywords(norm):
        if any(kw in wid for wid in work_ids):
            continue
        if kw not in seen_c:
            seen_c.add(kw)
            content_terms.append(kw)

    strict_terms: list[str] = list(ordered_wids)
    seen_s: set[str] = set(ordered_wids)
    for raw_tok in _TOKEN_RE.findall(norm):
        low = raw_tok.lower()
        if low in _STRICT_DROP_STOPWORDS:
            continue
        if any(low in wid for wid in work_ids):
            continue
        variants = _tag_variants(low)
        stem = variants[-1] if (len(variants) > 1 and not any(ch.isdigit() for ch in low)) else low
        if stem in _STRICT_DROP_STOPWORDS:
            continue
        if len(stem) < 2 and not any("\uac00" <= ch <= "\ud7a3" for ch in stem) and not stem.isdigit():
            continue
        if stem not in seen_s:
            seen_s.add(stem)
            strict_terms.append(stem)

    return strict_terms, content_terms, work_ids


def _pack_vector(vec: list[float]) -> bytes:
    if not isinstance(vec, list) or not vec:
        raise ValueError("embedding vector must be a non-empty list of floats")
    floats: list[float] = []
    for x in vec:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise ValueError("embedding vector elements must be numbers")
        fx = float(x)
        if not math.isfinite(fx):
            raise ValueError("embedding vector elements must be finite")
        floats.append(fx)
    try:
        return struct.pack(f"<{len(floats)}f", *floats)
    except OverflowError as exc:
        raise ValueError("embedding vector element out of float32 range") from exc


def _unpack_vector(blob: bytes, dims: int) -> list[float]:
    if dims <= 0 or len(blob) != dims * 4:
        raise ValueError("corrupted embedding vector blob")
    return list(struct.unpack(f"<{dims}f", blob))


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
    """Validate and parse legacy JSON store payload with fail-closed rules.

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
    """Single-file SQLite + FTS5 + Local Vector + Entity/Causal Graph store (0o600, flock-serialized)."""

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

    @staticmethod
    def _create_v2_aux_tables(con: sqlite3.Connection) -> None:
        con.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
                record_id UNINDEXED,
                title_text,
                body_text,
                entities_text,
                tokenize='unicode61 remove_diacritics 2'
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                record_id TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                model_id TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vec_blob BLOB NOT NULL,
                PRIMARY KEY (record_id, model_id),
                FOREIGN KEY (record_id) REFERENCES records(id) ON DELETE CASCADE
            )
            """
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model_id)")

    @staticmethod
    def _sync_fts_row(
        con: sqlite3.Connection,
        rec: CanonicalRecord,
        entities: list[str],
        *,
        is_new: bool = False,
    ) -> None:
        if not is_new:
            con.execute("DELETE FROM records_fts WHERE record_id = ?", (rec.id,))
        con.execute(
            """
            INSERT INTO records_fts (record_id, title_text, body_text, entities_text)
            VALUES (?, ?, ?, ?)
            """,
            (
                rec.id,
                _build_fts_text(rec.title),
                _build_fts_text(f"{rec.recorded_at} {rec.content}"),
                _build_fts_text(" ".join(entities)),
            ),
        )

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
                    con.execute("BEGIN IMMEDIATE")
                    con.execute(
                        """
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
                        )
                        """
                    )
                    con.execute(
                        """
                        CREATE TABLE IF NOT EXISTS entities (
                            record_id TEXT NOT NULL,
                            entity TEXT NOT NULL,
                            kind TEXT NOT NULL,
                            PRIMARY KEY (record_id, entity),
                            FOREIGN KEY (record_id) REFERENCES records(id) ON DELETE CASCADE
                        )
                        """
                    )
                    con.execute("CREATE INDEX IF NOT EXISTS idx_entities_entity ON entities(entity)")
                    con.execute(
                        """
                        CREATE TABLE IF NOT EXISTS edges (
                            src_id TEXT NOT NULL,
                            dst_id TEXT NOT NULL,
                            relation TEXT NOT NULL,
                            PRIMARY KEY (src_id, dst_id, relation),
                            FOREIGN KEY (src_id) REFERENCES records(id) ON DELETE CASCADE
                        )
                        """
                    )
                    con.execute("CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src_id)")
                    con.execute("CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst_id)")
                    self._create_v2_aux_tables(con)
                    con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    con.execute("COMMIT")
                elif uv == 1:
                    con.execute("BEGIN IMMEDIATE")
                    self._create_v2_aux_tables(con)
                    rows = con.execute("SELECT * FROM records").fetchall()
                    for row in rows:
                        rec = self._row_to_record(row)
                        ent_rows = con.execute(
                            "SELECT entity FROM entities WHERE record_id = ?", (rec.id,)
                        ).fetchall()
                        self._sync_fts_row(con, rec, [r["entity"] for r in ent_rows], is_new=True)
                    con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    con.execute("COMMIT")
                elif uv != SCHEMA_VERSION:
                    raise ValueError("unsupported store schema version")
            except Exception:
                if con.in_transaction:
                    con.execute("ROLLBACK")
                raise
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
                    self._sync_fts_row(con, rec, [e for e, _ in ent_pairs], is_new=True)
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

            # Preserve previously saved explicit entities when `entities` is omitted (None).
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

            self._sync_fts_row(con, candidate, [e for e, _ in ent_pairs])

            if changed:
                con.execute("DELETE FROM embeddings WHERE record_id = ?", (candidate.id,))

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

    def fts_search(
        self,
        query: str,
        *,
        allowed_ids: set[str] | None = None,
        exclude_local_only: bool = True,
        limit: int = 10,
    ) -> list[tuple[CanonicalRecord, float]]:
        """Run indexed SQLite FTS5 search with CJK bigram matching and SQL local_only pre-filter."""
        if limit <= 0 or (allowed_ids is not None and not allowed_ids):
            return []
        strict_terms, content_terms, work_ids = _extract_fts_query_terms(query)
        if not content_terms:
            return []

        privacy_sql = "AND r.local_only = 0" if exclude_local_only else ""
        use_sql_in = allowed_ids is not None and len(allowed_ids) <= 500
        in_sql = ""
        in_params: list[Any] = []
        if use_sql_in and allowed_ids is not None:
            sorted_allowed = sorted(allowed_ids)
            in_sql = f"AND r.id IN ({','.join('?' for _ in sorted_allowed)})"
            in_params = sorted_allowed

        con = self._connect()
        try:
            def _run_fts(match_expr: str, fetch_n: int) -> list[tuple[CanonicalRecord, float]]:
                if use_sql_in or allowed_ids is None:
                    sql = f"""
                        SELECT r.*, bm25(records_fts, 0.0, 2.0, 1.0, 3.0) AS rank_score
                        FROM records_fts
                        JOIN records r ON r.id = records_fts.record_id
                        WHERE records_fts MATCH ?
                          {privacy_sql}
                          {in_sql}
                        ORDER BY rank_score ASC, r.recorded_at_epoch DESC, r.id DESC
                        LIMIT ?
                    """
                    cur = con.execute(sql, [match_expr, *in_params, fetch_n])
                else:
                    # For >500 allowed_ids, stream in BM25 order without premature SQL LIMIT
                    # while still enforcing r.local_only = 0 inside SQL.
                    sql = f"""
                        SELECT r.*, bm25(records_fts, 0.0, 2.0, 1.0, 3.0) AS rank_score
                        FROM records_fts
                        JOIN records r ON r.id = records_fts.record_id
                        WHERE records_fts MATCH ?
                          {privacy_sql}
                        ORDER BY rank_score ASC, r.recorded_at_epoch DESC, r.id DESC
                    """
                    cur = con.execute(sql, [match_expr])

                out: list[tuple[CanonicalRecord, float]] = []
                for row in cur:
                    if allowed_ids is not None and row["id"] not in allowed_ids:
                        continue
                    rec = self._row_to_record(row)
                    # bm25() in SQLite FTS5 is negative (more negative = better match)
                    out.append((rec, -float(row["rank_score"])))
                    if len(out) >= fetch_n:
                        break
                return out

            hits: list[tuple[CanonicalRecord, float]] = []
            seen_ids: set[str] = set()

            # Pass 1: strict AND keeping numbers/dates/qualifiers (e.g. '3차 검수 결과', '83건 통과', '12월 3일 회의')
            if strict_terms:
                strict_expr = " AND ".join(_fts_term_expr(t) for t in strict_terms)
                for rec, score in _run_fts(strict_expr, limit):
                    if rec.id not in seen_ids:
                        seen_ids.add(rec.id)
                        hits.append((rec, score))

            # Pass 2: informative content AND (excluding dates/stopwords)
            if len(hits) < limit and content_terms != strict_terms:
                content_and_expr = " AND ".join(_fts_term_expr(t) for t in content_terms)
                for rec, score in _run_fts(content_and_expr, limit):
                    if rec.id not in seen_ids:
                        seen_ids.add(rec.id)
                        hits.append((rec, score))
                        if len(hits) >= limit:
                            break

            # Pass 3: relaxed OR requiring >= 2 distinct informative content terms or a work ID match
            if len(hits) < limit and len(content_terms) >= 2:
                or_expr = " OR ".join(_fts_term_expr(t) for t in content_terms)
                candidates = _run_fts(or_expr, max(limit * 6, 40))
                for rec, score in candidates:
                    if rec.id in seen_ids:
                        continue
                    ent_rows = con.execute(
                        "SELECT entity FROM entities WHERE record_id = ?", (rec.id,)
                    ).fetchall()
                    ent_blob = " ".join(r["entity"].lower() for r in ent_rows)
                    hay = unicodedata.normalize(
                        "NFKC", f"{rec.title} {rec.recorded_at} {rec.content} {ent_blob}"
                    ).lower()
                    matched_terms = [t for t in content_terms if t in hay]
                    has_work_id_hit = any(wid in hay for wid in work_ids)
                    if len(matched_terms) >= 2 or has_work_id_hit:
                        hits.append((rec, score))
                        seen_ids.add(rec.id)
                        if len(hits) >= limit:
                            break

            return hits[:limit]
        finally:
            con.close()

    def save_embeddings(self, entries: list[tuple[str, str, str, list[float]]]) -> None:
        """Persist (record_id, sha256, model_id, vector) rows atomically when sha256 still matches."""
        if not entries:
            return
        packed: list[tuple[str, str, str, int, bytes]] = []
        for rec_id, sha, model_id, vec in entries:
            if not rec_id or not sha or not model_id:
                raise ValueError("embedding entry requires non-empty record_id, sha256, and model_id")
            blob = _pack_vector(vec)
            packed.append((rec_id, sha, model_id, len(vec), blob))

        with self._write_lock():
            con = self._connect()
            try:
                con.execute("BEGIN IMMEDIATE")
                for rec_id, sha, model_id, dims, blob in packed:
                    row = con.execute("SELECT sha256 FROM records WHERE id = ?", (rec_id,)).fetchone()
                    if row is None or row["sha256"] != sha:
                        continue
                    con.execute(
                        """
                        INSERT INTO embeddings (record_id, sha256, model_id, dims, vec_blob)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(record_id, model_id) DO UPDATE SET
                            sha256=excluded.sha256,
                            dims=excluded.dims,
                            vec_blob=excluded.vec_blob
                        """,
                        (rec_id, sha, model_id, dims, blob),
                    )
                con.execute("COMMIT")
            except Exception:
                if con.in_transaction:
                    con.execute("ROLLBACK")
                raise
            finally:
                con.close()
            self._ensure_permissions()

    def load_embeddings(
        self,
        model_id: str,
        *,
        record_ids: set[str] | None = None,
        exclude_local_only: bool = True,
    ) -> dict[str, list[float]]:
        """Load non-stale embeddings for model_id with SQL local_only pre-filter."""
        if not model_id or (record_ids is not None and not record_ids):
            return {}
        privacy_sql = "AND r.local_only = 0" if exclude_local_only else ""
        con = self._connect()
        try:
            if record_ids is not None and len(record_ids) <= 500:
                sorted_ids = sorted(record_ids)
                ph = ",".join("?" for _ in sorted_ids)
                rows = con.execute(
                    f"""
                    SELECT e.record_id, e.dims, e.vec_blob
                    FROM embeddings e
                    JOIN records r ON r.id = e.record_id
                    WHERE e.model_id = ?
                      AND e.sha256 = r.sha256
                      {privacy_sql}
                      AND r.id IN ({ph})
                    """,
                    [model_id, *sorted_ids],
                ).fetchall()
            else:
                rows = con.execute(
                    f"""
                    SELECT e.record_id, e.dims, e.vec_blob
                    FROM embeddings e
                    JOIN records r ON r.id = e.record_id
                    WHERE e.model_id = ?
                      AND e.sha256 = r.sha256
                      {privacy_sql}
                    """,
                    (model_id,),
                ).fetchall()
            out: dict[str, list[float]] = {}
            for row in rows:
                rid = row["record_id"]
                if record_ids is not None and rid not in record_ids:
                    continue
                out[rid] = _unpack_vector(row["vec_blob"], int(row["dims"]))
            return out
        finally:
            con.close()

    def vector_search(
        self,
        query_vec: list[float],
        *,
        model_id: str,
        allowed_ids: set[str] | None = None,
        exclude_local_only: bool = True,
        limit: int = 10,
        min_similarity: float = 0.25,
    ) -> list[tuple[CanonicalRecord, float]]:
        """Search persisted SQLite embeddings with SQL local_only pre-filter and sha256 verification."""
        if not query_vec or not model_id or limit <= 0 or (allowed_ids is not None and not allowed_ids):
            return []
        q_dims = len(query_vec)
        privacy_sql = "AND r.local_only = 0" if exclude_local_only else ""
        con = self._connect()
        try:
            if allowed_ids is not None and len(allowed_ids) <= 500:
                sorted_ids = sorted(allowed_ids)
                ph = ",".join("?" for _ in sorted_ids)
                rows = con.execute(
                    f"""
                    SELECT r.*, e.dims, e.vec_blob
                    FROM embeddings e
                    JOIN records r ON r.id = e.record_id
                    WHERE e.model_id = ?
                      AND e.sha256 = r.sha256
                      AND e.dims = ?
                      {privacy_sql}
                      AND r.id IN ({ph})
                    """,
                    [model_id, q_dims, *sorted_ids],
                ).fetchall()
            else:
                rows = con.execute(
                    f"""
                    SELECT r.*, e.dims, e.vec_blob
                    FROM embeddings e
                    JOIN records r ON r.id = e.record_id
                    WHERE e.model_id = ?
                      AND e.sha256 = r.sha256
                      AND e.dims = ?
                      {privacy_sql}
                    """,
                    (model_id, q_dims),
                ).fetchall()

            scored: list[tuple[float, float, str, CanonicalRecord]] = []
            for row in rows:
                if allowed_ids is not None and row["id"] not in allowed_ids:
                    continue
                vec = _unpack_vector(row["vec_blob"], int(row["dims"]))
                sim = _cosine(query_vec, vec)
                if sim >= min_similarity:
                    rec = self._row_to_record(row)
                    scored.append((sim, float(row["recorded_at_epoch"]), rec.id, rec))
            scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            return [(rec, sim) for sim, _, _, rec in scored[:limit]]
        finally:
            con.close()

    def hybrid_recall(
        self,
        query: str,
        *,
        allowed_ids: set[str] | None = None,
        exclude_local_only: bool = True,
        limit: int = 5,
        query_vec: list[float] | None = None,
        model_id: str | None = None,
        min_vector_similarity: float = 0.25,
        include_graph: bool = True,
        promote_graph_neighbors: bool = False,
    ) -> dict[str, Any]:
        """Fuse FTS5 + persisted local vector search + 1-hop causal graph via RRF."""
        if limit <= 0 or (allowed_ids is not None and not allowed_ids):
            return {
                "records": [],
                "linked_records": [],
                "causal_edges": [],
                "signals_used": [],
            }

        signals_used: list[str] = []
        pool_limit = max(limit * 2, 10)

        fts_hits = self.fts_search(
            query,
            allowed_ids=allowed_ids,
            exclude_local_only=exclude_local_only,
            limit=pool_limit,
        )
        if fts_hits:
            signals_used.append("fts5")

        vec_hits: list[tuple[CanonicalRecord, float]] = []
        if query_vec and model_id:
            vec_hits = self.vector_search(
                query_vec,
                model_id=model_id,
                allowed_ids=allowed_ids,
                exclude_local_only=exclude_local_only,
                limit=pool_limit,
                min_similarity=min_vector_similarity,
            )
            if vec_hits:
                signals_used.append("vector")

        seed_ids: list[str] = []
        seen_seed: set[str] = set()
        for rec, _ in fts_hits[:limit]:
            if rec.id not in seen_seed:
                seen_seed.add(rec.id)
                seed_ids.append(rec.id)
        for rec, _ in vec_hits[:limit]:
            if rec.id not in seen_seed:
                seen_seed.add(rec.id)
                seed_ids.append(rec.id)

        graph_neighbors: list[CanonicalRecord] = []
        graph_edges: list[dict[str, str]] = []
        if include_graph and seed_ids:
            graph_neighbors, graph_edges = self.get_linked_neighbors(
                seed_ids,
                allowed_ids=allowed_ids,
                exclude_local_only=exclude_local_only,
                limit=max(limit, 5),
            )
            if graph_neighbors or graph_edges:
                signals_used.append("graph")

        scores: dict[str, float] = {}
        recs_by_id: dict[str, CanonicalRecord] = {}
        for rank, (rec, _) in enumerate(fts_hits, start=1):
            scores[rec.id] = scores.get(rec.id, 0.0) + (1.0 / (RRF_K + rank))
            recs_by_id[rec.id] = rec
        for rank, (rec, _) in enumerate(vec_hits, start=1):
            scores[rec.id] = scores.get(rec.id, 0.0) + (1.0 / (RRF_K + rank))
            recs_by_id[rec.id] = rec
        for rank, rec in enumerate(graph_neighbors, start=1):
            if promote_graph_neighbors or rec.id in scores:
                # Bounded graph weight (<= 0.000164 < 1/61 - 1/62 = 0.000264) so a hub node
                # never evicts a rank-1 direct FTS5/vector hit while still breaking ties and
                # filling remaining slots when promote_graph_neighbors=True.
                scores[rec.id] = scores.get(rec.id, 0.0) + (0.01 / (RRF_K + rank))
                recs_by_id[rec.id] = rec

        ranked_ids = sorted(
            scores.keys(),
            key=lambda rid: (
                scores[rid],
                parse_recorded_at_epoch(recs_by_id[rid].recorded_at),
                rid,
            ),
            reverse=True,
        )
        top_records = [recs_by_id[rid] for rid in ranked_ids[:limit]]
        top_set = {r.id for r in top_records}

        # Keep 1-hop neighbors that were not already included in top_records
        extra_linked = [r for r in graph_neighbors if r.id not in top_set][: min(limit, 5)]
        all_visible_ids = top_set | {r.id for r in extra_linked}
        filtered_edges = [
            e for e in graph_edges if e["src_id"] in all_visible_ids and e["dst_id"] in all_visible_ids
        ]

        return {
            "records": top_records,
            "linked_records": extra_linked,
            "causal_edges": filtered_edges,
            "signals_used": signals_used,
        }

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
        allowed_ids: set[str] | None = None,
        exclude_local_only: bool = True,
        limit: int = 5,
    ) -> tuple[list[CanonicalRecord], list[dict[str, str]]]:
        """Return 1-hop causal/temporal neighbor records for a set of search hits."""
        if not seed_ids or (allowed_ids is not None and not allowed_ids) or limit <= 0:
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
                if allowed_ids is None or (s in allowed_ids and d in allowed_ids):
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
