"""Read-only dual SQLite FTS5 + trigram + fts5vocab adapter for FolioLamp.

Uses only the Python standard library (`sqlite3`). Queries open the database
with `mode=ro&immutable=1` so the file is never modified and no WAL/SHM files
are created. Permissions (`allowed_ids` and `visibility = 'shared'`) are
always enforced in SQL before any text match is returned, and results contain
only `{id, reference}`.
"""

from pathlib import Path
import os
import re
import sqlite3
import tempfile
import unicodedata
from urllib.parse import quote

from foliolamp import (
    MAX_TERMS,
    interleave_fusion,
    rank_rrf_fusion,
    split_identifier_terms,
)

_CJK_RUN = re.compile(r"[\u3400-\u9fff\uac00-\ud7af]+")
_SAFE_FTS_TOKEN = re.compile(r"[^\W_]+")
_MAX_ALLOWED_CHUNK = 400
_SCHEMA_VERSION = 2


def cjk_bigrams(value: str) -> str:
    """Emit space-separated CJK/Hangul 2-grams for FTS5 indexing and queries."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    grams = []
    for run in _CJK_RUN.findall(normalized):
        if len(run) == 1:
            grams.append(run)
        else:
            for idx in range(len(run) - 1):
                grams.append(run[idx:idx + 2])
    return " ".join(grams)


def _levenshtein_le_2(left: str, right: str) -> int:
    """Return exact edit distance if <= 2, else 3 (pure stdlib, fast early exit)."""
    if left == right:
        return 0
    len_l, len_r = len(left), len(right)
    if abs(len_l - len_r) > 2:
        return 3
    prev = list(range(len_r + 1))
    for i, ch_l in enumerate(left, start=1):
        curr = [i] + [0] * len_r
        row_min = i
        for j, ch_r in enumerate(right, start=1):
            cost = 0 if ch_l == ch_r else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > 2:
            return 3
        prev = curr
    return prev[len_r] if prev[len_r] <= 2 else 3


def _quote_fts_term(term: str) -> str:
    cleaned = term.replace('"', "")
    return f'"{cleaned}"'


def build_sqlite_collection(documents: dict, db_path: Path) -> Path:
    """Offline atomic builder creating a read-only-ready dual FTS5 SQLite DB."""
    target = Path(db_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".foliolamp_", suffix=".sqlite", dir=str(target.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        con = sqlite3.connect(str(tmp_path))
        try:
            con.executescript(
                """
                PRAGMA journal_mode = DELETE;
                PRAGMA synchronous = FULL;
                PRAGMA user_version = 2;
                CREATE TABLE documents (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT UNIQUE NOT NULL,
                    reference TEXT NOT NULL,
                    visibility TEXT NOT NULL,
                    title TEXT NOT NULL,
                    text TEXT NOT NULL,
                    fts_title TEXT NOT NULL,
                    fts_text TEXT NOT NULL,
                    cjk_text TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE docs_fts USING fts5(
                    fts_title,
                    fts_text,
                    cjk_text,
                    content='documents',
                    content_rowid='rowid',
                    tokenize='porter unicode61 remove_diacritics 2'
                );
                CREATE VIRTUAL TABLE docs_tri USING fts5(
                    title,
                    text,
                    content='',
                    tokenize='trigram'
                );
                CREATE VIRTUAL TABLE docs_vocab USING fts5vocab(docs_fts, instance);
                """
            )
            for identifier in sorted(documents):
                row = documents[identifier]
                visibility = str(row.get("visibility", "private"))
                title = str(row["title"])
                text = str(row["text"])
                reference = str(row["reference"])
                # Index identifier-split tokens alongside original text for FTS5
                _, split_title = split_identifier_terms(title)
                _, split_text = split_identifier_terms(text)
                fts_title = f"{title} {' '.join(sorted(split_title))}".strip()
                fts_text = f"{text} {' '.join(sorted(split_text))}".strip()
                cjk = cjk_bigrams(f"{title} {text}")
                cur = con.execute(
                    "INSERT INTO documents (id, reference, visibility, title, text, fts_title, fts_text, cjk_text) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (identifier, reference, visibility, title, text, fts_title, fts_text, cjk),
                )
                rid = cur.lastrowid
                con.execute(
                    "INSERT INTO docs_fts (rowid, fts_title, fts_text, cjk_text) VALUES (?, ?, ?, ?)",
                    (rid, fts_title, fts_text, cjk),
                )
                con.execute(
                    "INSERT INTO docs_tri (rowid, title, text) VALUES (?, ?, ?)",
                    (rid, title, text),
                )
            con.commit()
        finally:
            con.close()
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return target


class SqliteCollection:
    """Read-only dual FTS5 (Porter + contentless Trigram + fts5vocab) adapter."""

    def __init__(
        self,
        db_path: Path,
        allowed_ids,
        *,
        typo_fallback: bool = True,
        fusion: str = "rrf",
    ):
        self.db_path = Path(db_path)
        if not isinstance(allowed_ids, (set, list, tuple, frozenset)) or not all(
            isinstance(key, str) for key in allowed_ids
        ):
            raise ValueError("invalid allow list")
        self.allowed_ids = tuple(sorted(set(allowed_ids)))
        self.typo_fallback = typo_fallback
        self.fusion = fusion

    def _connect_readonly(self) -> sqlite3.Connection:
        resolved = self.db_path.resolve(strict=True)
        if not resolved.is_file():
            raise OSError("sqlite collection is not a regular file")
        uri = f"file:{quote(str(resolved), safe='/')}?mode=ro&immutable=1"
        con = sqlite3.connect(uri, uri=True)
        try:
            ver_row = con.execute("PRAGMA user_version").fetchone()
            if not ver_row or int(ver_row[0]) != _SCHEMA_VERSION:
                raise OSError("unsupported sqlite collection schema version")
        except Exception:
            con.close()
            raise
        return con

    def _query_fts_arm(
        self,
        con: sqlite3.Connection,
        table: str,
        match_expr: str,
        rank_sql: str,
        limit: int,
    ) -> list[tuple[str, str]]:
        if not match_expr or not self.allowed_ids:
            return []
        collected = []
        for start in range(0, len(self.allowed_ids), _MAX_ALLOWED_CHUNK):
            chunk = self.allowed_ids[start:start + _MAX_ALLOWED_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            sql = (
                f"SELECT d.id, d.reference, {rank_sql} AS score "
                f"FROM {table} f "
                f"JOIN documents d ON d.rowid = f.rowid "
                f"WHERE d.visibility = 'shared' "
                f"AND d.id IN ({placeholders}) "
                f"AND {table} MATCH ? "
                f"ORDER BY score ASC, d.id ASC "
                f"LIMIT ?"
            )
            try:
                rows = con.execute(sql, (*chunk, match_expr, limit * 4)).fetchall()
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if "no such table" in msg or "no such column" in msg or "malformed" in msg:
                    raise OSError("sqlite collection unavailable") from exc
                return []
            except sqlite3.Error as exc:
                raise OSError("sqlite collection unavailable") from exc
            collected.extend(rows)
        collected.sort(key=lambda r: (r[2], r[0]))
        return [(row[0], row[1]) for row in collected[: limit * 4]]

    def _authorized_rowids(self, con: sqlite3.Connection) -> set[int]:
        rowids: set[int] = set()
        for start in range(0, len(self.allowed_ids), _MAX_ALLOWED_CHUNK):
            chunk = self.allowed_ids[start:start + _MAX_ALLOWED_CHUNK]
            placeholders = ",".join("?" for _ in chunk)
            rows = con.execute(
                f"SELECT rowid FROM documents WHERE visibility = 'shared' AND id IN ({placeholders})",
                chunk,
            ).fetchall()
            rowids.update(int(r[0]) for r in rows)
        return rowids

    def _vocab_typo_terms(self, con: sqlite3.Connection, raw_terms: list[str]) -> list[str]:
        long_terms = [t for t in raw_terms if len(t) >= 4]
        if not long_terms:
            return list(raw_terms)

        allowed_rowids = self._authorized_rowids(con)
        if not allowed_rowids:
            return list(raw_terms)

        global_min = max(3, min(len(t) for t in long_terms) - 2)
        global_max = max(len(t) for t in long_terms) + 2

        # Single pass over docs_vocab(instance) per query, filtered strictly to authorized shared rowids
        term_docs: dict[str, set[int]] = {}
        cur = con.execute(
            "SELECT term, doc FROM docs_vocab WHERE length(term) BETWEEN ? AND ?",
            (global_min, global_max),
        )
        for cand, doc_id in cur:
            if doc_id in allowed_rowids:
                bucket = term_docs.get(cand)
                if bucket is None:
                    term_docs[cand] = {doc_id}
                else:
                    bucket.add(doc_id)

        if not term_docs:
            return list(raw_terms)

        # Group authorized candidates by length, sorted by DF desc then term asc
        by_len: dict[int, list[tuple[int, str]]] = {}
        for cand, docs_set in term_docs.items():
            by_len.setdefault(len(cand), []).append((-len(docs_set), cand))
        for bucket_list in by_len.values():
            bucket_list.sort()

        corrected = []
        for term in raw_terms:
            if len(term) < 4:
                corrected.append(term)
                continue
            min_len = max(3, len(term) - 2)
            max_len = len(term) + 2
            pool: list[tuple[int, str]] = []
            for length in range(min_len, max_len + 1):
                pool.extend(by_len.get(length, ()))
            pool.sort()
            best_term = term
            best_dist = 3
            for _, cand in pool[:400]:
                dist = _levenshtein_le_2(term, cand)
                if dist < best_dist:
                    best_dist = dist
                    best_term = cand
                    if dist == 1:
                        break
            corrected.append(best_term)
        return corrected

    def search(self, query: str, limit: int) -> list[dict]:
        if not self.allowed_ids or not 1 <= limit <= 3:
            return []
        whole_words, split_words = split_identifier_terms(query)
        if not split_words:
            return []
        ordered_terms = sorted(split_words)[:MAX_TERMS]
        safe_tokens = [
            tok for tok in (_SAFE_FTS_TOKEN.findall(t)[0] for t in ordered_terms if _SAFE_FTS_TOKEN.findall(t))
        ]
        if not safe_tokens:
            return []

        try:
            con = self._connect_readonly()
        except sqlite3.Error as exc:
            raise OSError("sqlite collection unavailable") from exc
        try:
            # Arm 1: Porter + CJK bigram FTS5 (AND first, then CJK bigram fallback)
            porter_expr = " AND ".join(_quote_fts_term(t) for t in safe_tokens)
            porter_arm = self._query_fts_arm(
                con,
                "docs_fts",
                porter_expr,
                "bm25(docs_fts, 3.0, 1.0, 1.0)",
                limit,
            )

            # CJK bigram arm when query contains CJK/Hangul
            cjk_tokens = cjk_bigrams(query).split()[:MAX_TERMS]
            cjk_arm = []
            if cjk_tokens:
                cjk_expr = " AND ".join(
                    f"cjk_text:{_quote_fts_term(t)}" for t in cjk_tokens
                )
                cjk_arm = self._query_fts_arm(
                    con,
                    "docs_fts",
                    cjk_expr,
                    "bm25(docs_fts, 3.0, 1.0, 1.0)",
                    limit,
                )

            # Arm 2: Contentless trigram FTS5 for >=3-char tokens (identifiers/substrings)
            tri_tokens = [t for t in sorted(whole_words | split_words) if len(t) >= 3][:MAX_TERMS]
            tri_arm = []
            if tri_tokens:
                tri_expr = " AND ".join(_quote_fts_term(t) for t in tri_tokens)
                tri_arm = self._query_fts_arm(
                    con,
                    "docs_tri",
                    tri_expr,
                    "bm25(docs_tri, 2.0, 1.0)",
                    limit,
                )

            # Zero-dependency fts5vocab(instance) typo fallback restricted to authorized shared docs
            typo_arm = []
            if not porter_arm and not cjk_arm and not tri_arm and self.typo_fallback:
                repaired = self._vocab_typo_terms(con, safe_tokens)
                if repaired != safe_tokens:
                    repaired_expr = " AND ".join(_quote_fts_term(t) for t in repaired)
                    typo_arm = self._query_fts_arm(
                        con,
                        "docs_fts",
                        repaired_expr,
                        "bm25(docs_fts, 3.0, 1.0, 1.0)",
                        limit,
                    )
        except sqlite3.Error as exc:
            raise OSError("sqlite collection unavailable") from exc
        finally:
            con.close()

        arms = [
            (2.0, porter_arm),
            (1.5, cjk_arm),
            (1.0, tri_arm),
            (0.8, typo_arm),
        ]
        if self.fusion == "interleave":
            return interleave_fusion(arms, limit=limit)
        return rank_rrf_fusion(arms, limit=limit)
