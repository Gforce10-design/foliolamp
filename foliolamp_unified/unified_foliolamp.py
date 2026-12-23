"""Unified FolioLamp single-entry knowledge engine (Layer 1 + Layer 2, r3).

Combines:
- Canonical single source of truth (Obsidian / Markdown / SAR / Knot records)
- Layer 1 (always-on, model-free): public FolioLamp search (batched to support limit 1..10
  without modifying public core) + sentence-question keyword fallback
- Layer 2 (optional local OR cloud AI model): bounded semantic reranking with minimum
  similarity threshold + grounded synthesis with strict context length caps
- Hard policy boundary: local_only records are filtered BEFORE search, embedding,
  or synthesis whenever running against cloud providers or cloud hosts (0 bytes egress)
- Automatic fallback: falls back to Layer 1 on missing API key, unreachable model, or block
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import re
import sys
from typing import Any
import unicodedata

# Use verified public FolioLamp core when available; provide a minimal stdlib fallback
# so a standalone copied plugin directory can still boot without external dependencies.
_foliolamp_core: Any = None
try:
    import foliolamp as _foliolamp_core  # type: ignore[no-redef]
except ImportError:
    _parent = Path(__file__).resolve().parent.parent
    if (_parent / "foliolamp.py").is_file() and str(_parent) not in sys.path:
        sys.path.insert(0, str(_parent))
        try:
            import foliolamp as _foliolamp_core  # type: ignore[no-redef]
        except ImportError:
            _foliolamp_core = None

try:
    from .model_provider import (
        CloudBlockedError,
        ModelConfig,
        ModelProvider,
        ProviderConfigError,
        ProviderUnavailableError,
    )
except ImportError:
    from model_provider import (  # type: ignore[no-redef]
        CloudBlockedError,
        ModelConfig,
        ModelProvider,
        ProviderConfigError,
        ProviderUnavailableError,
    )


_SCHEME_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_PCT_TRAVERSAL_RE = re.compile(r"%(?:2e|2f|5c)", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[0-9A-Za-z가-힣_]+")
# X-7 / W-2: filter bare numbers and Korean date/counter tokens (e.g. 2026년, 12월, 21일)
_DATE_OR_NUM_TOKEN_RE = re.compile(r"^\d{1,4}(?:년|월|일|시|분|초|차|건|개|회)?$")

_KO_STOPWORDS = frozenset({
    "언제", "어디", "어디서", "어디에", "무엇", "뭐", "어떻게", "왜", "누가", "누구",
    "어느", "얼마", "얼마나", "몇", "있어", "있나요", "있습니까", "없어", "했어", "했나요",
    "됐어", "됐나요", "인가요", "인지", "알려줘", "알려주세요", "보여줘", "찾아줘",
    "해줘", "해주세요", "대해", "관련", "대한", "에서", "으로", "까지", "부터", "하고",
    "그리고", "또는", "현재", "지금", "최근", "기준", "여부",
    "결과", "내용", "확인", "진행", "작업", "문서", "파일", "상태", "보고", "수정",
    "검토", "업무", "기록", "오늘", "어제", "내일", "이번", "다음", "완료", "변경",
})
_EN_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "what", "when", "where", "why", "who", "how", "which", "did", "do", "does",
    "can", "could", "would", "should", "will", "in", "on", "at", "to", "for",
    "of", "by", "with", "about", "from", "as", "and", "or", "not", "it", "this", "that",
})
_KO_SUFFIXES = (
    "에서", "으로", "까지", "부터", "에게", "한테", "처럼", "보다",
    "은", "는", "이", "가", "을", "를", "의", "에", "로", "와", "과", "도", "만",
)

CORE_MAX_LIMIT = 3
MAX_EMBED_CANDIDATES = 12
MIN_EMBED_SIMILARITY = 0.25
MAX_MODEL_RECORD_CHARS = 4000
MAX_MODEL_TOTAL_CHARS = 16000


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _fallback_core_search(
    docs: dict[str, dict[str, str]],
    allowed_ids: set[str],
    query: str,
    limit: int,
) -> list[dict[str, str]]:
    """Minimal stdlib fallback when public foliolamp.py is not on sys.path."""
    if limit <= 0 or not allowed_ids:
        return []
    terms = [t.lower() for t in _TOKEN_RE.findall(unicodedata.normalize("NFKC", query)) if len(t) >= 2 or any("\uac00" <= ch <= "\ud7a3" for ch in t)]
    if not terms:
        return []
    hits: list[tuple[int, str, str]] = []
    for doc_id in sorted(allowed_ids):
        doc = docs.get(doc_id)
        if not doc:
            continue
        title = unicodedata.normalize("NFKC", doc.get("title", "")).lower()
        text = unicodedata.normalize("NFKC", doc.get("text", "")).lower()
        hay = f"{title} {text}"
        if all(term in hay for term in terms):
            title_hits = sum(1 for term in terms if term in title)
            hits.append((-title_hits, doc_id, doc.get("reference", "")))
    hits.sort()
    return [{"id": doc_id, "reference": ref} for _, doc_id, ref in hits[:limit]]


def _call_core_search(
    docs: dict[str, dict[str, str]],
    allowed_ids: set[str],
    query: str,
    limit: int,
) -> list[dict[str, str]]:
    """Call public foliolamp.search in batches of <= 3 to support limits 1..10 cleanly."""
    if limit <= 0 or not allowed_ids:
        return []
    search_fn = _foliolamp_core.search if _foliolamp_core is not None else _fallback_core_search
    remaining = set(allowed_ids)
    collected: list[dict[str, str]] = []
    while remaining and len(collected) < limit:
        batch = min(CORE_MAX_LIMIT, limit - len(collected))
        batch_hits = search_fn(docs, remaining, query, batch)
        if not batch_hits:
            break
        progressed = False
        for hit in batch_hits:
            hid = hit["id"]
            if hid in remaining:
                collected.append(hit)
                remaining.remove(hid)
                progressed = True
                if len(collected) >= limit:
                    break
        if not progressed:
            break
    return collected


def _extract_sentence_keywords(query: str) -> list[str]:
    """Extract informative content tokens from natural-language Korean/English questions."""
    norm = unicodedata.normalize("NFKC", query)
    raw_tokens = _TOKEN_RE.findall(norm)
    keywords: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        low = tok.lower()
        if low in _KO_STOPWORDS or low in _EN_STOPWORDS:
            continue
        stem = low
        if any("\uac00" <= ch <= "\ud7a3" for ch in stem) and len(stem) >= 3:
            for suf in _KO_SUFFIXES:
                if stem.endswith(suf) and len(stem) - len(suf) >= 2:
                    stem = stem[: -len(suf)]
                    break
            if stem in _KO_STOPWORDS:
                continue
        if len(stem) < 2 and not any("\uac00" <= ch <= "\ud7a3" for ch in stem):
            continue
        if _DATE_OR_NUM_TOKEN_RE.fullmatch(stem):
            continue
        if stem not in seen:
            seen.add(stem)
            keywords.append(stem)
    return keywords


def validate_reference(reference: str) -> str:
    """Validate that a canonical reference is a safe relative path (with optional #anchor)."""
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("reference must be a non-empty string")
    ref = reference.strip()
    if "\x00" in ref or "\\" in ref or "\n" in ref or "\r" in ref:
        raise ValueError("reference contains forbidden characters")
    path_part = ref.split("#", 1)[0]
    if not path_part:
        raise ValueError("reference path cannot be empty")
    if path_part.startswith(("/", "~")) or _SCHEME_PREFIX_RE.match(path_part):
        raise ValueError("reference must be a relative path without URI scheme")
    if _PCT_TRAVERSAL_RE.search(path_part):
        raise ValueError("percent-encoded path traversal is not allowed")
    segments = [seg for seg in path_part.split("/") if seg not in ("", ".")]
    if not segments or any(seg == ".." for seg in segments):
        raise ValueError("reference path traversal is not allowed")
    return ref


def parse_recorded_at_epoch(recorded_at: str) -> float:
    """Parse ISO-8601 timestamp into UTC epoch seconds for timezone-safe sorting."""
    if not isinstance(recorded_at, str) or not recorded_at.strip():
        return 0.0
    raw = recorded_at.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


@dataclass(frozen=True)
class CanonicalRecord:
    id: str
    reference: str  # Relative Obsidian/canonical path + optional #anchor
    title: str
    content: str
    recorded_at: str  # ISO-8601 date/time from canonical source
    local_only: bool = False
    revision: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("record id must be a non-empty string")
        validate_reference(self.reference)
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("record title must be a non-empty string")
        if not isinstance(self.content, str):
            raise ValueError("record content must be a string")
        if not isinstance(self.local_only, bool):
            raise ValueError("local_only must be a boolean")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 1:
            raise ValueError("revision must be a positive integer")

    @property
    def content_sha256(self) -> str:
        return _sha256_text(self.content)

    @property
    def sha256(self) -> str:
        payload = (
            f"{self.reference}\n{self.title}\n{self.recorded_at}\n"
            f"local_only={1 if self.local_only else 0}\n{self.content}"
        )
        return _sha256_text(payload)

    def to_foliolamp_doc(self) -> dict[str, str]:
        return {
            "reference": self.reference,
            "title": self.title,
            "text": f"{self.recorded_at} {self.content}",
            "visibility": "shared",
        }


class UnifiedFolioLamp:
    """Single-entry FolioLamp integrating model-free search + local/cloud AI layer."""

    def __init__(self, model_config: ModelConfig | None = None):
        self.config = model_config or ModelConfig(mode="none")
        self.provider = ModelProvider(self.config)
        self._records: dict[str, CanonicalRecord] = {}
        self._embeddings: dict[str, tuple[str, list[float]]] = {}  # id -> (sha256, vector)

    def all_ids(self) -> set[str]:
        return set(self._records.keys())

    def record_count(self) -> int:
        return len(self._records)

    def get_record(self, record_id: str) -> CanonicalRecord | None:
        return self._records.get(record_id)

    def list_records(self, *, exclude_local_only: bool = False) -> list[CanonicalRecord]:
        items = [
            r for r in self._records.values()
            if not (exclude_local_only and r.local_only)
        ]
        items.sort(key=lambda r: (parse_recorded_at_epoch(r.recorded_at), r.id), reverse=True)
        return items

    def replace_all_records(self, records: list[CanonicalRecord]) -> None:
        """Replace in-memory records from a canonical snapshot while keeping valid embeddings."""
        new_map = {r.id: r for r in records}
        self._records = new_map
        for rid in list(self._embeddings.keys()):
            rec = new_map.get(rid)
            if rec is None or self._embeddings[rid][0] != rec.sha256:
                del self._embeddings[rid]

    def delete_record(self, record_id: str) -> bool:
        removed = self._records.pop(record_id, None)
        self._embeddings.pop(record_id, None)
        return removed is not None

    def upsert_record(
        self,
        record: CanonicalRecord,
        *,
        preserve_local_only_if_omitted: bool = False,
        local_only_explicit: bool = True,
    ) -> dict[str, Any]:
        """Save or update a canonical record and invalidate stale embeddings if hash changed."""
        prev = self._records.get(record.id)
        effective_local_only = record.local_only
        if preserve_local_only_if_omitted and not local_only_explicit and prev is not None:
            effective_local_only = prev.local_only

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

        self._records[candidate.id] = candidate
        if changed and candidate.id in self._embeddings:
            del self._embeddings[candidate.id]
        return {
            "id": candidate.id,
            "reference": candidate.reference,
            "sha256": candidate.sha256,
            "local_only": candidate.local_only,
            "revision": candidate.revision,
            "updated": changed,
        }

    def search(
        self,
        query: str,
        *,
        allowed_ids: set[str],
        limit: int = 3,
        exclude_local_only: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        """Run Layer-1 model-free search with pre-filtering, limit 1..10 batching,
        and natural-language sentence fallback."""
        effective_ids: set[str] = set()
        excluded_count = 0
        for rec_id in allowed_ids:
            rec = self._records.get(rec_id)
            if rec is None:
                continue
            if exclude_local_only and rec.local_only:
                excluded_count += 1
                continue
            effective_ids.add(rec_id)

        if not effective_ids or limit <= 0:
            return [], excluded_count

        docs = {rec_id: self._records[rec_id].to_foliolamp_doc() for rec_id in effective_ids}
        hits = _call_core_search(docs, effective_ids, query, limit)

        # Natural-language sentence fallback: when exact AND search yields 0 hits on a
        # multi-word question, strip interrogatives/stopwords and require >= 2 keyword hits
        # (or 1 if only 1 informative keyword exists).
        if not hits:
            keywords = _extract_sentence_keywords(query)
            if keywords:
                min_matches = 2 if len(keywords) >= 2 else 1
                scored: list[tuple[int, int, str]] = []
                for rec_id in sorted(effective_ids):
                    rec = self._records[rec_id]
                    title_norm = unicodedata.normalize("NFKC", rec.title).lower()
                    body_norm = unicodedata.normalize(
                        "NFKC", f"{rec.title} {rec.recorded_at} {rec.content}"
                    ).lower()
                    matched = [kw for kw in keywords if kw in body_norm]
                    if len(matched) >= min_matches:
                        title_matched = sum(1 for kw in matched if kw in title_norm)
                        scored.append((-len(matched), -title_matched, rec_id))
                scored.sort()
                hits = [{"id": rid, "reference": self._records[rid].reference} for _, _, rid in scored[:limit]]

        results = []
        for hit in hits:
            rec = self._records[hit["id"]]
            results.append(
                {
                    "id": rec.id,
                    "reference": rec.reference,
                    "recorded_at": rec.recorded_at,
                    "sha256": rec.sha256,
                    "local_only": rec.local_only,
                    "revision": rec.revision,
                }
            )
        return results, excluded_count

    def _ensure_embeddings(
        self, records: list[CanonicalRecord]
    ) -> tuple[dict[str, list[float]], str | None]:
        """Embed records that are missing or stale. Respects local_only boundary."""
        if self.config.mode == "none" or not self.config.embed_model:
            return {}, None

        eligible: list[CanonicalRecord] = []
        skipped_local_only = False
        for rec in records:
            if rec.local_only and self.config.mode == "cloud":
                skipped_local_only = True
                continue
            cached = self._embeddings.get(rec.id)
            if cached and cached[0] == rec.sha256:
                continue
            eligible.append(rec)

        if eligible:
            try:
                vecs = self.provider.embed(
                    [f"{r.title}\n{r.recorded_at}\n{r.content[:MAX_MODEL_RECORD_CHARS]}" for r in eligible],
                    local_only=any(r.local_only for r in eligible),
                )
                for rec, vec in zip(eligible, vecs):
                    self._embeddings[rec.id] = (rec.sha256, vec)
            except (CloudBlockedError, ProviderUnavailableError, ProviderConfigError) as exc:
                return {}, str(exc)

        vectors = {
            r.id: self._embeddings[r.id][1]
            for r in records
            if r.id in self._embeddings
            and not (r.local_only and self.config.mode == "cloud")
        }
        note = "skipped_local_only_from_cloud_embed" if skipped_local_only else None
        return vectors, note

    def query(
        self,
        question: str,
        *,
        allowed_ids: set[str],
        limit: int = 3,
        synthesize: bool = True,
        exclude_local_only: bool | None = None,
        graph_store: Any = None,
    ) -> dict[str, Any]:
        """Run unified search + optional Layer 2 synthesis with automatic safe fallback."""
        block_local = (
            (self.config.mode == "cloud")
            if exclude_local_only is None
            else (exclude_local_only or self.config.mode == "cloud")
        )

        excluded_local_only_count = 0
        model_candidates: list[CanonicalRecord] = []
        effective_allowed: set[str] = set()
        for rec_id in allowed_ids:
            rec = self._records.get(rec_id)
            if rec is None:
                continue
            if block_local and rec.local_only:
                excluded_local_only_count += 1
                continue
            model_candidates.append(rec)
            effective_allowed.add(rec_id)

        layer1_refs, _ = self.search(
            question,
            allowed_ids=effective_allowed,
            limit=limit,
            exclude_local_only=block_local,
        )

        def _base_out(layer_used: str, degraded: str | None, refs: list[dict[str, Any]], synth: str | None) -> dict[str, Any]:
            return {
                "mode": self.config.mode,
                "layer_used": layer_used,
                "degraded_reason": degraded,
                "references": refs,
                "synthesis": synth,
            }

        if self.config.mode == "none" or not synthesize:
            return _base_out(
                "layer1_model_free",
                None if self.config.mode == "none" else "synthesis_disabled",
                layer1_refs,
                None,
            )

        if not model_candidates:
            return _base_out(
                "layer1_model_free",
                "no_records",
                layer1_refs,
                None,
            )

        selected: list[CanonicalRecord] = []
        used_semantic = False

        if graph_store is not None:
            q_vec: list[float] | None = None
            if self.config.embed_model:
                fts_seed = graph_store.fts_search(
                    question,
                    allowed_ids=effective_allowed,
                    exclude_local_only=block_local,
                    limit=max(limit * 2, 10),
                )
                if fts_seed:
                    embed_pool = [r for r, _ in fts_seed]
                else:
                    sorted_recent = sorted(
                        model_candidates,
                        key=lambda r: (parse_recorded_at_epoch(r.recorded_at), r.id),
                        reverse=True,
                    )
                    embed_pool = sorted_recent[: min(MAX_EMBED_CANDIDATES, max(limit * 3, 6))]
                cached_vecs = graph_store.load_embeddings(
                    self.config.embed_model,
                    record_ids={r.id for r in embed_pool},
                    exclude_local_only=block_local,
                )
                missing = [
                    r for r in embed_pool
                    if r.id not in cached_vecs and not (r.local_only and block_local)
                ]
                if missing:
                    try:
                        vecs = self.provider.embed(
                            [f"{r.title}\n{r.recorded_at}\n{r.content[:MAX_MODEL_RECORD_CHARS]}" for r in missing],
                            local_only=any(r.local_only for r in missing),
                        )
                        graph_store.save_embeddings(
                            [
                                (rec.id, rec.sha256, self.config.embed_model, vec)
                                for rec, vec in zip(missing, vecs)
                            ]
                        )
                    except (CloudBlockedError, ProviderUnavailableError, ProviderConfigError, ValueError, OverflowError):
                        pass
                try:
                    q_vec = self.provider.embed([question], local_only=False)[0]
                except (CloudBlockedError, ProviderUnavailableError, ProviderConfigError, ValueError, OverflowError):
                    q_vec = None

            hybrid = graph_store.hybrid_recall(
                question,
                allowed_ids=effective_allowed,
                exclude_local_only=block_local,
                limit=limit,
                query_vec=q_vec,
                model_id=self.config.embed_model or None,
                min_vector_similarity=MIN_EMBED_SIMILARITY,
                include_graph=True,
                promote_graph_neighbors=True,
            )
            if hybrid["records"]:
                selected = hybrid["records"]
                used_semantic = True
        elif self.config.embed_model:
            # Bound embedding pool size to avoid shipping entire corpus to cloud API.
            if layer1_refs:
                embed_pool = [self._records[r["id"]] for r in layer1_refs]
            else:
                sorted_recent = sorted(
                    model_candidates,
                    key=lambda r: (parse_recorded_at_epoch(r.recorded_at), r.id),
                    reverse=True,
                )
                embed_pool = sorted_recent[: min(MAX_EMBED_CANDIDATES, max(limit * 3, 6))]
            vectors, _ = self._ensure_embeddings(embed_pool)
            if vectors:
                try:
                    q_vec = self.provider.embed([question], local_only=False)[0]
                    scored_sem = [
                        (_cosine(q_vec, vectors.get(r.id, [])), r)
                        for r in embed_pool
                        if r.id in vectors
                    ]
                    if not layer1_refs:
                        # Only apply similarity floor when Layer-1 had zero exact/keyword hits.
                        scored_sem = [
                            (score, rec)
                            for score, rec in scored_sem
                            if score >= MIN_EMBED_SIMILARITY
                        ]
                    scored_sem.sort(key=lambda pair: pair[0], reverse=True)
                    selected = [rec for _, rec in scored_sem[:limit]]
                    used_semantic = True
                except (CloudBlockedError, ProviderUnavailableError, ProviderConfigError):
                    used_semantic = False

        if not used_semantic:
            selected = [self._records[r["id"]] for r in layer1_refs[:limit]]

        if not selected:
            return _base_out("layer1_model_free", "no_relevant_records", [], None)

        # Enforce per-record and total character caps before sending to model.
        context_lines: list[str] = []
        budget = MAX_MODEL_TOTAL_CHARS
        included_records: list[CanonicalRecord] = []
        for r in selected:
            if budget <= 0:
                break
            cap = min(MAX_MODEL_RECORD_CHARS, budget)
            snippet = r.content[:cap]
            budget -= len(snippet)
            context_lines.append(f"[{r.id} | {r.recorded_at} | {r.reference}] {r.title}: {snippet}")
            included_records.append(r)

        system_prompt = (
            "Answer strictly from the provided canonical records. "
            "Preserve exact dates, numbers, and source IDs. Never invent facts."
        )
        user_prompt = (
            f"Question: {question}\n\nCanonical records:\n" + "\n".join(context_lines)
        )

        try:
            answer = self.provider.chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                local_only=any(r.local_only for r in included_records),
            )
        except CloudBlockedError:
            return _base_out("layer1_model_free", "no_records", layer1_refs, None)
        except ProviderConfigError:
            return _base_out("layer1_model_free", "provider_config_missing", layer1_refs, None)
        except ProviderUnavailableError:
            reason = "local_unreachable" if self.config.mode == "local" else "cloud_unreachable"
            return _base_out("layer1_model_free", reason, layer1_refs, None)

        selected_refs = [
            {
                "id": rec.id,
                "reference": rec.reference,
                "recorded_at": rec.recorded_at,
                "sha256": rec.sha256,
                "local_only": rec.local_only,
                "revision": rec.revision,
            }
            for rec in included_records
        ]

        return _base_out(
            f"layer1_plus_{self.config.mode}_{self.config.protocol}",
            None,
            selected_refs,
            answer,
        )
