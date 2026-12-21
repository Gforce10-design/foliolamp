"""Search a caller-approved local collection and return references."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

MAX_BYTES = 262144
MAX_TERMS = 12
RRF_K = 60


_WORD = re.compile(r"[^\W_]+")
_KOREAN_WORD = re.compile(r"[가-힣]+")


def _iter_ident_parts(seg):
    """Linear O(n) identifier splitter for camelCase, ACRONYMWord, digits, and Hangul."""
    n = len(seg)
    i = 0
    while i < n:
        ch = seg[i]
        if "가" <= ch <= "힣":
            j = i + 1
            while j < n and "가" <= seg[j] <= "힣":
                j += 1
            yield seg[i:j]
            i = j
        elif "0" <= ch <= "9":
            j = i + 1
            while j < n and "0" <= seg[j] <= "9":
                j += 1
            yield seg[i:j]
            i = j
        elif "A" <= ch <= "Z":
            j = i + 1
            while j < n and "A" <= seg[j] <= "Z":
                j += 1
            if j < n and "a" <= seg[j] <= "z":
                if j - i > 1:
                    yield seg[i:j - 1]
                    i = j - 1
                k = j + 1
                while k < n and "a" <= seg[k] <= "z":
                    k += 1
                yield seg[i:k]
                i = k
            else:
                yield seg[i:j]
                i = j
        elif "a" <= ch <= "z":
            j = i + 1
            while j < n and "a" <= seg[j] <= "z":
                j += 1
            yield seg[i:j]
            i = j
        else:
            i += 1

# 제한된 키워드 확장입니다. 완전한 한국어 형태소 분석은 아닙니다.
_KOREAN_SUFFIXES = frozenset(
    "은 는 이 가 을 를 의 에 에서 에게 와 과 도 만 부터 까지 로 으로 "
    "에는 에도 에서는 에서도 에게는 에게도 로는 로도 으로는 으로도 "
    "하다 하는 한 할 하고 하며 하면 해서 했다 했던 합니다 했습니다 "
    "되다 되는 된 될 되고 되며 되면 되어 됐다 됩니다 되었습니다".split()
)


def terms(value):
    folded = unicodedata.normalize("NFKC", value).casefold()
    return {
        word for word in _WORD.findall(folded)
        if len(word) >= 2 or _KOREAN_WORD.fullmatch(word)
    }


def split_identifier_terms(value):
    """Split camelCase, snake_case, kebab-case, and paths into terms.

    Returns (whole_terms, split_terms) where whole_terms keeps full tokens
    and split_terms contains decomposed identifier parts.
    """
    normalized = unicodedata.normalize("NFKC", value)
    whole = terms(normalized)
    parts = set()
    for raw_token in re.findall(r"[A-Za-z0-9가-힣_/-]+", normalized):
        for seg in re.split(r"[_/\-]+", raw_token):
            if not seg:
                continue
            added = False
            for piece in _iter_ident_parts(seg):
                folded = piece.casefold()
                if len(folded) >= 2 or _KOREAN_WORD.fullmatch(folded):
                    parts.add(folded)
                    added = True
            if not added and len(seg) >= 2:
                parts.add(seg.casefold())
    return whole, parts or whole


def trigrams(value):
    """Return pg_trgm-compatible padded 3-character trigrams."""
    folded = unicodedata.normalize("NFKC", value).casefold()
    result = set()
    for word in _WORD.findall(folded):
        padded = f"  {word} "
        for idx in range(len(padded) - 2):
            result.add(padded[idx:idx + 3])
    return result


def trigram_similarity(left, right):
    """Return Jaccard similarity between padded trigram sets."""
    t_left = trigrams(left)
    t_right = trigrams(right)
    if not t_left or not t_right:
        return 0.0
    union = t_left | t_right
    return len(t_left & t_right) / len(union)


def select_high_selectivity_terms(
    query_words,
    authorized_doc_term_sets,
    max_terms=MAX_TERMS,
    max_doc_freq_ratio=0.85,
):
    """Select the rarest query terms using only already-authorized documents."""
    ordered = sorted(query_words)
    if not ordered or max_terms < 1:
        return []
    total_docs = len(authorized_doc_term_sets)
    if total_docs == 0:
        return ordered[:max_terms]

    scored = []
    for word in ordered:
        df = sum(1 for doc_terms in authorized_doc_term_sets if word in doc_terms)
        scored.append((df, word))

    present = [(df, word) for df, word in scored if df > 0]
    pool = present if present else scored
    pool.sort()

    filtered = [
        word for df, word in pool
        if (df / total_docs) <= max_doc_freq_ratio
    ]
    if not filtered:
        filtered = [pool[0][1]]
    return filtered[:max_terms]


def rank_rrf_fusion(ranked_arms, k=RRF_K, limit=3):
    """Fuse ranked arms using rank-space RRF: 1 / (k + rank / divisor).

    Each arm is (divisor, [(id, reference), ...]). Returns only {id, reference}.
    """
    if not 1 <= limit <= 3:
        return []
    scores = {}
    refs = {}
    for divisor, items in ranked_arms:
        if divisor <= 0:
            continue
        for rank_idx, (identifier, reference) in enumerate(items, start=1):
            scores[identifier] = scores.get(identifier, 0.0) + (
                1.0 / (k + (rank_idx / divisor))
            )
            refs.setdefault(identifier, reference)
    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return [
        {"id": identifier, "reference": refs[identifier]}
        for identifier, _ in ordered[:limit]
    ]


def interleave_fusion(ranked_arms, limit=3, cap_per_source=None):
    """Round-robin interleave across ranked arms without duplicates."""
    if not 1 <= limit <= 3:
        return []
    cursors = []
    for _, items in ranked_arms:
        capped = items[:cap_per_source] if cap_per_source is not None else items
        cursors.append(list(capped))
    seen = set()
    merged = []
    depth = 0
    while len(merged) < limit:
        progressed = False
        for arm in cursors:
            if depth < len(arm):
                progressed = True
                identifier, reference = arm[depth]
                if identifier not in seen:
                    seen.add(identifier)
                    merged.append({"id": identifier, "reference": reference})
                    if len(merged) >= limit:
                        break
        if not progressed:
            break
        depth += 1
    return merged


def _term_options(word):
    # 한 글자는 보존하되 확장하지 않습니다.
    if len(word) < 2 or not _KOREAN_WORD.fullmatch(word):
        return {word}
    return {word} | {word + suffix for suffix in _KOREAN_SUFFIXES}


def _authorized_records(documents, allowed_ids):
    """Yield (identifier, title, text, reference) ONLY for authorized shared rows."""
    for identifier in sorted(allowed_ids):
        row = documents.get(identifier)
        if row is None or row.get("visibility") != "shared":
            continue
        title, text, reference = (
            row[key] for key in ("title", "text", "reference")
        )
        yield identifier, title, text, reference


def _fuzzy_match_score(query_words, doc_words, threshold=0.45):
    """Return average best trigram similarity if every query word matches."""
    total = 0.0
    for q_word in query_words:
        if q_word in doc_words:
            total += 1.0
            continue
        if len(q_word) < 3:
            return 0.0
        best = 0.0
        for d_word in doc_words:
            if abs(len(d_word) - len(q_word)) > 3:
                continue
            sim = trigram_similarity(q_word, d_word)
            if sim > best:
                best = sim
        if best < threshold:
            return 0.0
        total += best
    return total / len(query_words)


def search(
    documents,
    allowed_ids,
    query,
    limit=3,
    *,
    typo_fallback=False,
    select_rare_terms=False,
    split_identifiers=False,
    fusion="rrf",
):
    if split_identifiers:
        whole_words, query_words = split_identifier_terms(query)
    else:
        whole_words = terms(query)
        query_words = whole_words

    if not query_words or not 1 <= limit <= 3:
        return []
    if not select_rare_terms and len(query_words) > MAX_TERMS:
        return []

    authorized = list(_authorized_records(documents, allowed_ids))
    if not authorized:
        return []

    if select_rare_terms and len(query_words) > MAX_TERMS:
        doc_term_sets = []
        for _, title, text, _ in authorized:
            if split_identifiers:
                _, d_terms = split_identifier_terms(f"{title} {text}")
            else:
                d_terms = terms(title) | terms(text)
            doc_term_sets.append(d_terms)
        selected = set(
            select_high_selectivity_terms(query_words, doc_term_sets, MAX_TERMS)
        )
        query_words = selected
        whole_words = whole_words & selected or selected

    # 기본 strict 경로(기존 동작 100% 호환)
    if not split_identifiers:
        options = [_term_options(word) for word in sorted(query_words)]
        matches = []
        for identifier, title, text, reference in authorized:
            title_words = terms(title)
            document_words = title_words | terms(text)
            if not all(option & document_words for option in options):
                continue
            exact_document = query_words <= document_words
            exact_title = len(query_words & title_words)
            matched_title = sum(
                bool(option & title_words) for option in options
            )
            matches.append(
                (
                    not exact_document,
                    -exact_title,
                    0 if exact_document else -matched_title,
                    identifier,
                    reference,
                )
            )
        if matches:
            matches.sort()
            return [
                {"id": identifier, "reference": reference}
                for _, _, _, identifier, reference in matches[:limit]
            ]
    else:
        # 식별자 분해 모드: 전체 심볼 일치(2배 가중) + 분해 토큰 일치를 RRF/교차 융합
        whole_arm = []
        split_arm = []
        whole_opts = [_term_options(w) for w in sorted(whole_words)]
        split_opts = [_term_options(w) for w in sorted(query_words)]
        for identifier, title, text, reference in authorized:
            t_whole, t_split = split_identifier_terms(title)
            b_whole, b_split = split_identifier_terms(text)
            d_whole = t_whole | b_whole
            d_split = t_split | b_split
            if whole_opts and all(opt & d_whole for opt in whole_opts):
                whole_arm.append(
                    (-len(whole_words & t_whole), identifier, reference)
                )
            if all(opt & d_split for opt in split_opts):
                split_arm.append(
                    (-len(query_words & t_split), identifier, reference)
                )
        whole_arm.sort()
        split_arm.sort()
        arms = [
            (2.0, [(i, r) for _, i, r in whole_arm]),
            (1.0, [(i, r) for _, i, r in split_arm]),
        ]
        fused = (
            interleave_fusion(arms, limit=limit)
            if fusion == "interleave"
            else rank_rrf_fusion(arms, limit=limit)
        )
        if fused:
            return fused

    # 0건일 때만 보수적 트라이그램 오타 폴백
    if typo_fallback:
        fuzzy_matches = []
        for identifier, title, text, reference in authorized:
            if split_identifiers:
                _, d_words = split_identifier_terms(f"{title} {text}")
            else:
                d_words = terms(title) | terms(text)
            score = _fuzzy_match_score(query_words, d_words)
            if score > 0.0:
                fuzzy_matches.append((-score, identifier, reference))
        if fuzzy_matches:
            fuzzy_matches.sort()
            return [
                {"id": identifier, "reference": reference}
                for _, identifier, reference in fuzzy_matches[:limit]
            ]

    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("query")
    parser.add_argument("--typo-fallback", action="store_true")
    parser.add_argument("--select-rare-terms", action="store_true")
    parser.add_argument("--split-identifiers", action="store_true")
    parser.add_argument(
        "--fusion", choices=("rrf", "interleave"), default="rrf"
    )
    args = parser.parse_args()
    try:
        with args.collection.open("rb") as file:
            raw = file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("collection is too large")
        data = json.loads(raw)
        ids = data["allowed_ids"]
        if not isinstance(ids, list) or not all(isinstance(key, str) for key in ids):
            raise ValueError("invalid allow list")
        print(
            json.dumps(
                search(
                    data["documents"],
                    set(ids),
                    args.query,
                    typo_fallback=args.typo_fallback,
                    select_rare_terms=args.select_rare_terms,
                    split_identifiers=args.split_identifiers,
                    fusion=args.fusion,
                ),
                ensure_ascii=False,
            )
        )
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        parser.exit(2, "Invalid local collection.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
