"""Search a caller-approved local collection and return references."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

MAX_BYTES = 262144
MAX_TERMS = 12


_WORD = re.compile(r"[^\W_]+")
_KOREAN_WORD = re.compile(r"[가-힣]+")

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


def _term_options(word):
    # 한 글자는 보존하되 확장하지 않습니다.
    if len(word) < 2 or not _KOREAN_WORD.fullmatch(word):
        return {word}
    return {word} | {word + suffix for suffix in _KOREAN_SUFFIXES}


def search(documents, allowed_ids, query, limit=3):
    words = terms(query)
    if not words or len(words) > MAX_TERMS or not 1 <= limit <= 3:
        return []

    # 확장된 대안이 아니라 원래 검색어를 기준으로 제한합니다.
    options = [_term_options(word) for word in sorted(words)]
    matches = []

    for identifier in sorted(allowed_ids):
        row = documents.get(identifier)
        if row is None or row.get("visibility") != "shared":
            continue

        # 두 권한 조건을 통과한 뒤에만 문서 내용을 처리합니다.
        title, text, reference = (
            row[key] for key in ("title", "text", "reference")
        )
        title_words = terms(title)
        document_words = title_words | terms(text)

        if not all(option & document_words for option in options):
            continue

        exact_document = words <= document_words
        exact_title = len(words & title_words)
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

    matches.sort()
    return [
        {"id": identifier, "reference": reference}
        for _, _, _, identifier, reference in matches[:limit]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("query")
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
        print(json.dumps(search(data["documents"], set(ids), args.query), ensure_ascii=False))
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        parser.exit(2, "Invalid local collection.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
