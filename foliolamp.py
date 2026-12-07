"""Search a caller-approved local collection and return references."""

import argparse
import json
from pathlib import Path
import re
import unicodedata

MAX_BYTES = 262144
MAX_TERMS = 12


def terms(value):
    folded = unicodedata.normalize("NFKC", value).casefold()
    return set(re.findall(r"[^\W_]{2,}", folded))


def search(documents, allowed_ids, query, limit=3):
    words = terms(query)
    if not words or len(words) > MAX_TERMS or not 1 <= limit <= 3:
        return []
    matches = []
    for identifier in sorted(allowed_ids):
        row = documents.get(identifier)
        if row is None or row.get("visibility") != "shared":
            continue
        title, text, reference = (row[key] for key in ("title", "text", "reference"))
        if words <= terms(title + " " + text):
            matches.append((-(len(words & terms(title))), identifier, reference))
    matches.sort()
    return [{"id": identifier, "reference": reference} for _, identifier, reference in matches[:limit]]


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
