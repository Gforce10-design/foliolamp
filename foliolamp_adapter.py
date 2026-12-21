"""Versioned search-only adapter shared by the public clients."""

import argparse
import json
from pathlib import Path
import re
from typing import Protocol, TypedDict

from foliolamp import MAX_BYTES, search
from foliolamp_sqlite import SqliteCollection


_IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}")
_REFERENCE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._/-]{0,159}(?:#[a-zA-Z0-9._-]{1,80})?")


class Reference(TypedDict):
    id: str
    reference: str


class ReadAdapter(Protocol):
    def search(self, query: str, limit: int) -> list[Reference]:
        """Search only the records this adapter has already authorized."""


def allowed_reference(row):
    identifier = row["id"]
    reference = row["reference"]
    return (_IDENTIFIER.fullmatch(identifier) and _REFERENCE.fullmatch(reference)
            and not {".", "..", ""}.intersection(reference.split("#", 1)[0].split("/")))


class JsonCollection:
    """A local catalog chosen by the host before it accepts any query."""

    def __init__(
        self,
        collection: Path,
        *,
        typo_fallback: bool = False,
        select_rare_terms: bool = False,
        split_identifiers: bool = False,
        fusion: str = "rrf",
    ):
        self.collection = collection
        self.typo_fallback = typo_fallback
        self.select_rare_terms = select_rare_terms
        self.split_identifiers = split_identifiers
        self.fusion = fusion

    def search(self, query: str, limit: int) -> list[Reference]:
        with self.collection.open("rb") as file:
            raw = file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError("collection is too large")
        data = json.loads(raw)
        ids = data["allowed_ids"]
        if not isinstance(ids, list) or not all(isinstance(key, str) for key in ids):
            raise ValueError("invalid allow list")
        return search(
            data["documents"],
            set(ids),
            query,
            limit,
            typo_fallback=self.typo_fallback,
            select_rare_terms=self.select_rare_terms,
            split_identifiers=self.split_identifiers,
            fusion=self.fusion,
        )


def reply(status, references=()):
    return {"version": 1, "operation": "search", "status": status, "references": list(references)}


def find(adapter: ReadAdapter, query: str, limit: int = 3):
    if (not isinstance(query, str) or not query.strip() or len(query.encode()) > 1024
            or type(limit) is not int or not 1 <= limit <= 3):
        return reply("invalid_request")
    try:
        rows = adapter.search(query, limit)
        if len(rows) > limit:
            return reply("unavailable")
        references = []
        seen = set()
        for row in rows:
            if not allowed_reference(row):
                return reply("unavailable")
            identifier = row["id"]
            if identifier not in seen:
                references.append({"id": identifier, "reference": row["reference"]})
                seen.add(identifier)
    except PermissionError:
        return reply("access_denied")
    except (OSError, AttributeError, KeyError, TypeError, ValueError):
        return reply("unavailable")
    return reply("ok" if references else "no_results", references)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(find(JsonCollection(args.collection), args.query, args.limit), ensure_ascii=False))


__all__ = [
    "JsonCollection",
    "ReadAdapter",
    "Reference",
    "SqliteCollection",
    "allowed_reference",
    "find",
    "reply",
]


if __name__ == "__main__":
    raise SystemExit(main())
