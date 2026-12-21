"""Zero-regex Markdown ATX heading section chunker for FolioLamp.

Parses headings and fenced code blocks character-by-character / line-by-line
without regular expressions (immune to ReDoS), producing FolioLamp-compatible
document records with deterministic `#section` reference anchors.
"""

import hashlib


def _is_ascii_alnum(ch: str) -> bool:
    code = ord(ch)
    return (
        (48 <= code <= 57)
        or (65 <= code <= 90)
        or (97 <= code <= 122)
    )


def slugify_anchor(heading_path: str, max_len: int = 64) -> str:
    """Create a deterministic anchor matching [a-zA-Z0-9._-]{1,80} without regex."""
    digest = hashlib.sha256(heading_path.encode("utf-8")).hexdigest()[:8]
    out = []
    has_non_ascii = False
    prev_dash = False
    for ch in heading_path.strip():
        if _is_ascii_alnum(ch):
            out.append(ch.lower())
            prev_dash = False
        elif ch in (" ", "\t", "-", "_", "/", ">", "."):
            if out and not prev_dash:
                out.append("-")
                prev_dash = True
        else:
            if ord(ch) >= 128:
                has_non_ascii = True
    base = "".join(out).strip("-")
    if not base:
        return f"sec-{digest}"
    if has_non_ascii:
        prefix = base[: max_len - 9].rstrip("-")
        return f"{prefix}-{digest}" if prefix else f"sec-{digest}"
    return base[:max_len].rstrip("-") or f"sec-{digest}"


def _parse_fence_line(line: str):
    """Return (fence_char, fence_len, rest) if line opens/closes a code fence."""
    stripped = line.lstrip(" ")
    leading_spaces = len(line) - len(stripped)
    if leading_spaces > 3 or not stripped:
        return None
    ch = stripped[0]
    if ch not in ("`", "~"):
        return None
    count = 0
    for c in stripped:
        if c == ch:
            count += 1
        else:
            break
    if count < 3:
        return None
    rest = stripped[count:].rstrip("\r\n")
    # Backtick info strings may not contain backticks (CommonMark)
    if ch == "`" and "`" in rest:
        return None
    return ch, count, rest


def _parse_atx_heading(line: str):
    """Return (level, text) if line is a CommonMark ATX heading, else None."""
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3 or not stripped.startswith("#"):
        return None
    level = 0
    while level < len(stripped) and stripped[level] == "#":
        level += 1
    if not 1 <= level <= 6:
        return None
    rest = stripped[level:]
    if rest and rest[0] not in (" ", "\t", "\r", "\n"):
        return None
    text = rest.strip()
    # Strip optional closing sequence of '#' preceded by space/tab
    if text:
        end = len(text)
        while end > 0 and text[end - 1] == "#":
            end -= 1
        if end == 0:
            text = ""
        elif end < len(text) and text[end - 1] in (" ", "\t"):
            text = text[:end].strip()
    return level, text


def _split_oversized_body(body: str, max_chunk_bytes: int) -> list[str]:
    """Split body at blank lines while keeping fenced code blocks balanced."""
    if len(body.encode("utf-8")) <= max_chunk_bytes:
        return [body]

    chunks = []
    current_lines = []
    current_bytes = 0
    open_fence = None  # (char, count, info)

    for line in body.splitlines(keepends=True):
        fence = _parse_fence_line(line)
        line_bytes = len(line.encode("utf-8"))

        is_blank = line.strip() == ""
        if (
            current_lines
            and current_bytes + line_bytes > max_chunk_bytes
            and (is_blank or open_fence is None or current_bytes > max_chunk_bytes // 2)
        ):
            if open_fence is not None:
                f_ch, f_len, f_info = open_fence
                current_lines.append(f"{f_ch * f_len}\n")
                chunks.append("".join(current_lines).strip())
                reopen = f"{f_ch * f_len}{f_info}\n"
                current_lines = [reopen]
                current_bytes = len(reopen.encode("utf-8"))
            else:
                chunks.append("".join(current_lines).strip())
                current_lines = []
                current_bytes = 0

        current_lines.append(line)
        current_bytes += line_bytes

        if fence is not None:
            f_ch, f_len, f_rest = fence
            if open_fence is None:
                open_fence = (f_ch, f_len, f_rest)
            elif open_fence[0] == f_ch and f_len >= open_fence[1] and f_rest.strip() == "":
                open_fence = None

    if current_lines:
        chunks.append("".join(current_lines).strip())
    return [c for c in chunks if c]


def chunk_markdown_sections(markdown_text: str, max_chunk_bytes: int = 4096) -> list[dict]:
    """Split Markdown into heading-scoped sections without using regex.

    Returns a list of dicts:
      {"heading_path": str, "anchor": str, "text": str}
    """
    if max_chunk_bytes < 64:
        raise ValueError("max_chunk_bytes must be >= 64")

    sections = []
    heading_stack = []  # list of (level, title)
    body_lines = []
    open_fence = None
    seen_anchors = {}

    def flush():
        raw_body = "".join(body_lines).strip()
        if not raw_body and not heading_stack:
            return
        heading_path = " > ".join(title for _, title in heading_stack) or "root"
        base_anchor = slugify_anchor(heading_path)
        parts = _split_oversized_body(raw_body, max_chunk_bytes) if raw_body else [""]
        for part_idx, part_text in enumerate(parts, start=1):
            candidate = base_anchor if len(parts) == 1 else f"{base_anchor}-p{part_idx}"
            count = seen_anchors.get(candidate, 0) + 1
            seen_anchors[candidate] = count
            anchor = candidate if count == 1 else f"{candidate}-{count}"
            sections.append(
                {
                    "heading_path": heading_path,
                    "anchor": anchor[:80],
                    "text": part_text,
                }
            )

    for line in markdown_text.splitlines(keepends=True):
        fence = _parse_fence_line(line)
        if fence is not None:
            f_ch, f_len, f_rest = fence
            if open_fence is None:
                open_fence = (f_ch, f_len)
            elif open_fence[0] == f_ch and f_len >= open_fence[1] and f_rest.strip() == "":
                open_fence = None
            body_lines.append(line)
            continue

        if open_fence is None:
            heading = _parse_atx_heading(line)
            if heading is not None:
                level, title = heading
                if body_lines or heading_stack:
                    flush()
                body_lines = []
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                if title:
                    heading_stack.append((level, title))
                continue

        body_lines.append(line)

    if body_lines or heading_stack:
        flush()
    return sections


def markdown_to_documents(
    base_id: str,
    base_reference: str,
    markdown_text: str,
    *,
    visibility: str = "shared",
    max_chunk_bytes: int = 4096,
) -> dict:
    """Convert Markdown text into FolioLamp section-level document records."""
    docs = {}
    for idx, sec in enumerate(chunk_markdown_sections(markdown_text, max_chunk_bytes=max_chunk_bytes), start=1):
        anchor = sec["anchor"]
        raw_id = f"{base_id}-{anchor}"
        if len(raw_id) <= 80 and raw_id not in docs:
            doc_id = raw_id
        else:
            suffix = hashlib.sha256(f"{raw_id}#{idx}".encode("utf-8")).hexdigest()[:8]
            prefix = raw_id[:71].rstrip("-") or "doc"
            doc_id = f"{prefix}-{suffix}"
            bump = 0
            while doc_id in docs:
                bump += 1
                suffix = hashlib.sha256(f"{raw_id}#{idx}#{bump}".encode("utf-8")).hexdigest()[:8]
                doc_id = f"{prefix}-{suffix}"
        docs[doc_id] = {
            "visibility": visibility,
            "title": sec["heading_path"],
            "text": sec["text"],
            "reference": f"{base_reference}#{anchor}",
        }
    return docs
