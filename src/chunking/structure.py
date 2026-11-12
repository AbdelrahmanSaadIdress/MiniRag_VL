import re
from dataclasses import dataclass
from typing import List, Optional

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_ATX_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_LIST_RE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+\S")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")

# heading heuristics for plain text / PDF extraction
_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)+[.)]?\s+\S")        # 1.2 Title
_KEYWORD_HEADING_RE = re.compile(
    r"^(chapter|section|part|appendix|الفصل|الباب|القسم|الجزء)\b", re.IGNORECASE
)
_SENTENCE_END = (".", ",", ";", ":", "!", "?", "؟", "،", "؛")


@dataclass
class Block:
    kind: str                 # heading | paragraph | list | table | code
    text: str
    level: int = 0            # headings only
    page: Optional[int] = None


def _plain_heading_level(line: str) -> int:
    s = line.strip()
    if not s or len(s) > 80 or s.endswith(_SENTENCE_END):
        return 0
    if _NUMBERED_HEADING_RE.match(s):
        return min(s.split()[0].rstrip(".)").count(".") + 1, 6)
    if _KEYWORD_HEADING_RE.match(s):
        return 1
    letters = [c for c in s if c.isalpha()]
    if len(letters) >= 3 and s.isupper() and len(s.split()) <= 8:
        return 1
    return 0


def parse_blocks(text: str, detect_plain_headings: bool = True) -> List[Block]:
    lines = text.splitlines()
    n = len(lines)
    blocks: List[Block] = []
    para: List[str] = []
    i = 0

    def flush():
        if para:
            blocks.append(Block("paragraph", "\n".join(para).strip()))
            para.clear()

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            flush()
            i += 1
            continue

        fence = _FENCE_RE.match(line)
        if fence:
            flush()
            marker, code = fence.group(1), [line]
            i += 1
            while i < n:
                code.append(lines[i])
                closed = lines[i].strip().startswith(marker)
                i += 1
                if closed:
                    break
            blocks.append(Block("code", "\n".join(code)))
            continue

        atx = _ATX_RE.match(stripped)
        if atx:
            flush()
            blocks.append(Block("heading", atx.group(2).strip(), level=len(atx.group(1))))
            i += 1
            continue

        if _TABLE_ROW_RE.match(line):
            flush()
            rows = []
            while i < n and _TABLE_ROW_RE.match(lines[i]):
                rows.append(lines[i].rstrip())
                i += 1
            blocks.append(Block("table", "\n".join(rows)))
            continue

        if _LIST_RE.match(line):
            flush()
            items = [line.rstrip()]
            i += 1
            while i < n and lines[i].strip() and (
                _LIST_RE.match(lines[i]) or lines[i][:1].isspace()
            ):
                items.append(lines[i].rstrip())
                i += 1
            blocks.append(Block("list", "\n".join(items)))
            continue

        if detect_plain_headings and not para:
            level = _plain_heading_level(stripped)
            prev_blank = i == 0 or not lines[i - 1].strip()
            next_blank = i == n - 1 or not lines[i + 1].strip()
            if level and prev_blank and next_blank:
                blocks.append(Block("heading", stripped, level=level))
                i += 1
                continue

        para.append(line.rstrip())
        i += 1

    flush()
    return blocks


def split_table(text: str, max_size: int) -> List[str]:
    """Split a markdown table by rows, repeating the header in every part."""
    if len(text) <= max_size:
        return [text]
    rows = text.split("\n")
    head_len = 2 if len(rows) > 1 and _TABLE_SEP_RE.match(rows[1]) else 1
    header, body = "\n".join(rows[:head_len]), rows[head_len:]

    parts, current = [], []
    for row in body:
        candidate = "\n".join([header] + current + [row])
        if current and len(candidate) > max_size:
            parts.append("\n".join([header] + current))
            current = []
        current.append(row)
    if current:
        parts.append("\n".join([header] + current))
    return parts or [text]


def split_lines(text: str, max_size: int) -> List[str]:
    """Greedy split on line boundaries (used for code blocks and lists)."""
    parts, current, size = [], [], 0
    for line in text.split("\n"):
        add = len(line) + (1 if current else 0)
        if current and size + add > max_size:
            parts.append("\n".join(current))
            current, size, add = [], 0, len(line)
        current.append(line)
        size += add
    if current:
        parts.append("\n".join(current))
    return parts