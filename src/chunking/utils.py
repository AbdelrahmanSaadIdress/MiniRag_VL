import re
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter

# ".", "!", "?" and the Arabic question mark, followed by whitespace
_SENTENCE_RE = re.compile(r"(?<=[.!?؟])\s+|\n{2,}")
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text) if s and s.strip()]


def split_paragraphs(text: str) -> List[str]:
    return [p.strip() for p in _PARAGRAPH_RE.split(text) if p and p.strip()]


def hard_split(text: str, max_size: int, overlap: int = 0) -> List[str]:
    """Fallback for a single unit that is larger than max_size."""
    return RecursiveCharacterTextSplitter(
        chunk_size=max_size, chunk_overlap=overlap
    ).split_text(text)


def merge_units(units: List[str], max_size: int, overlap: int, joiner: str = " ") -> List[str]:
    """Greedily pack units (sentences/paragraphs) into chunks of <= max_size chars,
    carrying whole trailing units forward as overlap."""

    def size(parts):
        return sum(len(p) for p in parts) + len(joiner) * max(len(parts) - 1, 0)

    chunks, current = [], []
    for unit in units:
        if current and size(current + [unit]) > max_size:
            chunks.append(joiner.join(current))

            tail = []
            for u in reversed(current):
                if size([u] + tail) > overlap:
                    break
                tail.insert(0, u)

            current = tail
            while current and size(current + [unit]) > max_size:
                current.pop(0)

        current.append(unit)

    if current:
        chunks.append(joiner.join(current))
    return chunks

def pick_ancestor_id(metadata: dict, levels_up: int):
    """ancestor_ids is ordered nearest-first: [parent, grandparent, ...]."""
    ancestors = (metadata or {}).get("ancestor_ids") or []
    if levels_up <= 0 or not ancestors:
        return None
    return ancestors[min(levels_up, len(ancestors)) - 1]