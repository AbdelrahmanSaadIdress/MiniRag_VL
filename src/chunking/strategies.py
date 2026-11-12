import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, List, Optional
import numpy as np

from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)

from .structure import Block, parse_blocks, split_lines, split_table
from .base import BaseChunker, ChunkingConfig
from .utils import hard_split, merge_units, split_paragraphs, split_sentences


def _new_docs(texts: List[str], source: Document) -> List[Document]:
    return [Document(page_content=t, metadata=dict(source.metadata)) for t in texts]


class FixedSizeChunker(BaseChunker):
    name = "FIXED"

    def _split(self, documents):
        splitter = CharacterTextSplitter(
            separator="",
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            length_function=len,
        )
        return splitter.split_documents(documents)


class RecursiveChunker(BaseChunker):
    name = "RECURSIVE"

    def _split(self, documents):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            length_function=len,
        )
        return splitter.split_documents(documents)


class TokenChunker(BaseChunker):
    name = "TOKEN"
    unit = "tokens"

    def _split(self, documents):
        splitter = TokenTextSplitter(
            encoding_name=self.config.token_encoding,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        return splitter.split_documents(documents)


class SentenceChunker(BaseChunker):
    name = "SENTENCE"

    def _split(self, documents):
        size, overlap = self.config.chunk_size, self.config.chunk_overlap
        out = []
        for doc in documents:
            units = []
            for sentence in split_sentences(doc.page_content):
                units.extend(hard_split(sentence, size) if len(sentence) > size else [sentence])
            out.extend(_new_docs(merge_units(units, size, overlap, " "), doc))
        return out


class ParagraphChunker(BaseChunker):
    name = "PARAGRAPH"

    def _split(self, documents):
        size, overlap = self.config.chunk_size, self.config.chunk_overlap
        out = []
        for doc in documents:
            units = []
            for para in split_paragraphs(doc.page_content):
                units.extend(hard_split(para, size) if len(para) > size else [para])
            out.extend(_new_docs(merge_units(units, size, overlap, "\n\n"), doc))
        return out


class MarkdownChunker(BaseChunker):
    name = "MARKDOWN"
    HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]

    def _split(self, documents):
        header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.HEADERS, strip_headers=False
        )
        size_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        out = []
        for doc in documents:
            sections = header_splitter.split_text(doc.page_content)
            for s in sections:
                s.metadata = {**doc.metadata, **s.metadata}   # keep h1/h2/h3
            out.extend(size_splitter.split_documents(sections))
        return out


class SemanticChunker(BaseChunker):
    """Start a new chunk where the meaning shifts between neighbouring sentences.
    Makes one embedding call per sentence, so it is slower and costs more."""
    name = "SEMANTIC"

    def __init__(self, config: ChunkingConfig, embed_fn: Callable[[str], list]):
        super().__init__(config)
        self.embed_fn = embed_fn

    def _embed(self, text: str):
        vector = self.embed_fn(text)
        if not vector:
            raise RuntimeError("Embedding failed during semantic chunking")
        return vector

    def _group(self, sentences: List[str]) -> List[str]:
        vecs = np.array([self._embed(s) for s in sentences], dtype=float)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12

        # distance between sentence i and i+1
        distances = 1.0 - (vecs[:-1] * vecs[1:]).sum(axis=1)
        threshold = np.percentile(distances, self.config.semantic_breakpoint_percentile)

        groups, current = [], [sentences[0]]
        for sentence, dist in zip(sentences[1:], distances):
            current_len = sum(len(s) for s in current)
            if dist > threshold and current_len >= self.config.min_chunk_size:
                groups.append(" ".join(current))
                current = []
            current.append(sentence)
        groups.append(" ".join(current))
        return groups

    def _split(self, documents):
        size, overlap = self.config.chunk_size, self.config.chunk_overlap
        out = []
        for doc in documents:
            sentences = split_sentences(doc.page_content)
            groups = self._group(sentences) if len(sentences) > 1 else [doc.page_content]

            texts = []
            for g in groups:
                texts.extend(hard_split(g, size, overlap) if len(g) > size else [g])
            out.extend(_new_docs(texts, doc))
        return out
    
# ───────────────────────── STRUCTURE-AWARE ─────────────────────────

@dataclass
class _Section:
    path: List[str]
    level: int
    heading: Optional[Block] = None
    blocks: List[Block] = field(default_factory=list)


class StructureAwareChunker(BaseChunker):
    """Splits on document structure: sections first, then blocks (paragraph,
    list, table, code). Tables and code stay whole unless they exceed the
    size limit. Overlap is not used: structure boundaries replace it."""
    name = "STRUCTURE_AWARE"
    drop_small_chunks = False

    def _sections(self, documents) -> List[_Section]:
        sections, stack = [], []
        current = _Section(path=[], level=0)

        for doc in documents:
            page = doc.metadata.get("page")
            for block in parse_blocks(doc.page_content, self.config.detect_plain_headings):
                block.page = page
                if block.kind == "heading":
                    if current.heading is not None or current.blocks:
                        sections.append(current)
                    while stack and stack[-1][0] >= block.level:
                        stack.pop()
                    stack.append((block.level, block.text))
                    current = _Section(
                        path=[t for _, t in stack], level=block.level, heading=block
                    )
                else:
                    current.blocks.append(block)

        if current.heading is not None or current.blocks:
            sections.append(current)
        return sections

    def _fit(self, block: Block, budget: int) -> List[str]:
        if len(block.text) <= budget:
            return [block.text]

        if block.kind == "table":
            parts = split_table(block.text, budget)
        elif block.kind in ("code", "list"):
            parts = split_lines(block.text, budget)
        else:
            units = []
            for s in split_sentences(block.text):
                units.extend(hard_split(s, budget) if len(s) > budget else [s])
            parts = merge_units(units, budget, 0, " ")

        out = []
        for p in parts:
            out.extend(hard_split(p, budget) if len(p) > budget else [p])
        return out

    def _split(self, documents):
        if not documents:
            return []
        size = self.config.chunk_size
        base_meta = {k: v for k, v in documents[0].metadata.items() if k != "page"}
        sections = self._sections(documents)
        out = []

        for idx, sec in enumerate(sections):
            body = list(sec.blocks)
            if not body:
                # heading with no body: skip it if a child section follows
                # (it is already part of the child's heading path)
                nxt = sections[idx + 1] if idx + 1 < len(sections) else None
                if nxt and len(nxt.path) > len(sec.path) and nxt.path[:len(sec.path)] == sec.path:
                    continue
                if sec.heading:
                    body = [sec.heading]
            elif sec.heading and not self.config.prepend_heading_path:
                body.insert(0, sec.heading)
            if not body:
                continue

            prefix = f"[{' > '.join(sec.path)}]\n" if (self.config.prepend_heading_path and sec.path) else ""
            budget = max(size - len(prefix), size // 2)

            pieces = []   # (text, page, kind)
            for b in body:
                for part in self._fit(b, budget):
                    pieces.append((part, b.page, b.kind))

            groups, cur, cur_len = [], [], 0
            for piece in pieces:
                add = len(piece[0]) + (2 if cur else 0)
                if cur and cur_len + add > budget:
                    groups.append(cur)
                    cur, cur_len, add = [], 0, len(piece[0])
                cur.append(piece)
                cur_len += add
            if cur:
                groups.append(cur)

            for g in groups:
                meta = {
                    **base_meta,
                    "heading_path": " > ".join(sec.path),
                    "section_level": sec.level,
                    "block_types": sorted({kind for _, _, kind in g}),
                }
                pages = [p for _, p, _ in g if p is not None]
                if pages:
                    meta["page_start"], meta["page_end"] = min(pages) + 1, max(pages) + 1  # 1-based

                text = prefix + "\n\n".join(t for t, _, _ in g)
                out.append(Document(page_content=text, metadata=meta))
        return out


# ───────────────────────── HIERARCHICAL ─────────────────────────

class HierarchicalChunker(BaseChunker):
    """Multi-resolution tree: e.g. 2000 -> 600 -> 200 characters.
    Every node is returned (parents and leaves) with links:
      node_id, parent_id, ancestor_ids (nearest first), level, is_leaf.
    Only leaves are embedded; parents are used to expand context at answer time."""
    name = "HIERARCHICAL"
    drop_small_chunks = False

    def __init__(self, config: ChunkingConfig):
        super().__init__(config)
        sizes = list(config.hierarchy_sizes)
        if len(sizes) < 2:
            raise ValueError("Hierarchical chunking needs at least 2 levels, e.g. 2000,600,200")
        if sizes[-1] <= 0 or any(a <= b for a, b in zip(sizes, sizes[1:])):
            raise ValueError("Hierarchy sizes must be positive and strictly decreasing")
        self.sizes = sizes

        leaf_overlap = int(sizes[-1] * config.hierarchy_overlap_ratio)
        self.splitters = [
            RecursiveCharacterTextSplitter(
                chunk_size=size,
                chunk_overlap=leaf_overlap if lvl == len(sizes) - 1 else 0,
            )
            for lvl, size in enumerate(sizes)
        ]

    def _build(self, text, level, ancestors, base_meta, out):
        last = len(self.sizes) - 1
        for piece in self.splitters[level].split_text(text):
            piece = piece.strip()
            if not piece:
                continue

            # a piece that already fits the next level becomes a leaf itself
            is_leaf = level == last or len(piece) <= self.sizes[level + 1]
            node_id = uuid.uuid4().hex[:16]
            out.append(Document(
                page_content=piece,
                metadata={
                    **base_meta,
                    "node_id": node_id,
                    "parent_id": ancestors[0] if ancestors else None,
                    "ancestor_ids": list(ancestors),
                    "level": level,
                    "is_leaf": is_leaf,
                },
            ))
            if not is_leaf:
                self._build(piece, level + 1, [node_id] + ancestors, base_meta, out)

    def _split(self, documents):
        out = []
        for doc in documents:
            self._build(doc.page_content, 0, [], dict(doc.metadata), out)
        return out


# ───────────────────────── CONTEXTUAL ─────────────────────────

CONTEXT_PROMPT = """<document>
{doc}
</document>

Here is a chunk taken from the document above:
<chunk>
{chunk}
</chunk>

Write a short context (one or two sentences) that situates this chunk within the
overall document, so that the chunk can be found by a search query.
Write it in the same language as the document.
Answer with the context only, with no preamble."""


class ContextualChunker(BaseChunker):
    """Wraps any chunker. For every leaf chunk an LLM writes a short note that
    situates it in the whole document; the note is prepended to the chunk text
    (so it is embedded and searched) and kept in metadata['context']."""

    def __init__(self, inner: BaseChunker, generate_fn: Callable[[str], Optional[str]]):
        super().__init__(inner.config)
        self.inner = inner
        self.generate_fn = generate_fn
        self.name = f"CONTEXTUAL+{inner.name}"
        self.unit = inner.unit
        self.logger = logging.getLogger(__name__)

    def _split(self, documents):
        return self.inner.split(documents)

    def _window(self, chunk_text: str, whole: str) -> str:
        limit = self.config.contextual_max_doc_chars
        if len(whole) <= limit:
            return whole
        probe = max(chunk_text.splitlines() or [""], key=len)[:100]
        pos = whole.find(probe) if probe else -1
        if pos < 0:
            return whole[:limit]
        start = max(0, pos - limit // 2)
        return whole[start:start + limit]

    def _context_for(self, chunk_text: str, whole: str) -> Optional[str]:
        prompt = CONTEXT_PROMPT.format(doc=self._window(chunk_text, whole), chunk=chunk_text)
        try:
            ctx = self.generate_fn(prompt)
        except Exception as e:
            self.logger.warning("Contextualization failed for one chunk: %s", e)
            return None
        if not ctx:
            return None
        return " ".join(ctx.split())[: self.config.contextual_max_context_chars]

    def split(self, documents):
        chunks = self.inner.split(documents)
        whole = "\n\n".join(d.page_content for d in documents)
        targets = [c for c in chunks if c.metadata.get("is_leaf", True)]
        self.logger.info("Contextualizing %d chunks with %d workers",
                        len(targets), self.config.contextual_max_workers)
        with ThreadPoolExecutor(max_workers=self.config.contextual_max_workers) as pool:
            contexts = list(pool.map(lambda c: self._context_for(c.page_content, whole), targets))
        failed = sum(1 for ctx in contexts if not ctx)
        if targets and failed == len(targets):
            raise RuntimeError(
                "Contextualization failed for every chunk, check the generation client / API key"
            )
        if failed:
            self.logger.warning("%d of %d chunks were kept without context", failed, len(targets))

        print("==="*50)
        for chunk, ctx in zip(targets, contexts):
            if ctx:
                chunk.metadata["context"] = ctx
                chunk.page_content = f"{ctx}\n\n{chunk.page_content}"
        for chunk in chunks:
            chunk.metadata["chunking_strategy"] = self.name
        return chunks