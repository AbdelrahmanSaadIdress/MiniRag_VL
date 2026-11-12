from typing import Callable, Optional

from .base import BaseChunker, ChunkingConfig
from .enums import ChunkingStrategyEnums as S
from .strategies import (
    FixedSizeChunker, RecursiveChunker, TokenChunker, SentenceChunker,
    ParagraphChunker, MarkdownChunker, SemanticChunker,
    StructureAwareChunker, HierarchicalChunker, ContextualChunker,
)

_REGISTRY = {
    S.FIXED.value: FixedSizeChunker,
    S.RECURSIVE.value: RecursiveChunker,
    S.TOKEN.value: TokenChunker,
    S.SENTENCE.value: SentenceChunker,
    S.PARAGRAPH.value: ParagraphChunker,
    S.MARKDOWN.value: MarkdownChunker,
    S.SEMANTIC.value: SemanticChunker,
    S.STRUCTURE_AWARE.value: StructureAwareChunker,
    S.HIERARCHICAL.value: HierarchicalChunker,
}


def parse_sizes(value) -> tuple:
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    return tuple(int(v) for v in str(value).replace(" ", "").split(",") if v)


class ChunkerFactory:
    def __init__(self, settings,
                embed_fn: Optional[Callable] = None,
                generate_fn: Optional[Callable] = None):
        self.settings = settings
        self.embed_fn = embed_fn
        self.generate_fn = generate_fn

    def available(self) -> list:
        s = self.settings
        items = []
        for name, cls in _REGISTRY.items():
            tokens = cls.unit == "tokens"
            item = {
                "name": name,
                "unit": cls.unit,
                "default_size": s.TOKEN_CHUNK_SIZE if tokens else s.CHUNK_SIZE,
                "default_overlap": s.TOKEN_CHUNK_OVERLAP if tokens else s.CHUNK_OVERLAP,
            }
            if name == S.HIERARCHICAL.value:
                item["hierarchy_sizes"] = list(parse_sizes(s.HIERARCHY_CHUNK_SIZES))
            items.append(item)
        items.append({
            "name": S.CONTEXTUAL.value,
            "requires_llm": True,
            "base_strategy": s.CONTEXTUAL_BASE_STRATEGY,
        })
        return items

    def create(self, strategy: Optional[str] = None,
                chunk_size: Optional[int] = None,
                chunk_overlap: Optional[int] = None,
                hierarchy_sizes: Optional[list] = None,
                base_strategy: Optional[str] = None) -> BaseChunker:
        s = self.settings
        name = (strategy or s.CHUNKING_STRATEGY).upper()

        if name == S.CONTEXTUAL.value:
            if self.generate_fn is None:
                raise ValueError("CONTEXTUAL chunking needs a generation client")
            base = (base_strategy or s.CONTEXTUAL_BASE_STRATEGY).upper()
            if base == S.CONTEXTUAL.value:
                raise ValueError("CONTEXTUAL cannot wrap itself")
            inner = self.create(strategy=base, chunk_size=chunk_size,
                                chunk_overlap=chunk_overlap, hierarchy_sizes=hierarchy_sizes)
            return ContextualChunker(inner, self.generate_fn)

        if name not in _REGISTRY:
            options = ", ".join(list(_REGISTRY) + [S.CONTEXTUAL.value])
            raise ValueError(f"Unsupported chunking strategy '{name}'. Options: {options}")
        cls = _REGISTRY[name]
        tokens = cls.unit == "tokens"
        default_size = s.TOKEN_CHUNK_SIZE if tokens else s.CHUNK_SIZE
        default_overlap = s.TOKEN_CHUNK_OVERLAP if tokens else s.CHUNK_OVERLAP

        config = ChunkingConfig(
            chunk_size=chunk_size if chunk_size is not None else default_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else default_overlap,
            min_chunk_size=s.MIN_CHUNK_SIZE,
            token_encoding=s.TOKEN_ENCODING_NAME,
            semantic_breakpoint_percentile=s.SEMANTIC_BREAKPOINT_PERCENTILE,
            prepend_heading_path=s.STRUCTURE_PREPEND_HEADING_PATH,
            detect_plain_headings=s.STRUCTURE_DETECT_PLAIN_HEADINGS,
            hierarchy_sizes=parse_sizes(hierarchy_sizes or s.HIERARCHY_CHUNK_SIZES),
            hierarchy_overlap_ratio=s.HIERARCHY_OVERLAP_RATIO,
            contextual_max_doc_chars=s.CONTEXTUAL_MAX_DOC_CHARS,
            contextual_max_workers=s.CONTEXTUAL_MAX_WORKERS,
            contextual_max_context_chars=s.CONTEXTUAL_MAX_CONTEXT_CHARS,
        )

        if name == S.SEMANTIC.value:
            if self.embed_fn is None:
                raise ValueError("SEMANTIC chunking needs an embedding client")
            return cls(config, self.embed_fn)
        return cls(config)