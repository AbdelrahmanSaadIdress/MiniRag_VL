from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

from langchain_core.documents import Document


@dataclass
class ChunkingConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 200
    min_chunk_size: int = 50
    token_encoding: str = "cl100k_base"
    semantic_breakpoint_percentile: int = 90

    # structure-aware
    prepend_heading_path: bool = True
    detect_plain_headings: bool = True

    # hierarchical
    hierarchy_sizes: Tuple[int, ...] = (2000, 600, 200)
    hierarchy_overlap_ratio: float = 0.1

    # contextual
    contextual_max_doc_chars: int = 20000
    contextual_max_workers: int = 4
    contextual_max_context_chars: int = 400

    def __post_init__(self):
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        if not 0 < self.semantic_breakpoint_percentile < 100:
            raise ValueError("semantic_breakpoint_percentile must be between 1 and 99")
        if not 0 <= self.hierarchy_overlap_ratio < 0.5:
            raise ValueError("hierarchy_overlap_ratio must be between 0 and 0.5")
        if self.contextual_max_workers < 1:
            raise ValueError("contextual_max_workers must be at least 1")


class BaseChunker(ABC):
    name: str = "BASE"
    unit: str = "characters"
    drop_small_chunks: bool = True      # structure-aware / hierarchical turn this off

    def __init__(self, config: ChunkingConfig):
        self.config = config

    @abstractmethod
    def _split(self, documents: List[Document]) -> List[Document]:
        ...

    def split(self, documents: List[Document]) -> List[Document]:
        return self._postprocess(self._split(documents))

    def _postprocess(self, chunks: List[Document]) -> List[Document]:
        cleaned = []
        for c in chunks:
            text = c.page_content.strip()
            if text:
                c.page_content = text
                cleaned.append(c)

        if self.drop_small_chunks:
            kept = [c for c in cleaned if len(c.page_content) >= self.config.min_chunk_size]
            kept = kept or cleaned       # never drop everything (small files)
        else:
            kept = cleaned

        for i, c in enumerate(kept):
            c.metadata = {
                **c.metadata,
                "chunking_strategy": self.name,
                "chunk_index": i,
            }
        return kept