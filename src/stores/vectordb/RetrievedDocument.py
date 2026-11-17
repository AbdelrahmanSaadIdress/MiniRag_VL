from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RetrievedDocument:
    """What every vector DB provider returns from search_by_vector.
    The RAG controller only knows this type, never a provider's native response."""
    text: str
    score: float
    metadata: dict = field(default_factory=dict)
    chunk_id: Optional[str] = None
