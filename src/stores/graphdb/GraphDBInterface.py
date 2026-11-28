from abc import ABC, abstractmethod
from typing import List, Optional


class GraphDBInterface(ABC):
    """Async contract for every graph backend."""

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def disconnect(self) -> None: ...

    @abstractmethod
    async def ensure_schema(self) -> None: ...

    @abstractmethod
    async def upsert_graph(self, project_id: str, chunk_id: int, asset_id: int,
                        entities: list, relations: list) -> None:
        """Store one chunk with its entities and relations."""

    @abstractmethod
    async def search(self, project_id: str, query: str,
                    seed_chunk_ids: Optional[list] = None,
                    max_hops: int = 2, limit: int = 20) -> List[dict]:
        """Return [{"chunk_id": int, "score": float, "entities": int}, ...],
        best first."""

    @abstractmethod
    async def delete_by_asset(self, project_id: str, asset_id: int) -> int: ...

    @abstractmethod
    async def delete_project(self, project_id: str) -> int: ...