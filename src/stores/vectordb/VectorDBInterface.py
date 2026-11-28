from abc import ABC, abstractmethod
from typing import List, Optional

from .RetrievedDocument import RetrievedDocument


class VectorDBInterface(ABC):
    """Every provider implements the same ASYNC contract.
    Callers always `await` these methods, whichever backend is configured."""

    @abstractmethod
    async def connect(self) -> None:
        ...

    @abstractmethod
    async def disconnect(self) -> None:
        ...

    @abstractmethod
    async def is_collection_existed(self, collection_name: str) -> bool:
        ...

    @abstractmethod
    async def list_all_collections(self) -> List:
        ...

    @abstractmethod
    async def get_collection_info(self, collection_name: str) -> Optional[dict]:
        """Return info about the collection, or None if it does not exist."""

    @abstractmethod
    async def delete_collection(self, collection_name: str) -> bool:
        """Return True if a collection was deleted."""

    @abstractmethod
    async def create_collection(self, collection_name: str,
                                embedding_size: int,
                                do_reset: bool = False) -> bool:
        ...

    @abstractmethod
    async def insert_one(self, collection_name: str, text: str, vector: list,
                        metadata: dict = None,
                        record_id: str = None) -> bool:
        ...

    @abstractmethod
    async def insert_many(self, collection_name: str, texts: list,
                        vectors: list, metadata: list = None,
                        record_ids: list = None, batch_size: int = 50) -> bool:
        ...

    @abstractmethod
    async def delete_by_chunk_ids(self, collection_name: str, chunk_ids: list) -> int: ...

    @abstractmethod
    async def search_by_vector(self, collection_name: str, vector: list,
                            limit: int = 5,
                            score_threshold: Optional[float] = None
                            ) -> List[RetrievedDocument]:
        """Return the best matches, most similar first. [] when nothing matches."""