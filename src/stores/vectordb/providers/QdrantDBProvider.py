import logging
import uuid
from typing import List, Optional

from qdrant_client import AsyncQdrantClient, models

from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import DistanceMethodEnums
from ..RetrievedDocument import RetrievedDocument


class QdrantDBProvider(VectorDBInterface):
    """Qdrant provider built on AsyncQdrantClient.

    Two modes:
      - server mode: pass `url` (and optionally `api_key`). Calls are truly
        non-blocking network requests. Recommended.
      - local mode: no `url`, data is stored in `db_path`. Convenient for
        development, but it is a single-process store.
    """

    def __init__(self, db_path: str, distance_method: str,
                 url: Optional[str] = None, api_key: Optional[str] = None):
        self.client: Optional[AsyncQdrantClient] = None
        self.db_path = db_path
        self.url = url
        self.api_key = api_key
        self.logger = logging.getLogger("uvicorn.error")

        method = (distance_method or "").lower()      # accept "COSINE" and "cosine"
        if method == DistanceMethodEnums.COSINE.value:
            self.distance_method = models.Distance.COSINE
        elif method == DistanceMethodEnums.DOT.value:
            self.distance_method = models.Distance.DOT
        else:
            raise ValueError(
                f"Unsupported distance method '{distance_method}' for Qdrant. "
                f"Use '{DistanceMethodEnums.COSINE.value}' or '{DistanceMethodEnums.DOT.value}'."
            )

    def _require_client(self) -> AsyncQdrantClient:
        if self.client is None:
            raise RuntimeError("QdrantDBProvider is not connected. Call connect() first.")
        return self.client

    # ───────────────────────────── lifecycle ─────────────────────────────

    async def connect(self) -> None:
        if self.url:
            self.client = AsyncQdrantClient(url=self.url, api_key=self.api_key)
            await self.client.get_collections()     # fail fast if the server is unreachable
            self.logger.info("Connected to Qdrant server at: %s", self.url)
        else:
            self.client = AsyncQdrantClient(path=self.db_path)
            self.logger.info("Connected to local Qdrant at path: %s", self.db_path)

    async def disconnect(self) -> None:
        if self.client is not None:
            await self.client.close()
            self.client = None
            self.logger.info("Disconnected from Qdrant")

    # ───────────────────────────── collections ─────────────────────────────

    async def is_collection_existed(self, collection_name: str) -> bool:
        return await self._require_client().collection_exists(collection_name=collection_name)

    async def list_all_collections(self) -> List:
        response = await self._require_client().get_collections()
        return response.collections

    async def get_collection_info(self, collection_name: str) -> Optional[dict]:
        if not await self.is_collection_existed(collection_name):
            self.logger.warning("Collection '%s' does not exist.", collection_name)
            return None
        return await self._require_client().get_collection(collection_name=collection_name)

    async def delete_collection(self, collection_name: str) -> bool:
        if not await self.is_collection_existed(collection_name):
            self.logger.warning("Collection '%s' does not exist. Cannot delete.", collection_name)
            return False
        await self._require_client().delete_collection(collection_name=collection_name)
        self.logger.info("Collection '%s' deleted.", collection_name)
        return True

    async def create_collection(self, collection_name: str,
                                embedding_size: int,
                                do_reset: bool = False) -> bool:
        if do_reset:
            await self.delete_collection(collection_name)

        if not await self.is_collection_existed(collection_name):
            await self._require_client().create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_size,
                    distance=self.distance_method,
                ),
            )
            self.logger.info("Collection '%s' created.", collection_name)
        return True

    # ───────────────────────────── inserts ─────────────────────────────

    async def insert_one(self, collection_name: str, text: str, vector: list,
                        metadata: dict = None,
                        record_id: str = None) -> bool:
        if not await self.is_collection_existed(collection_name):
            self.logger.error("Cannot insert into non-existent collection: %s", collection_name)
            return False

        point = models.PointStruct(
            id=record_id if record_id is not None else str(uuid.uuid4()),
            vector=vector,
            payload={"text": text, "metadata": metadata},
        )
        try:
            await self._require_client().upsert(
                collection_name=collection_name, points=[point], wait=True,
            )
        except Exception:
            self.logger.exception("Error while inserting a record")
            return False
        return True

    async def insert_many(self, collection_name: str, texts: list,
                        vectors: list, metadata: list = None, chunk_ids: list = None,
                        record_ids: list = None, batch_size: int = 50):
        if len(vectors) != len(texts):
            self.logger.error("texts (%d) and vectors (%d) have different lengths",
                            len(texts), len(vectors))
            return False

        metadata = metadata if metadata is not None else [None] * len(texts)
        record_ids = record_ids if record_ids is not None else [None] * len(texts)
        chunk_ids = chunk_ids if chunk_ids is not None else [None] * len(texts)

        if len(metadata) != len(texts) or len(record_ids) != len(texts):
            self.logger.error("metadata / record_ids length does not match texts")
            return False

        if not await self.is_collection_existed(collection_name):
            self.logger.error("Cannot insert into non-existent collection: %s", collection_name)
            return False

        # Qdrant point ids must be unsigned integers or UUID strings
        points = [
            models.PointStruct(
                id=record_ids[i] if record_ids[i] is not None else str(uuid.uuid4()),
                vector=vectors[i],
                payload={"text": texts[i], "metadata": metadata[i], "chunk_id": chunk_ids[i]},
            )
            for i in range(len(texts))
        ]

        client = self._require_client()
        try:
            for start in range(0, len(points), batch_size):
                await client.upsert(
                    collection_name=collection_name,
                    points=points[start:start + batch_size],
                    wait=True,
                )
        except Exception:
            self.logger.exception("Error while inserting a batch")
            return False
        return True

    # ───────────────────────────── search ─────────────────────────────

    async def search_by_vector(self, collection_name: str, vector: list,
                            limit: int = 5,
                            score_threshold: Optional[float] = None
                            ) -> List[RetrievedDocument]:
        if not await self.is_collection_existed(collection_name):
            self.logger.warning("Collection '%s' does not exist.", collection_name)
            return []

        response = await self._require_client().query_points(
            collection_name=collection_name,
            query=vector,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )

        return [
            RetrievedDocument(
                text=(point.payload or {}).get("text", ""),
                score=point.score,
                metadata=(point.payload or {}).get("metadata", ""),
                chunk_id=(point.payload or {}).get("chunk_id", "")
            )
            for point in response.points
        ]

    async def delete_by_chunk_ids(self, collection_name: str, chunk_ids: list) -> int:
        if not chunk_ids or not await self.is_collection_existed(collection_name):
            return 0
        await self._require_client().delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(points=chunk_ids),
            wait=True,
        )
        return len(chunk_ids)