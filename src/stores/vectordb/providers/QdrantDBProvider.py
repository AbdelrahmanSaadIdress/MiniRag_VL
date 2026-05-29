from typing import List
import uuid

from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import DistanceMethodEnums

import logging
from qdrant_client import QdrantClient, models
class QdrantDBProvider(VectorDBInterface):

    def __init__(self, db_path: str, distance_method: str):

        self.client = None
        self.db_path = db_path
        self.distance_method = None

        if distance_method == DistanceMethodEnums.COSINE.value:
            self.distance_method = models.Distance.COSINE
        elif distance_method == DistanceMethodEnums.DOT.value:
            self.distance_method = models.Distance.DOT

        self.logger = logging.getLogger(__name__)

    def connect(self):
        self.client = QdrantClient(path=self.db_path)
        self.logger.info("Connected to QdrantDB at path: %s", self.db_path)

    def disconnect(self):
        if self.client:
            self.client.close()
            self.logger.info("Disconnected from QdrantDB")

    def is_collection_existed(self, collection_name: str) -> bool:
        return self.client.collection_exists(collection_name)

    def list_all_collections(self) -> List:
        return self.client.get_collections().collections

    def get_collection_info(self, collection_name: str) -> dict:
        if not self.is_collection_existed(collection_name):
            self.logger.warning("Collection '%s' does not exist.", collection_name)
            return None            
        
        return self.client.get_collection(collection_name)

    def delete_collection(self, collection_name: str):
        if not self.is_collection_existed(collection_name):
            self.logger.warning("Collection '%s' does not exist. Cannot delete.", collection_name)
            return None
        self.client.delete_collection(collection_name)
        return f"Collection '{collection_name}' deleted successfully."

    def create_collection(self, collection_name: str, 
                                embedding_size: int,
                                do_reset: bool = False):
        if self.is_collection_existed(collection_name):
            if do_reset:
                self.delete_collection(collection_name)
        
        if not self.is_collection_existed(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_size,          # embedding dimension
                    distance=self.distance_method
                ),
            )
            return f"Collection '{collection_name}' created successfully."
        return True    

    def insert_one(self, collection_name: str, text: str, vector: list,
                        metadata: dict = None, 
                        record_id: str = None):
        
        if not self.is_collection_existed(collection_name):
            self.logger.error(f"Can not insert new record to non-existed collection: {collection_name}")
            return False

        if record_id is None:
            record_id = str(uuid.uuid4())

        try:
            self.client.upsert(
                collection_name=collection_name,
                points=[
                    models.PointStruct(
                        id=record_id,
                        vector=vector,
                        payload={
                            "text": text,
                            "metadata": metadata
                        }
                    )
                ],
                wait=True
            )
        except Exception as e:
            self.logger.error(f"Error while inserting batch: {e}")
            return False

        return True

    def insert_many(self, collection_name: str, texts: list, 
                            vectors: list, metadata: list = None, 
                            record_ids: list = None, batch_size: int = 50):
        
        if metadata is None:
            metadata = [None] * len(texts)

        if record_ids is None:
            record_ids = [None] * len(texts)

        for i in range(0, len(texts), batch_size):
            batch_end = i + batch_size

            batch_texts = texts[i:batch_end]
            batch_vectors = vectors[i:batch_end]
            batch_metadata = metadata[i:batch_end]

            batch_points = [
                models.PointStruct(
                    id=record_ids[x] if record_ids[x] is not None else str(uuid.uuid4()),
                    vector=batch_vectors[x],
                    payload={
                        "text": batch_texts[x],
                        "metadata": batch_metadata[x]
                    }
                )
                for x in range(len(batch_texts))
            ]

            try:
                self.client.upsert(
                    collection_name=collection_name,
                    points=batch_points,
                    wait=True
                )
            except Exception as e:
                self.logger.error(f"Error while inserting batch: {e}")
                return False

        return True

    def search_by_vector(self, collection_name: str, vector: list, limit: int = 5):

        return self.client.query_points(
            collection_name=collection_name,
            query=vector,
            limit=limit
        )
