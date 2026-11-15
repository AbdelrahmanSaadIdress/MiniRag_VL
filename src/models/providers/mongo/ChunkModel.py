from .BaseDataModel import MongoBaseDataModel
from .schemas import DataChunk
from models.enums.DataBaseEnum import DataBaseEnum
from bson.objectid import ObjectId

from ...DBInterface import DataChunkModelInterface


class MongoDataChunkModel(DataChunkModelInterface, MongoBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_CHUNK_NAME.value]
        self.schema = DataChunk

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.COLLECTION_CHUNK_NAME.value not in all_collections:
            indexes = DataChunk.get_indexes()
            for index in indexes:
                await self.collection.create_index(
                    index["key"],
                    name=index["name"],
                    unique=index["unique"],
                )

    async def create_data_chunk(self, data_chunk: DataChunk) -> DataChunk:
        """Insert a new data chunk and return it with its generated _id."""
        result = await self.collection.insert_one(
            data_chunk.model_dump(by_alias=True, exclude_unset=True)
        )
        data_chunk.id = result.inserted_id
        return data_chunk

    async def get_chunk(self, data_chunk_id: str) -> DataChunk | None:
        """Return the data chunk with the given data_chunk_id, or None."""
        record = await self.collection.find_one({"id": ObjectId(data_chunk_id)})
        if record is None:
            return None
        return DataChunk(**record)

    async def get_chunk_or_create_one(self, data_chunk_id: str) -> DataChunk:
        """Return the existing data chunk, or create it if it doesn't exist."""
        data_chunk = await self.get_chunk(data_chunk_id)
        if data_chunk is None:
            data_chunk = await self.create_data_chunk(DataChunk(data_chunk_id=data_chunk_id))
        return data_chunk

    async def get_all_chunks(self, page: int = 1, page_size: int = 10):
        """Return (data_chunks, total_pages) using simple pagination."""
        total_documents = await self.collection.count_documents({})
        total_pages = total_documents // page_size
        if total_documents % page_size > 0:
            total_pages += 1

        cursor = (
            self.collection.find()
            .skip((page - 1) * page_size)
            .limit(page_size)
        )
        data_chunks = [DataChunk(**document) async for document in cursor]
        return data_chunks, total_pages

    async def delete_chunk(self, data_chunk_id: str) -> bool:
        """Delete a data chunk. Returns True if something was deleted."""
        result = await self.collection.delete_one({"id": ObjectId(data_chunk_id)})
        return result.deleted_count > 0

    async def insert_many_chunks(self, chunks: list, batch_size: int=100):
        """Insert many data chunks in batches."""
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            await self.collection.insert_many(
                [chunk.model_dump(by_alias=True, exclude_unset=True) for chunk in batch]
            )
        return len(chunks)

    async def delete_chunks_by_project_id(self, project_id: str):
        """Delete all data chunks for a given project_id."""
        result = await self.collection.delete_many({"chunk_project_id": ObjectId(project_id)})
        return result.deleted_count

    async def delete_chunks_by_asset_id(self, asset_id):
        """Delete all data chunks for a given file_name."""
        result = await self.collection.delete_many({"chunk_asset_id": ObjectId(asset_id)})
        return result.deleted_count

    async def get_project_chunks(self, project_id: str, page_no: int=1, page_size: int=50):
        """Return (data_chunks, total_pages) for a given project_id using simple pagination."""
        total_documents = await self.collection.count_documents({"chunk_project_id": ObjectId(project_id)})
        total_pages = total_documents // page_size
        if total_documents % page_size > 0:
            total_pages += 1

        cursor = (
            self.collection.find({"chunk_project_id": ObjectId(project_id)})
            .skip((page_no - 1) * page_size)
            .limit(page_size)
        )
        data_chunks = [DataChunk(**document) async for document in cursor]
        return data_chunks, total_pages

    async def get_asset_chunks(self, asset_id: str, page_no: int=1, page_size: int=50):
        """Return (data_chunks, total_pages) for a given asset_id using simple pagination."""
        total_documents = await self.collection.count_documents({"chunk_asset_id": ObjectId(asset_id)})
        total_pages = total_documents // page_size
        if total_documents % page_size > 0:
            total_pages += 1

        cursor = (
            self.collection.find({"chunk_asset_id": ObjectId(asset_id)})
            .skip((page_no - 1) * page_size)
            .limit(page_size)
        )
        data_chunks = [DataChunk(**document) async for document in cursor]
        return data_chunks, total_pages

    async def get_chunks_by_node_ids(self, project_id: str, node_ids: list):
        """Return the chunks whose metadata.node_id is in node_ids (hierarchical parents)."""
        if not node_ids:
            return []
        cursor = self.collection.find({
            "chunk_project_id": ObjectId(project_id),
            "chunk_metadata.node_id": {"$in": list(node_ids)},
        })
        return [DataChunk(**doc) async for doc in cursor]