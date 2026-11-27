from .BaseDataModel import MongoBaseDataModel
from .schemas import DataChunk
from models.enums.DataBaseEnum import DataBaseEnum
from bson.objectid import ObjectId

from ...DBInterface import DataChunkModelInterface

def _oid(value):
    try:
        return value if isinstance(value, ObjectId) else ObjectId(str(value))
    except Exception:
        return None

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

    async def get_chunk(self, data_chunk_id) -> DataChunk | None:
        oid = _oid(data_chunk_id)
        record = await self.collection.find_one({"_id": oid}) if oid else None
        return DataChunk(**record) if record else None

    async def get_chunk_or_create_one(self, data_chunk_id):
        return await self.get_chunk(data_chunk_id)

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

    async def delete_chunk(self, data_chunk_id) -> bool:
        oid = _oid(data_chunk_id)
        if oid is None:
            return False
        return (await self.collection.delete_one({"_id": oid})).deleted_count > 0

    async def insert_many_chunks(self, chunks: list, batch_size: int = 100):
        for i in range(0, len(chunks), batch_size):
            await self.collection.insert_many(
                [c.model_dump(by_alias=True, exclude={"id"}) for c in chunks[i:i + batch_size]])
        return len(chunks)

    async def delete_chunks_by_project_id(self, project_id: str):
        return (await self.collection.delete_many({"chunk_project_id": project_id})).deleted_count

    async def delete_chunks_by_asset_id(self, asset_id):
        return (await self.collection.delete_many(
            {"chunk_asset_id": _oid(asset_id)})).deleted_count

    async def _paged(self, query: dict, page_no: int, page_size: int):
        total = await self.collection.count_documents(query)
        total_pages = (total + page_size - 1) // page_size
        cursor = (self.collection.find(query).sort("_id", 1)      # stable pages
                  .skip((page_no - 1) * page_size).limit(page_size))
        return [DataChunk(**d) async for d in cursor], total_pages

    async def get_project_chunks(self, project_id: str, page_no: int = 1, page_size: int = 50):
        return await self._paged({"chunk_project_id": project_id}, page_no, page_size)

    async def get_asset_chunks(self, asset_id, page_no: int = 1, page_size: int = 50):
        oid = _oid(asset_id)
        if oid is None:
            return [], 0
        return await self._paged({"chunk_asset_id": oid}, page_no, page_size)

    async def get_chunks_by_node_ids(self, project_id: str, node_ids: list):
        if not node_ids:
            return []
        cursor = self.collection.find({
            "chunk_project_id": project_id,
            "chunk_metadata.node_id": {"$in": list(node_ids)},
        })
        return [DataChunk(**d) async for d in cursor]