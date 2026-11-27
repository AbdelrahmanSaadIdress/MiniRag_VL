from .BaseDataModel import MongoBaseDataModel
from .schemas import Asset
from models.enums.DataBaseEnum import DataBaseEnum
from bson.objectid import ObjectId

from ...DBInterface import AssetModelInterface

def _oid(value):
    try:
        return value if isinstance(value, ObjectId) else ObjectId(str(value))
    except Exception:
        return None

class MongoAssetModel(AssetModelInterface, MongoBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)
        self.collection = self.db_client[DataBaseEnum.COLLECTION_ASSET_NAME.value]
        self.schema = Asset

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.COLLECTION_ASSET_NAME.value not in all_collections:
            indexes = Asset.get_indexes()
            for index in indexes:
                await self.collection.create_index(
                    index["key"],
                    name=index["name"],
                    unique=index["unique"],
                )

    async def create_asset(self, asset: Asset) -> Asset:
        """Insert a new asset and return it with its generated _id."""
        result = await self.collection.insert_one(
            asset.model_dump(by_alias=True, exclude_unset=True)
        )
        asset.id = result.inserted_id
        return asset

    async def get_asset(self, asset_id) -> Asset | None:
        oid = _oid(asset_id)
        if oid is None:
            return None
        record = await self.collection.find_one({"_id": oid})
        return Asset(**record) if record else None

    async def get_asset_or_create_one(self, asset_id) -> Asset | None:
        return await self.get_asset(asset_id)      # an asset cannot be created from an id alone

    async def delete_asset(self, asset_id) -> bool:
        oid = _oid(asset_id)
        if oid is None:
            return False
        chunks = self.db_client[DataBaseEnum.COLLECTION_CHUNK_NAME.value]
        await chunks.delete_many({"chunk_asset_id": oid})
        await self.db_client["eval_runs"].delete_many({"eval_asset_id": oid})
        result = await self.collection.delete_one({"_id": oid})
        return result.deleted_count > 0

    async def get_all_assets(self, page: int = 1, page_size: int = 10):
        """Return (assets, total_pages) using simple pagination."""
        total_documents = await self.collection.count_documents({})
        total_pages = total_documents // page_size
        if total_documents % page_size > 0:
            total_pages += 1

        cursor = (
            self.collection.find()
            .skip((page - 1) * page_size)
            .limit(page_size)
        )
        assets = [Asset(**document) async for document in cursor]
        return assets, total_pages

    async def delete_asset(self, asset_id: str) -> bool:
        """Delete an asset. Returns True if something was deleted."""
        result = await self.collection.delete_one({"id": ObjectId(asset_id)})
        return result.deleted_count > 0

    async def get_all_project_assets(self, asset_project_id: str, asset_type: str):
        docs = await self.collection.find(
            {"asset_project_id": asset_project_id, "asset_type": asset_type}
        ).sort("_id", 1).to_list(length=None)
        return [Asset(**d) for d in docs]

    async def get_asset_record_by_id_and_name(self, asset_project_id: str, asset_name: str):
        record = await self.collection.find_one(
            {"asset_project_id": asset_project_id, "asset_name": asset_name})
        return Asset(**record) if record else None