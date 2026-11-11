from .BaseDataModel import MongoBaseDataModel
from .schemas import Asset
from models.enums.DataBaseEnum import DataBaseEnum
from bson.objectid import ObjectId

from ...DBInterface import AssetModelInterface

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

    async def get_asset(self, asset_id: str) -> Asset | None:
        """Return the asset with the given asset_id, or None."""
        record = await self.collection.find_one({"id": ObjectId(asset_id)})
        if record is None:
            return None
        return Asset(**record)

    async def get_asset_or_create_one(self, asset_id: str) -> Asset:
        """Return the existing asset, or create it if it doesn't exist."""
        asset = await self.get_asset(asset_id)
        if asset is None:
            asset = await self.create_asset(Asset(asset_id=asset_id))
        return asset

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
        """Return all assets for a given project and asset type."""
        documents  = await self.collection.find(
            {"asset_project_id": ObjectId(asset_project_id), "asset_type": asset_type}
        ).to_list(length=None)

        return [Asset(**document) for document in documents]

    async def get_asset_record_by_id_and_name(self, asset_project_id: str, asset_name: str):
        """Return the asset record for a given project and asset name."""
        record = await self.collection.find_one(
            {"asset_project_id": ObjectId(asset_project_id), "asset_name": asset_name}
        )
        if record is None:
            return None
        return Asset(**record)
