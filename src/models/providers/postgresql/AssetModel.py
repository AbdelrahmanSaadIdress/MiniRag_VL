from sqlalchemy import select, func, delete

from .BaseDataModel import PostgresqlBaseDataModel
from .schemas import Asset, DataChunk, EvalRun

from ...DBInterface import AssetModelInterface


def _to_int(value):
    """Asset ids (assets.id) are integers; callers may pass them as str."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class PostgresqlAssetModel(AssetModelInterface, PostgresqlBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        return instance

    async def create_asset(self, asset: Asset) -> Asset:
        """Insert a new asset and return it with its generated id."""
        async with self.db_client() as session:
            async with session.begin():      # commits automatically on exit
                session.add(asset)
            await session.refresh(asset)
        return asset

    async def get_asset(self, asset_id: str) -> Asset | None:
        """Return the asset with the given asset_id, or None."""
        asset_pk = _to_int(asset_id)
        if asset_pk is None:
            return None

        async with self.db_client() as session:
            result = await session.execute(select(Asset).where(Asset.id == asset_pk))
            return result.scalar_one_or_none()

    async def get_asset_or_create_one(self, asset_id: str) -> Asset | None:
        """An asset cannot be created from an id alone (it needs a project, type,
        name and size), so this only returns the existing record.
        Kept for interface parity with the MongoDB model."""
        return await self.get_asset(asset_id)

    async def get_all_assets(self, page: int = 1, page_size: int = 10):
        """Return (assets, total_pages) using simple pagination."""
        async with self.db_client() as session:
            total = (await session.execute(select(func.count(Asset.id)))).scalar_one()
            total_pages = (total + page_size - 1) // page_size

            assets = (
                await session.execute(
                    select(Asset)
                    .order_by(Asset.id)          # stable pages
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
            ).scalars().all()

        return assets, total_pages

    async def delete_asset(self, asset_id: str) -> bool:
        """Delete an asset. Returns True if something was deleted.
        The schema has no ON DELETE CASCADE, so the asset's chunks are deleted
        first, in the same transaction."""
        asset_pk = _to_int(asset_id)
        if asset_pk is None:
            return False

        async with self.db_client() as session:
            async with session.begin():
                await session.execute(
                    delete(EvalRun).where(EvalRun.eval_asset_id == asset_pk)
                )
                await session.execute(
                    delete(DataChunk).where(DataChunk.chunk_asset_id == asset_pk)
                )
                result = await session.execute(
                    delete(Asset).where(Asset.id == asset_pk)
                )
        return result.rowcount > 0

    async def get_all_project_assets(self, asset_project_id: str, asset_type: str):
        """Return all assets for a given project (projects.project_id) and asset type."""
        async with self.db_client() as session:
            result = await session.execute(
                select(Asset)
                .where(
                    Asset.asset_project_id == asset_project_id,
                    Asset.asset_type == asset_type,
                )
                .order_by(Asset.id)
            )
            return result.scalars().all()

    async def get_asset_record_by_id_and_name(self, asset_project_id: str, asset_name: str):
        """Return the asset record for a given project and asset name, or None."""
        async with self.db_client() as session:
            result = await session.execute(
                select(Asset).where(
                    Asset.asset_project_id == asset_project_id,
                    Asset.asset_name == asset_name,
                )
            )
            return result.scalar_one_or_none()