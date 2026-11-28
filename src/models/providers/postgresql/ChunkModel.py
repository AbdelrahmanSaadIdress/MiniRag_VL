from sqlalchemy import select, func, delete

from .BaseDataModel import PostgresqlBaseDataModel
from .schemas import DataChunk

from ...DBInterface import DataChunkModelInterface


def _strip_nul(value):
    """Postgres rejects the NUL character (\\x00) in both text and jsonb columns.
    PDF extraction often produces it, so clean it before saving."""
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {k: _strip_nul(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_strip_nul(v) for v in value]
    return value


def _to_int(value):
    """Chunk and asset ids are integers; callers may pass them as str."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _total_pages(total: int, page_size: int) -> int:
    return (total + page_size - 1) // page_size


class PostgresqlDataChunkModel(DataChunkModelInterface, PostgresqlBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        return instance

    # ───────────────────────────── single record ─────────────────────────────

    async def create_data_chunk(self, data_chunk: DataChunk) -> DataChunk:
        """Insert a new data chunk and return it with its generated id."""
        data_chunk.chunk_text = _strip_nul(data_chunk.chunk_text)
        data_chunk.chunk_metadata = _strip_nul(data_chunk.chunk_metadata)

        async with self.db_client() as session:
            async with session.begin():
                session.add(data_chunk)
            await session.refresh(data_chunk)
        return data_chunk

    async def get_chunk(self, data_chunk_id: str) -> DataChunk | None:
        """Return the data chunk with the given data_chunk_id, or None."""
        chunk_pk = _to_int(data_chunk_id)
        if chunk_pk is None:
            return None

        async with self.db_client() as session:
            result = await session.execute(
                select(DataChunk).where(DataChunk.id == chunk_pk)
            )
            return result.scalar_one_or_none()

    async def get_chunk_or_create_one(self, data_chunk_id: str) -> DataChunk | None:
        """A chunk cannot be created from an id alone (it needs text, project and
        asset), so this only returns the existing record.
        Kept for interface parity with the MongoDB model."""
        return await self.get_chunk(data_chunk_id)

    async def delete_chunk(self, data_chunk_id: str) -> bool:
        """Delete a data chunk. Returns True if something was deleted."""
        chunk_pk = _to_int(data_chunk_id)
        if chunk_pk is None:
            return False

        async with self.db_client() as session:
            async with session.begin():
                result = await session.execute(
                    delete(DataChunk).where(DataChunk.id == chunk_pk)
                )
        return result.rowcount > 0

    # ───────────────────────────── bulk operations ─────────────────────────────

    async def insert_many_chunks(self, chunks: list, batch_size: int = 100):
        """Insert many data chunks in batches, inside ONE transaction
        (all chunks are saved, or none are)."""
        for chunk in chunks:
            chunk.chunk_text = _strip_nul(chunk.chunk_text)
            chunk.chunk_metadata = _strip_nul(chunk.chunk_metadata)

        async with self.db_client() as session:
            async with session.begin():
                for i in range(0, len(chunks), batch_size):
                    session.add_all(chunks[i:i + batch_size])
        return len(chunks)

    async def delete_chunks_by_project_id(self, project_id: str):
        """Delete all data chunks for a given project (projects.project_id)."""
        async with self.db_client() as session:
            async with session.begin():
                result = await session.execute(
                    delete(DataChunk).where(DataChunk.chunk_project_id == project_id)
                )
        return result.rowcount

    async def delete_chunks_by_asset_id(self, asset_id):
            """Delete all data chunks for a given asset_id."""
            async with self.db_client() as session:
                async with session.begin():
                    result = await session.execute(
                        delete(DataChunk).where(DataChunk.chunk_asset_id == int(asset_id))
                    )
            return result.rowcount

    # ───────────────────────────── paginated reads ─────────────────────────────

    async def get_all_chunks(self, page: int = 1, page_size: int = 10):
        """Return (data_chunks, total_pages) using simple pagination."""
        async with self.db_client() as session:
            total = (
                await session.execute(select(func.count(DataChunk.id)))
            ).scalar_one()

            rows = (
                await session.execute(
                    select(DataChunk)
                    .order_by(DataChunk.id)            # stable pages
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
            ).scalars().all()

        return rows, _total_pages(total, page_size)

    async def _paged_where(self, condition, page_no: int, page_size: int):
        async with self.db_client() as session:
            total = (
                await session.execute(
                    select(func.count(DataChunk.id)).where(condition)
                )
            ).scalar_one()

            rows = (
                await session.execute(
                    select(DataChunk)
                    .where(condition)
                    .order_by(DataChunk.id)             # without ORDER BY, pages can
                    .offset((page_no - 1) * page_size)  # skip or repeat rows
                    .limit(page_size)
                )
            ).scalars().all()

        return rows, _total_pages(total, page_size)

    async def get_project_chunks(self, project_id: str, page_no: int = 1, page_size: int = 50):
        """Return (data_chunks, total_pages) for a given project (projects.project_id)."""
        return await self._paged_where(
            DataChunk.chunk_project_id == project_id, page_no, page_size
        )

    async def get_asset_chunks(self, asset_id: str, page_no: int = 1, page_size: int = 50):
        """Return (data_chunks, total_pages) for a given asset (assets.id)."""
        asset_pk = _to_int(asset_id)
        if asset_pk is None:
            return [], 0
        return await self._paged_where(
            DataChunk.chunk_asset_id == asset_pk, page_no, page_size
        )

    # ───────────────────────────── hierarchical chunking ─────────────────────────────

    async def get_chunks_by_node_ids(self, project_id: str, node_ids: list):
        """Return the chunks whose metadata.node_id is in node_ids
        (the parents of hierarchical chunks).
        Uses your ix_chunk_project_node_id expression index."""
        if not node_ids:
            return []

        async with self.db_client() as session:
            result = await session.execute(
                select(DataChunk).where(
                    DataChunk.chunk_project_id == project_id,
                    DataChunk.chunk_metadata["node_id"].astext.in_(list(node_ids)),
                )
            )
            return result.scalars().all()

    async def get_chunks_by_ids(self, project_id: str, chunk_ids: list):
        """Chunks of a project by primary key (used to load graph-only hits)."""
        ids = [i for i in (_to_int(c) for c in chunk_ids) if i is not None]
        if not ids:
            return []
        async with self.db_client() as session:
            result = await session.execute(
                select(DataChunk).where(
                    DataChunk.chunk_project_id == project_id,
                    DataChunk.id.in_(ids),
                )
            )
            return result.scalars().all()