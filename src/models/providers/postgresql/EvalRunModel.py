import uuid

from sqlalchemy import select
from sqlalchemy.orm import defer

from .BaseDataModel import PostgresqlBaseDataModel
from .schemas import EvalRun


class PostgresqlEvalRunModel(PostgresqlBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)

    @classmethod
    async def create_instance(cls, db_client: object):
        return cls(db_client)

    async def create_run(self, run: EvalRun) -> EvalRun:
        async with self.db_client() as session:
            async with session.begin():
                session.add(run)
            await session.refresh(run)
        return run

    async def get_run_by_uuid(self, run_uuid: str) -> EvalRun | None:
        try:
            parsed = uuid.UUID(str(run_uuid))
        except ValueError:
            return None
        async with self.db_client() as session:
            result = await session.execute(select(EvalRun).where(EvalRun.run_uuid == parsed))
            return result.scalar_one_or_none()

    async def list_runs(self, project_id: str, asset_name: str | None = None, limit: int = 20):
        """Newest first. The heavy `samples` column is not loaded."""
        stmt = (select(EvalRun)
                .options(defer(EvalRun.samples))
                .where(EvalRun.eval_project_id == project_id))
        if asset_name:
            stmt = stmt.where(EvalRun.eval_asset_name == asset_name)
        async with self.db_client() as session:
            result = await session.execute(stmt.order_by(EvalRun.id.desc()).limit(limit))
            return result.scalars().all()