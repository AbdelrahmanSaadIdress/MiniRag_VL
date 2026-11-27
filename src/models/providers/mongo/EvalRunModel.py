from .BaseDataModel import MongoBaseDataModel
from .schemas import EvalRun


class MongoEvalRunModel(MongoBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)
        self.collection = self.db_client["eval_runs"]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        if "eval_runs" not in await db_client.list_collection_names():
            for ix in EvalRun.get_indexes():
                await instance.collection.create_index(ix["key"], name=ix["name"], unique=ix["unique"])
        return instance

    async def create_run(self, run: EvalRun) -> EvalRun:
        result = await self.collection.insert_one(run.model_dump(by_alias=True, exclude={"id"}))
        run.id = result.inserted_id
        return run

    async def get_run_by_uuid(self, run_uuid: str) -> EvalRun | None:
        record = await self.collection.find_one({"run_uuid": str(run_uuid)})
        return EvalRun(**record) if record else None

    async def list_runs(self, project_id: str, asset_name: str | None = None, limit: int = 20):
        query = {"eval_project_id": project_id}
        if asset_name:
            query["eval_asset_name"] = asset_name
        cursor = (self.collection.find(query, {"samples": 0})   # heavy field not loaded
                  .sort("_id", -1).limit(limit))
        return [EvalRun(**d) async for d in cursor]