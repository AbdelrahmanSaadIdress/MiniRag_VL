import uuid
from datetime import datetime
from typing import Optional

from bson.objectid import ObjectId
from pydantic import BaseModel, ConfigDict, Field


class EvalRun(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    id: Optional[ObjectId] = Field(None, alias="_id")
    run_uuid: str = Field(default_factory=lambda: str(uuid.uuid4()))
    eval_project_id: str
    eval_asset_id: ObjectId
    eval_asset_name: str
    chunking_strategy: Optional[str] = None
    config: dict
    summary: dict
    samples: list = Field(default_factory=list)
    eval_created_at: datetime = Field(default_factory=datetime.utcnow)

    @classmethod
    def get_indexes(cls):
        return [
            {"key": [("run_uuid", 1)], "name": "run_uuid_index_1", "unique": True},
            {"key": [("eval_project_id", 1), ("eval_asset_id", 1)],
             "name": "eval_project_asset_index_1", "unique": False},
        ]