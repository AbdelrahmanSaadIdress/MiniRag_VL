from pydantic import BaseModel, Field, ConfigDict
from typing import Optional
from bson.objectid import ObjectId
from datetime import datetime


class DataChunk(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    id: Optional[ObjectId] = Field(None, alias="_id")
    chunk_text: str = Field(..., min_length=1)
    chunk_metadata: dict
    chunk_order: int = Field(..., gt=0)
    chunk_project_id: str                                  # projects.project_id
    chunk_asset_id: ObjectId
    chunk_pushed_at: datetime = Field(default_factory=datetime.utcnow)

    @classmethod
    def get_indexes(cls):
        return [
            {"key": [("chunk_project_id", 1)], "name": "chunk_project_id_index_1", "unique": False},
            {"key": [("chunk_asset_id", 1)], "name": "chunk_asset_id_index_1", "unique": False},
            {"key": [("chunk_project_id", 1), ("chunk_metadata.node_id", 1)],
             "name": "chunk_project_id_node_id_index_1", "unique": False},
        ]


class RetrievedDocument(BaseModel):
    text: str
    score: float