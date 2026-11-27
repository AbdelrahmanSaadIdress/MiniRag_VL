import uuid
from datetime import datetime
from typing import Optional

from bson.objectid import ObjectId
from pydantic import BaseModel, ConfigDict, Field


class ChatSession(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    id: Optional[ObjectId] = Field(None, alias="_id")
    session_uuid: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_project_id: str
    summary: Optional[str] = None
    summary_version: int = 0
    summarized_until_question_id: Optional[ObjectId] = None   # None = nothing summarized yet
    session_created_at: datetime = Field(default_factory=datetime.utcnow)
    session_updated_at: datetime = Field(default_factory=datetime.utcnow)

    @classmethod
    def get_indexes(cls):
        return [
            {"key": [("session_uuid", 1)], "name": "session_uuid_index_1", "unique": True},
            {"key": [("session_project_id", 1)], "name": "session_project_index_1", "unique": False},
        ]