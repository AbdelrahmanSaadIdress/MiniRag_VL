from datetime import datetime
from typing import Optional

from bson.objectid import ObjectId
from pydantic import BaseModel, ConfigDict, Field


class ChatQuestion(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, populate_by_name=True)

    id: Optional[ObjectId] = Field(None, alias="_id")
    question_session_id: ObjectId
    question_project_id: str
    question_text: str
    standalone_question: str
    response_text: Optional[str] = None
    retrieved_docs: Optional[list] = None
    route_decision: str
    router_confidence: Optional[int] = None
    answer_source: str
    index_version: int = 1
    question_created_at: datetime = Field(default_factory=datetime.utcnow)
    # the embedding is stored as an extra field ("standalone_embedding"), not modeled here

    @classmethod
    def get_indexes(cls):
        return [
            {"key": [("question_session_id", 1), ("_id", 1)],
             "name": "question_session_index_1", "unique": False},
            {"key": [("question_project_id", 1), ("index_version", 1), ("_id", -1)],
             "name": "question_project_version_index_1", "unique": False},
        ]