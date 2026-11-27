from bson.objectid import ObjectId
from datetime import datetime

from .BaseDataModel import MongoBaseDataModel
from .schemas import ChatSession

from ...DBInterface import SessionModelInterface


def _oid(value):
    try:
        return value if isinstance(value, ObjectId) else ObjectId(str(value))
    except Exception:
        return None


class MongoChatSessionModel(SessionModelInterface, MongoBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)
        self.collection = self.db_client["chat_sessions"]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        if "chat_sessions" not in await self.db_client.list_collection_names():
            for ix in ChatSession.get_indexes():
                await self.collection.create_index(ix["key"], name=ix["name"], unique=ix["unique"])

    async def create_session(self, project_id: str) -> ChatSession:
        chat_session = ChatSession(session_project_id=project_id)
        result = await self.collection.insert_one(
            chat_session.model_dump(by_alias=True, exclude={"id"}))
        chat_session.id = result.inserted_id
        return chat_session

    async def get_session_by_uuid(self, session_uuid: str) -> ChatSession | None:
        record = await self.collection.find_one({"session_uuid": str(session_uuid)})
        return ChatSession(**record) if record else None

    async def get_session_by_id(self, session_id) -> ChatSession | None:
        oid = _oid(session_id)
        record = await self.collection.find_one({"_id": oid}) if oid else None
        return ChatSession(**record) if record else None

    async def update_summary(self, session_id, expected_version: int,
                             summary: str, summarized_until_question_id) -> bool:
        """Optimistic lock: matches only if the version is still the one we read."""
        result = await self.collection.update_one(
            {"_id": _oid(session_id), "summary_version": expected_version},
            {"$set": {
                "summary": summary,
                "summary_version": expected_version + 1,
                "summarized_until_question_id": _oid(summarized_until_question_id),
                "session_updated_at": datetime.utcnow(),
            }},
        )
        return result.modified_count == 1