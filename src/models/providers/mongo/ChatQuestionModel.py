import numpy as np
from bson.objectid import ObjectId

from .BaseDataModel import MongoBaseDataModel
from .schemas import ChatQuestion

from ...DBInterface import QuestionModelInterface


def _oid(value):
    try:
        return value if isinstance(value, ObjectId) else ObjectId(str(value))
    except Exception:
        return None

from helpers import get_settings

class MongoChatQuestionModel(QuestionModelInterface, MongoBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)
        self.collection = self.db_client["chat_questions"]
        # self.app_settings = __import__("helpers").get_settings()
        self.app_settings = get_settings()

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        if "chat_questions" not in await self.db_client.list_collection_names():
            for ix in ChatQuestion.get_indexes():
                await self.collection.create_index(ix["key"], name=ix["name"], unique=ix["unique"])

    async def create_question(self, question: ChatQuestion, embedding=None) -> ChatQuestion:
        doc = question.model_dump(by_alias=True, exclude={"id"})
        if embedding:
            doc["standalone_embedding"] = [float(x) for x in embedding]
        result = await self.collection.insert_one(doc)
        question.id = result.inserted_id
        return question

    async def get_unsummarized_questions(self, session_id, after_id=0, limit=None):
        """Turns newer than after_id, oldest first. With limit: the latest `limit` turns."""
        query = {"question_session_id": _oid(session_id)}
        after = _oid(after_id) if after_id else None      # 0 / None = from the start
        if after is not None:
            query["_id"] = {"$gt": after}

        projection = {"standalone_embedding": 0}          # never load the vectors here
        if limit is None:
            cursor = self.collection.find(query, projection).sort("_id", 1)
            return [ChatQuestion(**d) async for d in cursor]

        cursor = self.collection.find(query, projection).sort("_id", -1).limit(limit)
        rows = [ChatQuestion(**d) async for d in cursor]
        return list(reversed(rows))

    async def find_cached_answer(self, project_id: str, index_version: int,
                                 vector: list, min_score: float):
        """Most similar answered question in ANY session of the project.
        Cosine similarity over the latest CACHE_SCAN_LIMIT answers (numpy)."""
        scan = 2000
        cursor = self.collection.find(
            {
                "question_project_id": project_id,
                "index_version": index_version,
                "answer_source": "generated",
                "response_text": {"$ne": None},
                "standalone_embedding": {"$exists": True},
            },
            {"standalone_embedding": 1, "response_text": 1, "retrieved_docs": 1},
        ).sort("_id", -1).limit(scan)
        docs = await cursor.to_list(length=scan)

        q = np.asarray(vector, dtype=float)
        q_norm = np.linalg.norm(q)
        docs = [d for d in docs if len(d["standalone_embedding"]) == q.size]
        if not docs or q_norm == 0:
            return None

        matrix = np.asarray([d["standalone_embedding"] for d in docs], dtype=float)
        norms = np.linalg.norm(matrix, axis=1) * q_norm
        norms[norms == 0] = 1e-12
        scores = matrix @ q / norms
        best = int(np.argmax(scores))
        if float(scores[best]) < min_score:
            return None

        d = docs[best]
        return {
            "question_id": d["_id"],
            "response_text": d["response_text"],
            "retrieved_docs": d.get("retrieved_docs") or [],
            "score": float(scores[best]),
        }