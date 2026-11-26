import json

from sqlalchemy import select
from sqlalchemy.sql import text as sql_text

from .BaseDataModel import PostgresqlBaseDataModel
from .schemas import ChatQuestion

from ...DBInterface import QuestionModelInterface


def _vector_literal(vector) -> str:
    return "[" + ",".join(str(float(v)) for v in vector) + "]"


# CAST(CAST(:vec AS text) AS vector) keeps the bind parameter a plain string,
# so asyncpg does not need a codec for the "vector" type.
_SET_EMBEDDING = sql_text(
    "UPDATE chat_questions "
    "SET standalone_embedding = CAST(CAST(:vec AS text) AS vector) "
    "WHERE id = :qid"
)

_FIND_SIMILAR = sql_text("""
    SELECT id, response_text, retrieved_docs,
            1 - (standalone_embedding <=> CAST(CAST(:vec AS text) AS vector)) AS score
    FROM chat_questions
    WHERE question_project_id = :pid
        AND index_version = :ver
        AND answer_source = 'generated'
        AND standalone_embedding IS NOT NULL
        AND response_text IS NOT NULL
    ORDER BY standalone_embedding <=> CAST(CAST(:vec AS text) AS vector)
    LIMIT 1
""")


class PostgresqlChatQuestionModel(QuestionModelInterface, PostgresqlBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)

    @classmethod
    async def create_instance(cls, db_client: object):
        return cls(db_client)

    async def create_question(self, question: ChatQuestion, embedding=None) -> ChatQuestion:
        """Insert the turn; the embedding (if any) is written in the same transaction."""
        async with self.db_client() as session:
            async with session.begin():
                session.add(question)
                await session.flush()                      # gives question.id
                if embedding:
                    await session.execute(
                        _SET_EMBEDDING,
                        {"vec": _vector_literal(embedding), "qid": question.id},
                    )
        return question

    async def get_unsummarized_questions(self, session_id: int, after_id: int = 0, limit=None):
        """Turns of a session newer than `after_id`, oldest first.
        With `limit`, returns the latest `limit` turns (still oldest first)."""
        stmt = select(ChatQuestion).where(
            ChatQuestion.question_session_id == session_id,
            ChatQuestion.id > after_id,
            ChatQuestion.route_decision == "in_scope"
        )
        async with self.db_client() as session:
            if limit is None:
                rows = (await session.execute(stmt.order_by(ChatQuestion.id))).scalars().all()
            else:
                rows = (await session.execute(
                    stmt.order_by(ChatQuestion.id.desc()).limit(limit)
                )).scalars().all()
                rows = list(reversed(rows))
        return rows

    async def find_cached_answer(self, project_id: str, index_version: int,
                                vector: list, min_score: float):
        """Most similar answered question in ANY session of the project."""
        async with self.db_client() as session:
            row = (await session.execute(
                _FIND_SIMILAR,
                {"vec": _vector_literal(vector), "pid": project_id, "ver": index_version},
            )).first()

        if row is None or row.score is None or float(row.score) < min_score:
            return None

        docs = row.retrieved_docs
        if isinstance(docs, str):
            docs = json.loads(docs)
        return {
            "question_id": row.id,
            "response_text": row.response_text,
            "retrieved_docs": docs or [],
            "score": float(row.score),
        }