import uuid

from sqlalchemy import select, update

from .BaseDataModel import PostgresqlBaseDataModel
from .schemas import ChatSession

from ...DBInterface import SessionModelInterface


class PostgresqlChatSessionModel(SessionModelInterface, PostgresqlBaseDataModel):
    def __init__(self, db_client):
        super().__init__(db_client)

    @classmethod
    async def create_instance(cls, db_client: object):
        return cls(db_client)

    async def create_session(self, project_id: str) -> ChatSession:
        chat_session = ChatSession(session_project_id=project_id)
        async with self.db_client() as session:
            async with session.begin():
                session.add(chat_session)
            await session.refresh(chat_session)
        return chat_session

    async def get_session_by_uuid(self, session_uuid: str) -> ChatSession | None:
        try:
            parsed = uuid.UUID(str(session_uuid))
        except ValueError:
            return None
        async with self.db_client() as session:
            result = await session.execute(
                select(ChatSession).where(ChatSession.session_uuid == parsed)
            )
            return result.scalar_one_or_none()

    async def get_session_by_id(self, session_id: int) -> ChatSession | None:
        async with self.db_client() as session:
            result = await session.execute(
                select(ChatSession).where(ChatSession.id == session_id)
            )
            return result.scalar_one_or_none()

    async def update_summary(self, session_id: int, expected_version: int,
                            summary: str, summarized_until_question_id: int) -> bool:
        """Optimistic lock: succeeds only if nobody changed the summary meanwhile."""
        async with self.db_client() as session:
            async with session.begin():
                result = await session.execute(
                    update(ChatSession)
                    .where(
                        ChatSession.id == session_id,
                        ChatSession.summary_version == expected_version,
                    )
                    .values(
                        summary=summary,
                        summary_version=expected_version + 1,
                        summarized_until_question_id=summarized_until_question_id,
                    )
                )
        return result.rowcount == 1