from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, Index, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship
import uuid

from .base import SQLAlchemyBase


class ChatSession(SQLAlchemyBase):
    """One conversation. Holds only the rolling summary of OLD turns.
    The last N turns are read from chat_questions, so there is a single
    source of truth, and the system prompt is built at request time."""

    __tablename__ = "chat_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_uuid = Column(UUID(as_uuid=True), default=uuid.uuid4, unique=True, nullable=False)

    session_project_id = Column(String, ForeignKey("projects.project_id"), nullable=False)

    # summary of every turn older than the recent window
    summary = Column(Text, nullable=True)
    # optimistic lock: incremented on every summary update
    summary_version = Column(Integer, nullable=False, default=0, server_default="0")
    # id of the last question already folded into the summary
    summarized_until_question_id = Column(Integer, nullable=False, default=0, server_default="0")

    session_created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    session_updated_at = Column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    project = relationship("Project", back_populates="sessions")
    questions = relationship(
        "ChatQuestion", back_populates="session", order_by="ChatQuestion.id"
    )

    __table_args__ = (
        Index("ix_chat_session_project", "session_project_id"),
    )