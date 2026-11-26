from sqlalchemy import (Column, Integer, String, Text, Boolean, DateTime,
                        ForeignKey, Index, func)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import relationship

from .base import SQLAlchemyBase


class ChatQuestion(SQLAlchemyBase):
    """One turn: what the user asked, how it was routed, what we answered."""

    __tablename__ = "chat_questions"

    id = Column(Integer, primary_key=True, autoincrement=True)

    question_session_id = Column(Integer, ForeignKey("chat_sessions.id"), nullable=False)
    # denormalized from the session: lets the cache search a whole project
    # without joining through sessions
    question_project_id = Column(String, ForeignKey("projects.project_id"), nullable=False)

    question_text = Column(Text, nullable=False)          # exactly what the user typed
    standalone_question = Column(Text, nullable=False)    # rewritten, history-free
    response_text = Column(Text, nullable=True)
    retrieved_docs = Column(JSONB, nullable=True)         # the "sources" list

    route_decision = Column(String, nullable=False)       # in_scope | other_project | out_of_scope
    router_confidence = Column(Integer, nullable=True)    # stored as percent (0-100)
    answer_source = Column(String, nullable=False)        # generated | cache | router_blocked
    index_version = Column(Integer, nullable=False, default=1, server_default="1")

    question_created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    session = relationship("ChatSession", back_populates="questions")

    __table_args__ = (
        # "last N turns of a session"
        Index("ix_chat_question_session", "question_session_id", "id"),
        # cache lookups and analytics per project
        Index("ix_chat_question_project", "question_project_id", "question_created_at"),
    )