from .base import SQLAlchemyBase
from sqlalchemy import Column, Integer, DateTime, func, String, ForeignKey, text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
from sqlalchemy import Index
from pydantic import BaseModel
import uuid


class DataChunk(SQLAlchemyBase):

    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    chunk_uuid = Column(UUID(as_uuid=True), default=uuid.uuid4, unique=True, nullable=False)

    chunk_text = Column(String, nullable=False)
    chunk_metadata = Column(JSONB, nullable=True)
    chunk_order = Column(Integer, nullable=False)

    chunk_project_id = Column(String, ForeignKey("projects.project_id"), nullable=False)
    chunk_asset_id = Column(Integer, ForeignKey("assets.id"), nullable=False)

    chunk_pushed_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    # updated_at = Column(DateTime(timezone=True), onupdate=func.now(), nullable=True)

    project = relationship("Project", back_populates="chunks")
    asset = relationship("Asset", back_populates="chunks")


    __table_args__ = (
        # Covers: project_id alone AND project_id + asset_id (leftmost prefix)
        Index('ix_chunk_project_asset', 'chunk_project_id', 'chunk_asset_id'),

        # Covers: project_id + metadata->>'node_id'
        Index(
            'ix_chunk_project_node_id',
            'chunk_project_id',
            text("(chunk_metadata->>'node_id')"),
        ),
    )

class RetrievedDocument(BaseModel):
    text: str
    score: float