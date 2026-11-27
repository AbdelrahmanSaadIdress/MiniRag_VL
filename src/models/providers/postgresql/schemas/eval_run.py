import uuid

from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Index, func
from sqlalchemy.dialects.postgresql import UUID, JSONB

from .base import SQLAlchemyBase


class EvalRun(SQLAlchemyBase):
    """One evaluation of one file under the configuration that was active at the time."""

    __tablename__ = "eval_runs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    run_uuid = Column(UUID(as_uuid=True), default=uuid.uuid4, unique=True, nullable=False)

    eval_project_id = Column(String, ForeignKey("projects.project_id"), nullable=False)
    eval_asset_id = Column(Integer, ForeignKey("assets.id"), nullable=False)
    eval_asset_name = Column(String, nullable=False)
    chunking_strategy = Column(String, nullable=True)

    config = Column(JSONB, nullable=False)     # everything needed to reproduce the run
    summary = Column(JSONB, nullable=False)    # aggregate metrics + latency
    samples = Column(JSONB, nullable=False)    # per-question rows (with contexts)

    eval_created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    __table_args__ = (
        Index("ix_eval_run_project_asset", "eval_project_id", "eval_asset_id"),
    )