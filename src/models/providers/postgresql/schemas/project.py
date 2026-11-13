from sqlalchemy import Column, DateTime, String, CheckConstraint, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship, validates
import uuid

from .base import SQLAlchemyBase


class Project(SQLAlchemyBase):
    __tablename__ = "projects"

    project_id = Column(String, primary_key=True)  # primary key is already indexed
    project_uuid = Column(UUID(as_uuid=True), default=uuid.uuid4, unique=True, nullable=False)

    # created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    # updated_at = Column(
    #     DateTime(timezone=True),
    #     server_default=func.now(),
    #     onupdate=func.now(),
    #     nullable=False,
    # )

    assets = relationship("Asset", back_populates="project")
    chunks = relationship("DataChunk", back_populates="project")

    __table_args__ = (
        CheckConstraint("project_id ~ '^[A-Za-z0-9]+$'", name="project_id_alnum_check"),
    )

    @validates("project_id")
    def validate_project_id(self, key, value):
        if not value or not value.isalnum():
            raise ValueError("project_id must be non-empty and alphanumeric")
        return value