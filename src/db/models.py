from pgvector.sqlalchemy import Vector
from sqlalchemy import Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.app_config import get_settings
from src.db.session import Base


class DocumentChunk(Base):
    """Stores a chunk of an uploaded document along with its pgvector embedding."""

    __tablename__ = "document_chunks"

    id: Mapped[str] = mapped_column(String(255), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    document_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    filename: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        Vector(get_settings().EMBEDDING_DIMENSIONS),
        nullable=False,
    )

    __table_args__ = (
        Index("ix_document_chunks_user_doc", "user_id", "document_id"),
    )
