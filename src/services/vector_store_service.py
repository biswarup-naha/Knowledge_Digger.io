from collections.abc import Callable

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from src.db.models import DocumentChunk
from src.db.session import get_session_factory
from src.interfaces.embeddings import EmbeddingProvider


class VectorStoreService:
    """Stores and searches document chunk embeddings in PostgreSQL via pgvector."""

    def __init__(
        self,
        embedding_service: EmbeddingProvider,
        session_factory: Callable[[], Session] | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self._session_factory = session_factory

    def _get_session(self) -> Session:
        factory = self._session_factory or get_session_factory()
        return factory()

    def add_chunks(
        self,
        user_id: str,
        document_id: str,
        chunks: list[str],
        filename: str = "",
    ) -> int:
        """Atomically replace a document's chunks and embeddings in PostgreSQL."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("User ID must be a non-empty string")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Document ID must be a non-empty string")
        if not isinstance(chunks, list):
            raise TypeError("Chunks must be a list of strings")
        if any(not isinstance(chunk, str) or not chunk.strip() for chunk in chunks):
            raise ValueError("All chunks must be non-empty strings")

        if not chunks:
            return 0

        embeddings = np.asarray(
            self.embedding_service.embed_texts(chunks),
            dtype=np.float32,
        )

        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError("Embedding count does not match the number of chunks")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid numeric values")

        rows = [
            DocumentChunk(
                id=f"{user_id}:{document_id}:{index}",
                user_id=user_id,
                document_id=document_id,
                chunk_index=index,
                filename=filename,
                text=chunk,
                embedding=embeddings[index].tolist(),
            )
            for index, chunk in enumerate(chunks)
        ]

        with self._get_session() as session, session.begin():
            session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.user_id == user_id,
                    DocumentChunk.document_id == document_id,
                )
            )
            session.add_all(rows)

        return len(chunks)

    def search(
        self,
        user_id: str,
        query: str,
        top_k: int = 3,
    ) -> list[dict]:
        """Search pgvector for the top_k most similar chunks belonging to user_id."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("User ID must be a non-empty string")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        query_embedding = np.asarray(
            self.embedding_service.embed_text(query),
            dtype=np.float32,
        )
        if query_embedding.ndim != 1 or not np.isfinite(query_embedding).all():
            raise ValueError("Query embedding must be a finite 1D vector")

        distance_expr = DocumentChunk.embedding.cosine_distance(
            query_embedding.tolist()
        ).label("distance")

        stmt = (
            select(DocumentChunk, distance_expr)
            .where(DocumentChunk.user_id == user_id)
            .order_by(distance_expr)
            .limit(top_k)
        )

        with self._get_session() as session:
            results = session.execute(stmt).all()

        return [
            {
                "rank": index + 1,
                "text": chunk.text,
                "metadata": {
                    "user_id": chunk.user_id,
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "filename": chunk.filename,
                },
                "score": float(1.0 - distance),
            }
            for index, (chunk, distance) in enumerate(results)
        ]

    def delete_document(self, user_id: str, document_id: str) -> int:
        """Delete all chunks for a document belonging to user_id."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("User ID must be a non-empty string")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Document ID must be a non-empty string")

        with self._get_session() as session, session.begin():
            result = session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.user_id == user_id,
                    DocumentChunk.document_id == document_id,
                )
            )
            return int(result.__sizeof__() or 0)
