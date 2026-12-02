from contextlib import nullcontext
from types import SimpleNamespace
from typing import Self

import numpy as np
import pytest
from sqlalchemy.sql import Delete, Select

from src.db.models import DocumentChunk
from src.services.vector_store_service import VectorStoreService


class FakeEmbeddingService:
    """Provides deterministic embeddings without downloading a model."""

    def __init__(self) -> None:
        self.vectors = {
            "account recovery question": [1.0, 0.0, 0.0],
            "recover account password": [0.9, 0.1, 0.0],
            "contact account support": [0.7, 0.7, 0.0],
            "dashboard color settings": [0.0, 0.0, 1.0],
        }

    def embed_text(self, text: str) -> list[float]:
        return self.vectors[text]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [
            self.vectors.get(
                text,
                [
                    float(len(text)),
                    float(sum(ord(char) for char in text) % 100 + 1),
                    1.0,
                ],
            )
            for text in texts
        ]


class FakeSession:
    """In-memory SQLAlchemy-like session for offline pgvector unit tests."""

    def __init__(self, store: dict[str, DocumentChunk]) -> None:
        self.store = store
        self._pending: list[DocumentChunk] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def begin(self):
        return nullcontext()

    def add_all(self, rows: list[DocumentChunk]) -> None:
        for row in rows:
            self.store[row.id] = row

    def execute(self, stmt):
        params = stmt.compile().params

        if isinstance(stmt, Delete):
            user_id = params.get("user_id_1")
            document_id = params.get("document_id_1")
            to_delete = [
                key
                for key, row in self.store.items()
                if row.user_id == user_id and row.document_id == document_id
            ]
            for key in to_delete:
                del self.store[key]
            return SimpleNamespace(rowcount=len(to_delete))

        if isinstance(stmt, Select):
            user_id = params.get("user_id_1")
            query_vec = np.asarray(params.get("embedding_1"), dtype=np.float32)
            limit = stmt._limit_clause.value if stmt._limit_clause is not None else 3

            matches = []
            for row in self.store.values():
                if row.user_id != user_id:
                    continue
                row_vec = np.asarray(row.embedding, dtype=np.float32)
                denom = np.linalg.norm(row_vec) * np.linalg.norm(query_vec)
                cosine_sim = float(np.dot(row_vec, query_vec) / denom) if denom else 0.0
                distance = 1.0 - cosine_sim
                matches.append((row, distance))

            matches.sort(key=lambda item: item[1])
            return SimpleNamespace(all=lambda: matches[:limit])

        raise NotImplementedError(f"Unsupported statement in FakeSession: {type(stmt)}")


@pytest.fixture
def vector_store() -> VectorStoreService:
    backing_store: dict[str, DocumentChunk] = {}
    service = VectorStoreService(
        embedding_service=FakeEmbeddingService(),
        session_factory=lambda: FakeSession(backing_store),  # type: ignore[arg-type]
    )
    service._backing_store = backing_store  # type: ignore[attr-defined]
    return service


def get_document_chunks(
    vector_store: VectorStoreService,
    user_id: str,
    document_id: str,
) -> list[DocumentChunk]:
    store: dict[str, DocumentChunk] = vector_store._backing_store  # type: ignore[attr-defined]
    return [
        row
        for row in store.values()
        if row.user_id == user_id and row.document_id == document_id
    ]


def test_add_chunks_stores_all_chunks(vector_store: VectorStoreService) -> None:
    chunks = ["First chunk", "Second chunk", "Third chunk"]

    result = vector_store.add_chunks("user-1", "doc-1", chunks)

    stored = get_document_chunks(vector_store, "user-1", "doc-1")

    assert result == 3
    assert len(stored) == 3
    assert {row.text for row in stored} == set(chunks)


def test_reindexing_removes_stale_chunks(vector_store: VectorStoreService) -> None:
    vector_store.add_chunks(
        "user-1",
        "doc-1",
        ["Original one", "Original two", "Original three", "Original four"],
    )

    updated_chunks = ["Updated one", "Updated two"]

    result = vector_store.add_chunks("user-1", "doc-1", updated_chunks)
    stored = get_document_chunks(vector_store, "user-1", "doc-1")

    assert result == 2
    assert len(stored) == 2
    assert {row.text for row in stored} == set(updated_chunks)


def test_reindexing_updates_existing_chunk_content(
    vector_store: VectorStoreService,
) -> None:
    vector_store.add_chunks("user-1", "doc-1", ["Original content"])
    vector_store.add_chunks("user-1", "doc-1", ["Revised content"])

    stored = get_document_chunks(vector_store, "user-1", "doc-1")

    assert len(stored) == 1
    assert stored[0].text == "Revised content"


def test_reindexing_does_not_affect_other_documents(
    vector_store: VectorStoreService,
) -> None:
    vector_store.add_chunks("user-1", "doc-1", ["Document one"])
    vector_store.add_chunks("user-1", "doc-2", ["Document two"])
    vector_store.add_chunks("user-1", "doc-1", ["Updated document one"])

    other_document = get_document_chunks(vector_store, "user-1", "doc-2")

    assert [row.text for row in other_document] == ["Document two"]


def test_reindexing_does_not_affect_another_user(
    vector_store: VectorStoreService,
) -> None:
    vector_store.add_chunks("user-1", "doc-1", ["User one content"])
    vector_store.add_chunks("user-2", "doc-1", ["User two content"])

    vector_store.add_chunks(
        "user-1",
        "doc-1",
        ["Updated user one content", "Another chunk"],
    )

    user_one = get_document_chunks(vector_store, "user-1", "doc-1")
    user_two = get_document_chunks(vector_store, "user-2", "doc-1")

    assert len(user_one) == 2
    assert [row.text for row in user_two] == ["User two content"]


def test_search_returns_ranked_results_for_user(
    vector_store: VectorStoreService,
) -> None:
    vector_store.add_chunks(
        "user-1",
        "doc-1",
        [
            "dashboard color settings",
            "recover account password",
            "contact account support",
        ],
        filename="guide.txt",
    )
    vector_store.add_chunks(
        "user-2",
        "doc-2",
        ["recover account password"],
        filename="secret.txt",
    )

    results = vector_store.search("user-1", "account recovery question", top_k=2)

    assert len(results) == 2
    assert results[0]["rank"] == 1
    assert results[0]["text"] == "recover account password"
    assert results[0]["metadata"]["user_id"] == "user-1"
    assert results[0]["metadata"]["filename"] == "guide.txt"
    assert results[0]["score"] > results[1]["score"]


def test_delete_document_deletes_only_matching_document(
    vector_store: VectorStoreService,
) -> None:
    vector_store.add_chunks("user-1", "doc-1", ["One", "Two"])
    vector_store.add_chunks("user-1", "doc-2", ["Keep this"])
    vector_store.add_chunks("user-2", "doc-1", ["Keep this too"])

    deleted_count = vector_store.delete_document("user-1", "doc-1")

    assert deleted_count == 2
    assert get_document_chunks(vector_store, "user-1", "doc-1") == []
    assert [row.text for row in get_document_chunks(vector_store, "user-1", "doc-2")] == [
        "Keep this"
    ]
    assert [row.text for row in get_document_chunks(vector_store, "user-2", "doc-1")] == [
        "Keep this too"
    ]


def test_delete_document_returns_zero_when_not_found(
    vector_store: VectorStoreService,
) -> None:
    assert vector_store.delete_document("user-1", "missing-doc") == 0


def test_add_chunks_rejects_blank_user_id(vector_store: VectorStoreService) -> None:
    with pytest.raises(ValueError):
        vector_store.add_chunks("", "doc-1", ["Some content"])


def test_add_chunks_rejects_blank_document_id(vector_store: VectorStoreService) -> None:
    with pytest.raises(ValueError):
        vector_store.add_chunks("user-1", " ", ["Some content"])


def test_add_chunks_rejects_empty_chunk_content(
    vector_store: VectorStoreService,
) -> None:
    with pytest.raises(ValueError):
        vector_store.add_chunks("user-1", "doc-1", ["Valid content", "  "])


def test_add_chunks_empty_list_is_noop(vector_store: VectorStoreService) -> None:
    result = vector_store.add_chunks("user-1", "doc-1", [])

    assert result == 0
    assert get_document_chunks(vector_store, "user-1", "doc-1") == []
