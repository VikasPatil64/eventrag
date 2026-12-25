import uuid

import pytest
from qdrant_client import QdrantClient

from app.config.settings import Settings
from app.retrieval.vector_store import QdrantStorage


def _make_settings(**overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "embed_provider": "openai",
        "qdrant_collection": "test_docs",
        "openai_embed_dim": 4,
        "qdrant_score_threshold": 0.0,
        "qdrant_recreate_on_dim_mismatch": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_qdrant_upsert_search_filter_and_delete():
    client = QdrantClient(":memory:")
    store = QdrantStorage(settings=_make_settings(), client=client)

    ids = [str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())]
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
    ]
    payloads = [
        {"source_id": "alpha.pdf", "text": "Alpha chunk 1", "page_label": "1"},
        {"source_id": "alpha.pdf", "text": "Alpha chunk 2", "page_label": "2"},
        {"source_id": "beta.pdf", "text": "Beta chunk 1", "page_label": "5"},
    ]
    store.upsert(ids, vectors, payloads, batch_size=2)

    # List sources
    sources = store.list_sources()
    assert sources == [
        {"source_id": "alpha.pdf", "chunk_count": 2},
        {"source_id": "beta.pdf", "chunk_count": 1},
    ]

    # Unfiltered search using query_points
    res = store.search(query_vector=[1.0, 0.0, 0.0, 0.0], top_k=2, score_threshold=0.5)
    assert res["contexts"] == ["Alpha chunk 1", "Beta chunk 1"]
    assert res["sources"] == ["alpha.pdf", "beta.pdf"]
    assert res["citations"][0]["page_label"] == "1"
    assert res["citations"][1]["page_label"] == "5"

    # Filtered search by source_id
    filtered = store.search(
        query_vector=[1.0, 0.0, 0.0, 0.0],
        top_k=5,
        score_threshold=0.0,
        source_ids=["alpha.pdf"],
    )
    assert set(filtered["sources"]) == {"alpha.pdf"}
    assert "Beta chunk 1" not in filtered["contexts"]

    # Delete by source_id removes all chunks for alpha.pdf
    store.delete_by_source("alpha.pdf")
    assert store.list_sources() == [{"source_id": "beta.pdf", "chunk_count": 1}]


def test_qdrant_delete_by_source_except_version():
    client = QdrantClient(":memory:")
    store = QdrantStorage(settings=_make_settings(), client=client)

    store.upsert(
        ids=[str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4())],
        vectors=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        payloads=[
            {"source_id": "doc.pdf", "text": "legacy no version"},
            {"source_id": "doc.pdf", "doc_version": "v1", "text": "old v1"},
            {"source_id": "doc.pdf", "doc_version": "v2", "text": "new v2"},
        ],
    )

    store.delete_by_source_except_version("doc.pdf", "v2")
    assert store.list_sources() == [{"source_id": "doc.pdf", "chunk_count": 1}]
    res = store.search(query_vector=[0.0, 0.0, 1.0, 0.0], top_k=5, score_threshold=0.0)
    assert res["contexts"] == ["new v2"]


def test_qdrant_dim_mismatch_raises_by_default_and_recreates_when_enabled():
    client = QdrantClient(":memory:")
    QdrantStorage(settings=_make_settings(openai_embed_dim=4), client=client)

    with pytest.raises(ValueError, match="dim=4"):
        QdrantStorage(
            settings=_make_settings(openai_embed_dim=8, qdrant_recreate_on_dim_mismatch=False),
            client=client,
        )

    recreated = QdrantStorage(
        settings=_make_settings(openai_embed_dim=8, qdrant_recreate_on_dim_mismatch=True),
        client=client,
    )
    assert recreated.dim == 8
