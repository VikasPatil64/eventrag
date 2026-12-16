"""
Shared data models used across the ingestion and retrieval pipeline.

These models are passed between different steps of the RAG workflow
and keep the data structure consistent throughout the application.
"""

from typing import Optional

import pydantic


class SourceCitation(pydantic.BaseModel):
    """Represents a single retrieved chunk citation returned with a query."""

    index: int
    source_id: str
    page_label: Optional[str] = None
    score: Optional[float] = None
    text: str


class RAGChunkAndSrc(pydantic.BaseModel):
    """
    Represents the output of the PDF parsing step.

    Stores the text chunks extracted from a document along with
    optional page labels and a source identifier.
    """

    chunks: list[str]
    source_id: Optional[str] = None
    page_labels: list[Optional[str]] = pydantic.Field(default_factory=list)


class RAGUpsertResult(pydantic.BaseModel):
    """
    Stores metadata about the vector database insertion process.
    """

    ingested: int
    source_id: Optional[str] = None


class RAGSearchResult(pydantic.BaseModel):
    """
    Represents the chunks retrieved from semantic search
    together with their corresponding source identifiers and citations.
    """

    contexts: list[str]
    sources: list[str]
    citations: list[SourceCitation] = pydantic.Field(default_factory=list)


class RAGQueryResult(pydantic.BaseModel):
    """
    Final response returned to the user after retrieval
    and answer generation.
    """

    answer: str
    sources: list[str]
    num_contexts: int
    citations: list[SourceCitation] = pydantic.Field(default_factory=list)


class DocumentInfo(pydantic.BaseModel):
    """Summary of an indexed document in Qdrant."""

    source_id: str
    chunk_count: int


class DocumentListResponse(pydantic.BaseModel):
    """Response payload for listing indexed documents."""

    documents: list[DocumentInfo]
    total_chunks: int