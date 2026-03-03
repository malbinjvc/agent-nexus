"""Pydantic schemas for API request/response models."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Chat request payload."""

    message: str = Field(..., min_length=1, max_length=10000, description="User message")
    session_id: str = Field(
        default="default",
        max_length=64,
        pattern=r"^[a-zA-Z0-9_-]+$",
        description="Conversation session ID",
    )


class ChatResponse(BaseModel):
    """Chat response payload."""

    response: str = Field(..., description="Agent response")
    session_id: str = Field(..., description="Conversation session ID")
    agents_used: list[str] = Field(default_factory=list, description="Agents that were invoked")


class DocumentIngestRequest(BaseModel):
    """Document ingestion request payload."""

    content: str = Field(..., min_length=1, max_length=500_000, description="Document text content")
    source: str = Field(
        default="user_upload",
        max_length=256,
        pattern=r"^[a-zA-Z0-9_./-]+$",
        description="Source identifier for the document",
    )


class DocumentIngestResponse(BaseModel):
    """Document ingestion response payload."""

    message: str
    chunks_added: int
    total_documents: int


class RAGQueryRequest(BaseModel):
    """RAG query request payload."""

    question: str = Field(..., min_length=1, max_length=5000, description="Question to answer")


class RAGQueryResponse(BaseModel):
    """RAG query response payload."""

    answer: str
    source_documents: int


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "healthy"
    version: str
    agents: list[str]
    documents_indexed: int
