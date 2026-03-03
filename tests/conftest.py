"""Shared test fixtures for AgentNexus test suite."""

import pytest
from unittest.mock import MagicMock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage


@pytest.fixture
def mock_llm():
    """Mock ChatOpenAI LLM."""
    llm = MagicMock()
    llm.invoke.return_value = AIMessage(content="Mock LLM response")
    return llm


@pytest.fixture
def sample_documents():
    """Sample documents for testing."""
    return [
        Document(
            page_content="AgentNexus is a multi-agent AI orchestration system built with LangGraph.",
            metadata={"source": "docs/overview.txt", "type": "text"},
        ),
        Document(
            page_content="The supervisor agent routes requests to specialized agents based on the task type.",
            metadata={"source": "docs/architecture.txt", "type": "text"},
        ),
        Document(
            page_content="RAG pipelines combine retrieval from vector stores with LLM generation for accurate Q&A.",
            metadata={"source": "docs/rag.txt", "type": "text"},
        ),
    ]


@pytest.fixture
def mock_vectorstore(sample_documents):
    """Mock ChromaDB vector store."""
    store = MagicMock()
    store.similarity_search.return_value = sample_documents[:2]
    store.as_retriever.return_value = MagicMock()
    store._collection.count.return_value = 3
    store.add_documents.return_value = ["id1", "id2", "id3"]
    return store


@pytest.fixture
def mock_openai_key():
    """Patch OpenAI API key for testing."""
    with patch("agent_nexus.config.settings.openai_api_key", "test-fake-key-not-real"):
        yield
