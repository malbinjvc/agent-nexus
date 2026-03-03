"""Tests for the vector store manager."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document


class TestVectorStoreManager:
    """Tests for VectorStoreManager."""

    @patch("agent_nexus.rag.vectorstore.get_embedding_model")
    @patch("agent_nexus.rag.vectorstore.Chroma")
    def test_add_documents(self, mock_chroma_cls, mock_embed):
        from agent_nexus.rag.vectorstore import VectorStoreManager

        mock_store = MagicMock()
        mock_store.add_documents.return_value = ["id1", "id2"]
        mock_chroma_cls.return_value = mock_store

        manager = VectorStoreManager()
        docs = [
            Document(page_content="Test content 1"),
            Document(page_content="Test content 2"),
        ]

        ids = manager.add_documents(docs)
        assert len(ids) == 2
        mock_store.add_documents.assert_called_once_with(docs)

    @patch("agent_nexus.rag.vectorstore.get_embedding_model")
    @patch("agent_nexus.rag.vectorstore.Chroma")
    def test_add_empty_documents(self, mock_chroma_cls, mock_embed):
        from agent_nexus.rag.vectorstore import VectorStoreManager

        manager = VectorStoreManager()
        ids = manager.add_documents([])
        assert ids == []

    @patch("agent_nexus.rag.vectorstore.get_embedding_model")
    @patch("agent_nexus.rag.vectorstore.Chroma")
    def test_similarity_search(self, mock_chroma_cls, mock_embed):
        from agent_nexus.rag.vectorstore import VectorStoreManager

        mock_store = MagicMock()
        mock_store.similarity_search.return_value = [
            Document(page_content="Result 1"),
        ]
        mock_chroma_cls.return_value = mock_store

        manager = VectorStoreManager()
        results = manager.similarity_search("test query", k=2)

        assert len(results) == 1
        mock_store.similarity_search.assert_called_once_with("test query", k=2)

    @patch("agent_nexus.rag.vectorstore.get_embedding_model")
    @patch("agent_nexus.rag.vectorstore.Chroma")
    def test_get_document_count(self, mock_chroma_cls, mock_embed):
        from agent_nexus.rag.vectorstore import VectorStoreManager

        mock_store = MagicMock()
        mock_store._collection.count.return_value = 42
        mock_chroma_cls.return_value = mock_store

        manager = VectorStoreManager()
        assert manager.get_document_count() == 42
