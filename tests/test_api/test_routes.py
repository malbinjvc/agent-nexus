"""Tests for FastAPI API routes."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from agent_nexus.main import app

client = TestClient(app)


class TestRootEndpoint:
    """Tests for the root endpoint."""

    def test_root_returns_api_info(self):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "AgentNexus"
        assert "version" in data
        assert data["docs"] == "/docs"


class TestHealthEndpoint:
    """Tests for the health check endpoint."""

    @patch("agent_nexus.api.routes.get_vector_store_manager")
    def test_health_check(self, mock_vsm):
        mock_manager = MagicMock()
        mock_manager.get_document_count.return_value = 5
        mock_vsm.return_value = mock_manager

        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "supervisor" in data["agents"]
        assert "researcher" in data["agents"]

    @patch("agent_nexus.api.routes.get_vector_store_manager")
    def test_health_check_no_store(self, mock_vsm):
        mock_manager = MagicMock()
        mock_manager.get_document_count.side_effect = Exception("No store")
        mock_vsm.return_value = mock_manager

        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["documents_indexed"] == 0


class TestSessionEndpoints:
    """Tests for session management endpoints."""

    @patch("agent_nexus.api.routes.get_conversation_memory")
    def test_list_sessions(self, mock_memory_fn):
        mock_memory = MagicMock()
        mock_memory.get_active_sessions.return_value = ["session1", "session2"]
        mock_memory_fn.return_value = mock_memory

        response = client.get("/api/v1/sessions")
        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 2

    @patch("agent_nexus.api.routes.get_conversation_memory")
    def test_clear_session(self, mock_memory_fn):
        mock_memory = MagicMock()
        mock_memory_fn.return_value = mock_memory

        response = client.delete("/api/v1/sessions/test-session")
        assert response.status_code == 200
        mock_memory.clear_session.assert_called_once_with("test-session")
