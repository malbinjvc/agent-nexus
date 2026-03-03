"""FastAPI dependency injection for shared resources."""

from functools import lru_cache
from typing import Any

from agent_nexus.agents.supervisor import create_supervisor_graph
from agent_nexus.memory.conversation import ConversationMemory
from agent_nexus.rag.vectorstore import VectorStoreManager
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.api.dependencies")


@lru_cache
def get_vector_store_manager() -> VectorStoreManager:
    """Get singleton VectorStoreManager instance."""
    logger.info("Initializing VectorStoreManager")
    return VectorStoreManager()


@lru_cache
def get_conversation_memory() -> ConversationMemory:
    """Get singleton ConversationMemory instance."""
    return ConversationMemory()


def get_supervisor_graph(vector_store_manager: VectorStoreManager | None = None) -> Any:
    """Get a compiled supervisor graph.

    Not cached — creates a new graph per request to ensure fresh state.
    """
    vsm = vector_store_manager or get_vector_store_manager()
    return create_supervisor_graph(vectorstore=vsm.vectorstore)
