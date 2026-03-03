"""Embedding model management."""

from langchain_openai import OpenAIEmbeddings

from agent_nexus.config import settings
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.rag.embeddings")


def get_embedding_model() -> OpenAIEmbeddings:
    """Get the configured OpenAI embedding model.

    Returns:
        Configured OpenAIEmbeddings instance.
    """
    logger.info("Initializing embedding model: %s", settings.openai_embedding_model)
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )
