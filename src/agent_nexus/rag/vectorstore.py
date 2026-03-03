"""ChromaDB vector store management for RAG pipeline."""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from agent_nexus.config import settings
from agent_nexus.rag.embeddings import get_embedding_model
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.rag.vectorstore")


class VectorStoreManager:
    """Manages ChromaDB vector store lifecycle and operations."""

    def __init__(self) -> None:
        self._vectorstore: Chroma | None = None
        self._embedding_model = get_embedding_model()

    @property
    def vectorstore(self) -> Chroma:
        """Get or initialize the vector store."""
        if self._vectorstore is None:
            self._vectorstore = self._initialize_store()
        return self._vectorstore

    def _initialize_store(self) -> Chroma:
        """Initialize ChromaDB with persistence."""
        persist_dir = Path(settings.chroma_persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Initializing ChromaDB (collection: %s, dir: %s)",
            settings.chroma_collection_name,
            persist_dir,
        )

        return Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=self._embedding_model,
            persist_directory=str(persist_dir),
        )

    def add_documents(self, documents: list[Document]) -> list[str]:
        """Add documents to the vector store.

        Args:
            documents: List of LangChain Document objects to ingest.

        Returns:
            List of document IDs that were added.
        """
        if not documents:
            logger.warning("No documents to add")
            return []

        ids = self.vectorstore.add_documents(documents)
        logger.info("Added %d documents to vector store", len(ids))
        return ids

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """Search for similar documents.

        Args:
            query: Search query string.
            k: Number of results to return.

        Returns:
            List of matching documents.
        """
        results = self.vectorstore.similarity_search(query, k=k)
        logger.info("Similarity search returned %d results for: %s", len(results), query[:50])
        return results

    def get_document_count(self) -> int:
        """Get the total number of documents in the store."""
        collection = self.vectorstore._collection
        return collection.count()

    def delete_collection(self) -> None:
        """Delete the entire collection. Use with caution."""
        logger.warning("Deleting collection: %s", settings.chroma_collection_name)
        self.vectorstore.delete_collection()
        self._vectorstore = None
