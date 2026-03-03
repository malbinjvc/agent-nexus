"""Document loading and processing tools."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.tools.document_loader")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def load_text_file(file_path: str) -> list[Document]:
    """Load a text file and split into chunks."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    content = path.read_text(encoding="utf-8")
    docs = [Document(page_content=content, metadata={"source": str(path), "type": "text"})]
    return text_splitter.split_documents(docs)


def load_text_content(content: str, source: str = "user_input") -> list[Document]:
    """Split raw text content into document chunks."""
    docs = [Document(page_content=content, metadata={"source": source, "type": "text"})]
    return text_splitter.split_documents(docs)


@tool
def process_document(content: str) -> str:
    """Process and summarize a document's content.

    Args:
        content: The text content to process.

    Returns:
        Summary of the document structure and key information.
    """
    chunks = load_text_content(content)
    word_count = sum(len(chunk.page_content.split()) for chunk in chunks)

    return (
        f"Document processed successfully:\n"
        f"- Total chunks: {len(chunks)}\n"
        f"- Approximate word count: {word_count}\n"
        f"- First chunk preview: {chunks[0].page_content[:200]}..."
    )
