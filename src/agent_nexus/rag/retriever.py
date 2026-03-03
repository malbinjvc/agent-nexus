"""RAG retrieval chain for document Q&A."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from agent_nexus.config import settings
from agent_nexus.rag.vectorstore import VectorStoreManager
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.rag.retriever")

RAG_PROMPT_TEMPLATE = """Answer the question based only on the following context. \
If the context doesn't contain enough information, say so.

Context:
{context}

Question: {question}

Answer:"""


def format_docs(docs: list) -> str:
    """Format retrieved documents into a single context string."""
    return "\n\n---\n\n".join(
        f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
        for doc in docs
    )


def create_rag_chain(store_manager: VectorStoreManager):
    """Create a RAG chain for document Q&A.

    Args:
        store_manager: VectorStoreManager instance with ingested documents.

    Returns:
        A runnable RAG chain.
    """
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0,
    )

    retriever = store_manager.vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4},
    )

    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    logger.info("RAG chain created successfully")
    return chain
