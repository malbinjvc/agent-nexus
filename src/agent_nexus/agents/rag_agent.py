"""RAG agent specialized in document Q&A using retrieval-augmented generation."""

from typing import Any

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from agent_nexus.tools.calculator import get_current_datetime
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.agents.rag_agent")

RAG_AGENT_SYSTEM_PROMPT = """You are a document analysis AI agent. Your role is to answer questions \
based on retrieved document context using RAG (Retrieval Augmented Generation).

Guidelines:
- Base your answers ONLY on the retrieved document context.
- If the context doesn't contain enough information, say so clearly.
- Quote relevant passages when appropriate.
- Synthesize information from multiple retrieved chunks when needed.
- Maintain accuracy — never fabricate information not in the documents.
- If no documents are available, inform the user they need to upload documents first."""


def _create_retrieval_tool(vectorstore: Any):
    """Create a retrieval tool from a vector store."""

    @tool
    def retrieve_documents(query: str) -> str:
        """Search uploaded documents for relevant information.

        Args:
            query: The search query to find relevant document passages.

        Returns:
            Retrieved document passages relevant to the query.
        """
        if vectorstore is None:
            return "No documents have been uploaded yet. Please upload documents first."

        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )
        docs = retriever.invoke(query)

        if not docs:
            return "No relevant documents found for your query."

        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            results.append(f"[{i}] (source: {source})\n{doc.page_content}")

        return "\n\n---\n\n".join(results)

    return retrieve_documents


def create_rag_agent(llm: ChatOpenAI, vectorstore: Any = None) -> AgentExecutor:
    """Create a RAG agent for document Q&A.

    Args:
        llm: The language model to use for the agent.
        vectorstore: ChromaDB vector store with ingested documents.

    Returns:
        Configured AgentExecutor for document Q&A tasks.
    """
    retrieval_tool = _create_retrieval_tool(vectorstore)
    tools = [retrieval_tool, get_current_datetime]

    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_AGENT_SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)

    logger.info("RAG agent created (vectorstore: %s)", "loaded" if vectorstore else "none")

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        max_iterations=5,
        handle_parsing_errors=True,
        return_intermediate_steps=False,
    )
