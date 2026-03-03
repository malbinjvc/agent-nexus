"""Document Q&A example using the RAG pipeline.

This example demonstrates:
1. Ingesting a document into the vector store
2. Querying the document using the RAG agent
3. Getting answers grounded in the document content

Usage:
    python examples/document_qa.py
"""

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agent_nexus.agents.supervisor import create_supervisor_graph
from agent_nexus.rag.vectorstore import VectorStoreManager
from agent_nexus.tools.document_loader import load_text_content

load_dotenv()

SAMPLE_DOCUMENT = """
AgentNexus Architecture Overview
=================================

AgentNexus is a multi-agent AI orchestration system built on LangGraph. It uses a
supervisor pattern where a central supervisor agent routes incoming requests to
specialized worker agents based on the task requirements.

Core Components:
1. Supervisor Agent: Uses GPT-4o to analyze requests and route to appropriate agents.
   It maintains a state graph that tracks agent outputs and decides when to finish.

2. Research Agent: Equipped with web search tools (DuckDuckGo, Tavily) and a calculator.
   Specializes in finding current information and data analysis.

3. Writer Agent: Focuses on content creation with text analysis tools.
   Handles blog posts, emails, reports, and creative writing tasks.

4. RAG Agent: Uses ChromaDB vector store for document retrieval.
   Answers questions grounded in uploaded documents using semantic search.

Technical Stack:
- LangGraph for agent orchestration and state management
- LangChain for LLM abstractions and tool integration
- FastAPI for REST API endpoints with SSE streaming
- ChromaDB for vector storage and semantic search
- OpenAI GPT-4o and text-embedding-3-small models

The system supports multi-turn conversations with session-based memory,
document ingestion via API, and real-time streaming responses.
"""


def main():
    print("=" * 60)
    print("  AgentNexus - Document Q&A Demo")
    print("=" * 60)

    # Step 1: Ingest document
    print("\n[1/3] Ingesting sample document into vector store...")
    vsm = VectorStoreManager()
    chunks = load_text_content(SAMPLE_DOCUMENT, source="architecture_overview")
    ids = vsm.add_documents(chunks)
    print(f"      Ingested {len(ids)} chunks")

    # Step 2: Create graph with vector store
    print("[2/3] Creating multi-agent graph with RAG support...")
    graph = create_supervisor_graph(vectorstore=vsm.vectorstore)

    # Step 3: Ask questions about the document
    questions = [
        "What are the core components of AgentNexus?",
        "What technology is used for vector storage?",
        "How does the supervisor agent make routing decisions?",
    ]

    print("[3/3] Querying documents...\n")

    for question in questions:
        print(f"{'─' * 60}")
        print(f"Q: {question}")

        result = graph.invoke({"messages": [HumanMessage(content=question)]})
        response = result.get("final_response", "No response")
        agents = list(result.get("agent_outputs", {}).keys())

        print(f"Agents: {', '.join(agents)}")
        print(f"A: {response}\n")

    # Cleanup
    vsm.delete_collection()
    print(f"{'=' * 60}")
    print("  Demo complete! Vector store cleaned up.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
