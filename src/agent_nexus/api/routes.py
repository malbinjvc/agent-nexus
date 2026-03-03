"""FastAPI route handlers."""

import json
from typing import Annotated, AsyncGenerator

from fastapi import APIRouter, Depends, HTTPException, Security
from fastapi.security import APIKeyHeader
from langchain_core.messages import HumanMessage
from sse_starlette.sse import EventSourceResponse

from agent_nexus import __version__
from agent_nexus.api.dependencies import (
    get_conversation_memory,
    get_supervisor_graph,
    get_vector_store_manager,
)
from agent_nexus.api.schemas import (
    ChatRequest,
    ChatResponse,
    DocumentIngestRequest,
    DocumentIngestResponse,
    HealthResponse,
    RAGQueryRequest,
    RAGQueryResponse,
)
from agent_nexus.config import settings
from agent_nexus.rag.retriever import create_rag_chain
from agent_nexus.tools.document_loader import load_text_content
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.api.routes")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    """Verify API key from request header. Skipped if no key is configured."""
    if not settings.api_key:
        return "no-auth"
    if not api_key or api_key != settings.api_key:
        raise HTTPException(status_code=403, detail="Invalid or missing API key")
    return api_key


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    vsm = get_vector_store_manager()
    try:
        doc_count = vsm.get_document_count()
    except Exception:
        doc_count = 0

    return HealthResponse(
        status="healthy",
        version=__version__,
        agents=["supervisor", "researcher", "writer", "rag_agent"],
        documents_indexed=doc_count,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, _: str = Depends(verify_api_key)):
    """Send a message to the multi-agent system.

    The supervisor will route your request to the appropriate agent(s)
    and return a synthesized response.
    """
    logger.info("Chat request (session: %s): %s", request.session_id, request.message[:100])

    memory = get_conversation_memory()
    memory.add_user_message(request.session_id, request.message)

    try:
        graph = get_supervisor_graph()

        history = memory.get_history(request.session_id)
        result = graph.invoke(
            {"messages": [HumanMessage(content=request.message)]},
        )

        response_text = result.get("final_response", "No response generated.")
        agents_used = list(result.get("agent_outputs", {}).keys())

        memory.add_ai_message(request.session_id, response_text)

        logger.info("Chat response generated (agents: %s)", agents_used)

        return ChatResponse(
            response=response_text,
            session_id=request.session_id,
            agents_used=agents_used,
        )
    except Exception as e:
        logger.error("Chat error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="An internal error occurred. Please try again.")


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest, _: str = Depends(verify_api_key)):
    """Stream a response from the multi-agent system using Server-Sent Events."""
    logger.info("Stream request (session: %s): %s", request.session_id, request.message[:100])

    async def event_generator() -> AsyncGenerator[dict, None]:
        try:
            graph = get_supervisor_graph()

            yield {"event": "status", "data": json.dumps({"status": "routing"})}

            result = graph.invoke(
                {"messages": [HumanMessage(content=request.message)]},
            )

            agents_used = list(result.get("agent_outputs", {}).keys())
            for agent in agents_used:
                yield {
                    "event": "agent",
                    "data": json.dumps({"agent": agent, "status": "completed"}),
                }

            response_text = result.get("final_response", "No response generated.")

            # Simulate streaming by chunking the response
            words = response_text.split()
            chunk = []
            for word in words:
                chunk.append(word)
                if len(chunk) >= 5:
                    yield {
                        "event": "token",
                        "data": json.dumps({"content": " ".join(chunk) + " "}),
                    }
                    chunk = []
            if chunk:
                yield {"event": "token", "data": json.dumps({"content": " ".join(chunk)})}

            yield {
                "event": "done",
                "data": json.dumps({"agents_used": agents_used}),
            }
        except Exception as e:
            logger.error("Stream error: %s", e, exc_info=True)
            yield {"event": "error", "data": json.dumps({"error": "An internal error occurred."})}

    return EventSourceResponse(event_generator())


@router.post("/documents/ingest", response_model=DocumentIngestResponse)
async def ingest_document(request: DocumentIngestRequest, _: str = Depends(verify_api_key)):
    """Ingest a document into the RAG vector store."""
    logger.info("Ingesting document from source: %s", request.source)

    try:
        chunks = load_text_content(request.content, source=request.source)
        vsm = get_vector_store_manager()
        ids = vsm.add_documents(chunks)
        total = vsm.get_document_count()

        return DocumentIngestResponse(
            message=f"Successfully ingested {len(ids)} chunks",
            chunks_added=len(ids),
            total_documents=total,
        )
    except Exception as e:
        logger.error("Ingestion error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="An internal error occurred. Please try again.")


@router.post("/documents/query", response_model=RAGQueryResponse)
async def query_documents(request: RAGQueryRequest, _: str = Depends(verify_api_key)):
    """Query ingested documents using RAG."""
    logger.info("RAG query: %s", request.question[:100])

    try:
        vsm = get_vector_store_manager()
        if vsm.get_document_count() == 0:
            raise HTTPException(
                status_code=400,
                detail="No documents indexed. Please ingest documents first.",
            )

        rag_chain = create_rag_chain(vsm)
        answer = rag_chain.invoke(request.question)

        docs = vsm.similarity_search(request.question, k=4)

        return RAGQueryResponse(answer=answer, source_documents=len(docs))
    except HTTPException:
        raise
    except Exception as e:
        logger.error("RAG query error: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail="An internal error occurred. Please try again.")


@router.get("/sessions")
async def list_sessions(_: str = Depends(verify_api_key)):
    """List active conversation sessions."""
    memory = get_conversation_memory()
    sessions = memory.get_active_sessions()
    return {"sessions": sessions, "count": len(sessions)}


@router.delete("/sessions/{session_id}")
async def clear_session(session_id: str, _: str = Depends(verify_api_key)):
    """Clear conversation history for a session."""
    memory = get_conversation_memory()
    memory.clear_session(session_id)
    return {"message": f"Session '{session_id}' cleared"}
