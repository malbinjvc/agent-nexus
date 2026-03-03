# AgentNexus Architecture

## Overview

AgentNexus uses a **supervisor pattern** built on LangGraph's StateGraph. The supervisor is a central routing agent that analyzes incoming requests and delegates to specialized worker agents.

## Design Decisions

### Why LangGraph over CrewAI / AutoGen?

- **Fine-grained control**: LangGraph's state machine gives explicit control over agent routing and state transitions
- **Conditional edges**: The supervisor can dynamically choose agents based on previous outputs
- **Streaming native**: LangGraph integrates natively with LangChain's streaming infrastructure
- **Persistence**: State can be checkpointed and resumed

### Agent Communication

Agents don't communicate directly with each other. All communication flows through the supervisor:

```
User → Supervisor → Agent A → Supervisor → Agent B → Supervisor → User
```

This pattern prevents runaway agent loops and keeps the orchestration predictable.

### RAG Pipeline

The RAG pipeline uses a standard retrieve-then-generate pattern:

1. Documents are chunked using `RecursiveCharacterTextSplitter` (1000 chars, 200 overlap)
2. Chunks are embedded using OpenAI `text-embedding-3-small`
3. Embeddings are stored in ChromaDB with persistence
4. At query time, top-k similar chunks are retrieved and injected into the LLM prompt

### API Design

- REST endpoints for synchronous chat and document operations
- SSE endpoint for streaming responses
- Session-based conversation memory (in-memory, suitable for single-instance deployment)
- Pydantic v2 models for request/response validation
