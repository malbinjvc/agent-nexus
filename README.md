# AgentNexus

**Production-ready Multi-Agent AI Orchestration System built with LangGraph**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2+-green.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-teal.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

AgentNexus is a multi-agent orchestration system that uses a **supervisor architecture** to intelligently route user requests to specialized AI agents. Built with LangGraph's state machine, it coordinates research, writing, and document Q&A agents through a single unified API.

---

## Architecture

```
                    ┌─────────────────────────────────┐
                    │          FastAPI Server          │
                    │    /chat  /documents  /stream    │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │      Supervisor Agent            │
                    │   (LangGraph StateGraph)         │
                    │                                  │
                    │  Analyzes request → Routes to    │
                    │  best agent → Evaluates output   │
                    │  → Routes again or FINISH        │
                    └──┬──────────┬──────────┬────────┘
                       │          │          │
              ┌────────▼──┐ ┌────▼─────┐ ┌──▼──────────┐
              │ Researcher │ │  Writer  │ │  RAG Agent  │
              │            │ │          │ │             │
              │ • Web      │ │ • Content│ │ • Document  │
              │   Search   │ │   Gen    │ │   Retrieval │
              │ • Calculator│ │ • Text  │ │ • Semantic  │
              │ • Date/Time│ │   Analysis│ │   Search   │
              └────────────┘ └──────────┘ └──────┬──────┘
                                                  │
                                         ┌────────▼────────┐
                                         │  ChromaDB        │
                                         │  Vector Store    │
                                         └─────────────────┘
```

### How It Works

1. **User sends a request** via REST API (`/api/v1/chat`)
2. **Supervisor analyzes** the request using structured output (GPT-4o)
3. **Routes to the best agent** — researcher for facts, writer for content, RAG for documents
4. **Agent executes** with its specialized tools and returns output
5. **Supervisor evaluates** — routes to another agent or finishes
6. **Response returned** with metadata about which agents were used

---

## Features

- **LangGraph Supervisor** — State machine orchestration with conditional routing and multi-agent chaining
- **Research Agent** — Web search (DuckDuckGo/Tavily), calculator, real-time data
- **Writer Agent** — Content generation, text analysis, readability scoring
- **RAG Agent** — Document Q&A with ChromaDB vector store and semantic retrieval
- **FastAPI REST API** — Full API with Swagger docs, SSE streaming, session management
- **Conversation Memory** — Multi-session conversation history with automatic trimming
- **Streaming Support** — Server-Sent Events for real-time token streaming
- **Docker Ready** — Single-command deployment with Docker Compose

---

## Quick Start

### Prerequisites

- Python 3.11+
- OpenAI API key

### Installation

```bash
# Clone the repository
git clone https://github.com/malbinjvc/agent-nexus.git
cd agent-nexus

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"

# Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### Run the Server

```bash
uvicorn agent_nexus.main:app --reload
```

The API is now available at `http://localhost:8000` with interactive docs at `/docs`.

### Docker

```bash
docker compose up --build
```

---

## API Usage

### Chat with the Multi-Agent System

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "Research the latest developments in AI agents and write a brief summary",
    "session_id": "demo"
  }'
```

**Response:**
```json
{
  "response": "AI agents have seen significant advancement in 2025...",
  "session_id": "demo",
  "agents_used": ["researcher", "writer"]
}
```

### Ingest Documents for RAG

```bash
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "content": "Your document text content here...",
    "source": "project_docs"
  }'
```

### Query Documents

```bash
curl -X POST http://localhost:8000/api/v1/documents/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What does the document say about the architecture?"}'
```

### Stream Responses (SSE)

```bash
curl -N http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "Explain quantum computing in simple terms"}'
```

---

## Project Structure

```
agent-nexus/
├── src/agent_nexus/
│   ├── main.py                 # FastAPI application
│   ├── config.py               # Pydantic settings management
│   ├── agents/
│   │   ├── supervisor.py       # LangGraph supervisor orchestration
│   │   ├── researcher.py       # Research agent (web search + tools)
│   │   ├── writer.py           # Content writer agent
│   │   └── rag_agent.py        # RAG document Q&A agent
│   ├── tools/
│   │   ├── web_search.py       # DuckDuckGo / Tavily search
│   │   ├── document_loader.py  # Document processing & chunking
│   │   └── calculator.py       # Math & utility tools
│   ├── rag/
│   │   ├── embeddings.py       # OpenAI embedding model
│   │   ├── vectorstore.py      # ChromaDB vector store manager
│   │   └── retriever.py        # RAG retrieval chain
│   ├── memory/
│   │   └── conversation.py     # Session-based conversation memory
│   ├── api/
│   │   ├── routes.py           # API route handlers
│   │   ├── schemas.py          # Pydantic request/response models
│   │   └── dependencies.py     # Dependency injection
│   └── utils/
│       ├── logger.py           # Structured logging
│       └── callbacks.py        # LangChain observability callbacks
├── tests/                      # Pytest test suite
├── examples/                   # Usage examples
├── pyproject.toml              # Modern Python packaging
├── Dockerfile                  # Container image
└── docker-compose.yml          # Docker Compose config
```

---

## Examples

Run the example scripts to see AgentNexus in action:

```bash
# Basic multi-agent chat
python examples/basic_chat.py

# Research-focused task
python examples/research_task.py

# Document Q&A with RAG
python examples/document_qa.py
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Orchestration | LangGraph StateGraph |
| LLM Framework | LangChain |
| Language Model | OpenAI GPT-4o |
| Embeddings | text-embedding-3-small |
| Vector Store | ChromaDB |
| REST API | FastAPI |
| Streaming | Server-Sent Events (SSE) |
| Validation | Pydantic v2 |
| Testing | Pytest + pytest-asyncio |
| Containerization | Docker |

---

## Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=agent_nexus --cov-report=term-missing

# Run specific test module
pytest tests/test_agents/test_supervisor.py -v
```

---

## API Documentation

Once the server is running, interactive API documentation is available at:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
