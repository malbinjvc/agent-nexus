"""FastAPI application entry point for AgentNexus."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from agent_nexus import __version__
from agent_nexus.api.routes import router
from agent_nexus.config import settings
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.main")

ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:8000",
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler for startup/shutdown."""
    logger.info("AgentNexus v%s starting up", __version__)
    logger.info("Multi-agent system initialized: researcher, writer, rag_agent")
    yield
    logger.info("AgentNexus shutting down")


app = FastAPI(
    title="AgentNexus",
    description="Multi-Agent AI Orchestration System built with LangGraph. "
    "Routes requests to specialized agents (researcher, writer, RAG) via a "
    "supervisor architecture for intelligent task completion.",
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs" if settings.app_debug else None,
    redoc_url="/redoc" if settings.app_debug else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "AgentNexus",
        "version": __version__,
        "description": "Multi-Agent AI Orchestration System",
        "docs": "/docs",
        "health": "/api/v1/health",
    }
