"""Application configuration using pydantic-settings."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenAI
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # App
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    app_debug: bool = False
    log_level: str = "INFO"
    api_key: str = ""

    # Vector Store
    chroma_persist_dir: str = "./chroma_data"
    chroma_collection_name: str = "agent_nexus"

    # Agent
    max_agent_iterations: int = 10
    agent_timeout_seconds: int = 120

    # Web Search
    tavily_api_key: str = ""


settings = Settings()
