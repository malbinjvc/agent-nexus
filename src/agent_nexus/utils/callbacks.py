"""LangChain callback handlers for observability."""

from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.callbacks")


class AgentCallbackHandler(BaseCallbackHandler):
    """Callback handler that logs agent actions for observability."""

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        logger.debug("LLM call started with %d prompts", len(prompts))

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        total_tokens = response.llm_output.get("token_usage", {}) if response.llm_output else {}
        if total_tokens:
            logger.info(
                "LLM call completed | tokens: %s",
                total_tokens,
            )

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        tool_name = serialized.get("name", "unknown")
        logger.info("Tool started: %s", tool_name)

    def on_tool_end(self, output: str, *, run_id: UUID, **kwargs: Any) -> None:
        logger.info("Tool completed | output length: %d chars", len(str(output)))

    def on_agent_action(self, action: Any, **kwargs: Any) -> None:
        logger.info("Agent action: %s", action.tool)
