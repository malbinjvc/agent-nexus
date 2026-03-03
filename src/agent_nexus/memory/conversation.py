"""Conversation memory management for multi-turn interactions."""

from collections import defaultdict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.memory.conversation")


class ConversationMemory:
    """In-memory conversation history manager supporting multiple sessions."""

    def __init__(self, max_messages: int = 50) -> None:
        self._histories: dict[str, list[BaseMessage]] = defaultdict(list)
        self._max_messages = max_messages

    def add_user_message(self, session_id: str, content: str) -> None:
        """Add a user message to the session history."""
        self._histories[session_id].append(HumanMessage(content=content))
        self._trim(session_id)

    def add_ai_message(self, session_id: str, content: str) -> None:
        """Add an AI message to the session history."""
        self._histories[session_id].append(AIMessage(content=content))
        self._trim(session_id)

    def get_history(self, session_id: str) -> list[BaseMessage]:
        """Get the full conversation history for a session."""
        return list(self._histories[session_id])

    def clear_session(self, session_id: str) -> None:
        """Clear conversation history for a session."""
        self._histories.pop(session_id, None)
        logger.info("Cleared history for session: %s", session_id)

    def get_active_sessions(self) -> list[str]:
        """Get list of active session IDs."""
        return list(self._histories.keys())

    def _trim(self, session_id: str) -> None:
        """Trim history to max_messages, keeping most recent."""
        history = self._histories[session_id]
        if len(history) > self._max_messages:
            self._histories[session_id] = history[-self._max_messages :]


# Global instance
conversation_memory = ConversationMemory()
