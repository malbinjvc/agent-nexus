"""Conversation memory management for multi-turn interactions."""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.memory.conversation")


MAX_SESSIONS = 1000


class ConversationMemory:
    """In-memory conversation history manager supporting multiple sessions."""

    def __init__(self, max_messages: int = 50) -> None:
        self._histories: dict[str, list[BaseMessage]] = {}
        self._max_messages = max_messages

    def add_user_message(self, session_id: str, content: str) -> None:
        """Add a user message to the session history."""
        if session_id not in self._histories:
            if len(self._histories) >= MAX_SESSIONS:
                oldest = next(iter(self._histories))
                del self._histories[oldest]
                logger.warning("Evicted oldest session %s (limit: %d)", oldest, MAX_SESSIONS)
            self._histories[session_id] = []
        self._histories[session_id].append(HumanMessage(content=content))
        self._trim(session_id)

    def add_ai_message(self, session_id: str, content: str) -> None:
        """Add an AI message to the session history."""
        if session_id not in self._histories:
            self._histories[session_id] = []
        self._histories[session_id].append(AIMessage(content=content))
        self._trim(session_id)

    def get_history(self, session_id: str) -> list[BaseMessage]:
        """Get the full conversation history for a session."""
        return list(self._histories.get(session_id, []))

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
