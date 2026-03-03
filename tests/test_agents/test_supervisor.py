"""Tests for the supervisor agent orchestration."""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent_nexus.agents.supervisor import (
    AgentState,
    RouteDecision,
    create_finish_node,
    route_to_agent,
)


class TestAgentState:
    """Tests for AgentState model."""

    def test_default_state(self):
        state = AgentState()
        assert state.messages == []
        assert state.next_agent == ""
        assert state.agent_outputs == {}
        assert state.iteration_count == 0
        assert state.final_response == ""

    def test_state_with_messages(self):
        msg = HumanMessage(content="Hello")
        state = AgentState(messages=[msg])
        assert len(state.messages) == 1
        assert state.messages[0].content == "Hello"

    def test_state_with_agent_outputs(self):
        state = AgentState(
            agent_outputs={"researcher": "Found info about AI agents"},
        )
        assert "researcher" in state.agent_outputs


class TestRouteDecision:
    """Tests for RouteDecision schema."""

    def test_valid_route_to_researcher(self):
        decision = RouteDecision(
            reasoning="User wants current info",
            next_agent="researcher",
        )
        assert decision.next_agent == "researcher"

    def test_valid_route_to_finish(self):
        decision = RouteDecision(
            reasoning="Task is complete",
            next_agent="FINISH",
        )
        assert decision.next_agent == "FINISH"


class TestRouting:
    """Tests for route_to_agent function."""

    def test_route_to_researcher(self):
        state = AgentState(next_agent="researcher")
        assert route_to_agent(state) == "researcher"

    def test_route_to_writer(self):
        state = AgentState(next_agent="writer")
        assert route_to_agent(state) == "writer"

    def test_route_to_rag_agent(self):
        state = AgentState(next_agent="rag_agent")
        assert route_to_agent(state) == "rag_agent"

    def test_route_to_finish(self):
        state = AgentState(next_agent="FINISH")
        assert route_to_agent(state) == "finish"


class TestFinishNode:
    """Tests for the finish node."""

    def test_single_agent_output(self):
        finish = create_finish_node()
        state = AgentState(
            agent_outputs={"researcher": "AI agents are autonomous systems."},
        )
        result = finish(state)
        assert result["final_response"] == "AI agents are autonomous systems."

    def test_multiple_agent_outputs(self):
        finish = create_finish_node()
        state = AgentState(
            agent_outputs={
                "researcher": "Found research data.",
                "writer": "Composed the article.",
            },
        )
        result = finish(state)
        assert "Found research data." in result["final_response"]
        assert "Composed the article." in result["final_response"]

    def test_no_agent_outputs(self):
        finish = create_finish_node()
        state = AgentState()
        result = finish(state)
        assert "unable to process" in result["final_response"].lower()
