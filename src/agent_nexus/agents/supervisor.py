"""LangGraph-based supervisor agent that orchestrates specialized agents.

The supervisor uses a state machine to route user requests to the appropriate
specialized agent (researcher, writer, or RAG) and synthesizes their outputs
into a coherent response.

Architecture:
    User Request -> Supervisor -> [Router] -> Specialized Agent -> Response
                                    |
                                    ├── Researcher (web search, fact-finding)
                                    ├── Writer (content generation, editing)
                                    └── RAG Agent (document Q&A, retrieval)
"""

import operator
from typing import Annotated, Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from agent_nexus.agents.rag_agent import create_rag_agent
from agent_nexus.agents.researcher import create_researcher_agent
from agent_nexus.agents.writer import create_writer_agent
from agent_nexus.config import settings
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.agents.supervisor")


# --- State Definition ---


class AgentState(BaseModel):
    """State shared across the agent graph."""

    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)
    next_agent: str = ""
    agent_outputs: dict[str, str] = Field(default_factory=dict)
    iteration_count: int = 0
    final_response: str = ""


# --- Router Schema ---


class RouteDecision(BaseModel):
    """Structured output for the supervisor's routing decision."""

    reasoning: str = Field(description="Brief reasoning for the routing decision")
    next_agent: Literal["researcher", "writer", "rag_agent", "FINISH"] = Field(
        description="Which agent to route to, or FINISH if the task is complete"
    )


# --- Node Functions ---

SUPERVISOR_SYSTEM_PROMPT = """You are a supervisor AI that orchestrates a team of specialized agents.

Your team:
- **researcher**: Searches the web for current information, facts, data, and news. Use when the user needs up-to-date information or external data.
- **writer**: Creates, edits, and refines written content. Use for blog posts, emails, summaries, reports, and any content generation.
- **rag_agent**: Answers questions from uploaded documents using retrieval-augmented generation. Use when the user asks about specific documents or ingested knowledge.

Rules:
1. Analyze the user's request and route to the MOST appropriate agent.
2. If an agent has already responded and the task is complete, choose FINISH.
3. You can chain agents: e.g., researcher first to gather info, then writer to compose content.
4. Never route to more than 3 agents for a single request.
5. Always choose FINISH once you have a satisfactory response."""


def create_supervisor_node(llm: ChatOpenAI):
    """Create the supervisor routing node."""

    def supervisor_node(state: AgentState) -> dict[str, Any]:
        logger.info("Supervisor evaluating request (iteration %d)", state.iteration_count)

        if state.iteration_count >= settings.max_agent_iterations:
            logger.warning("Max iterations reached, forcing FINISH")
            return {"next_agent": "FINISH", "iteration_count": state.iteration_count + 1}

        structured_llm = llm.with_structured_output(RouteDecision)

        messages = [SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT)] + list(state.messages)

        if state.agent_outputs:
            context = "\n\n".join(
                f"**{agent}** responded:\n{output}"
                for agent, output in state.agent_outputs.items()
            )
            messages.append(
                SystemMessage(content=f"Previous agent outputs:\n{context}")
            )

        decision = structured_llm.invoke(messages)
        logger.info(
            "Supervisor decision: %s (reason: %s)", decision.next_agent, decision.reasoning
        )

        return {
            "next_agent": decision.next_agent,
            "iteration_count": state.iteration_count + 1,
        }

    return supervisor_node


def create_agent_node(agent_name: str, agent_executor: Any):
    """Create a node that runs a specialized agent."""

    def agent_node(state: AgentState) -> dict[str, Any]:
        logger.info("Running agent: %s", agent_name)

        last_human_msg = ""
        for msg in reversed(state.messages):
            if isinstance(msg, HumanMessage):
                last_human_msg = msg.content
                break

        context = ""
        if state.agent_outputs:
            context = "\n\nContext from previous agents:\n" + "\n".join(
                f"- {k}: {v[:500]}" for k, v in state.agent_outputs.items()
            )

        input_text = f"{last_human_msg}{context}" if context else last_human_msg
        result = agent_executor.invoke({"input": input_text})
        output = result.get("output", str(result))

        logger.info("Agent %s completed (output: %d chars)", agent_name, len(output))

        return {
            "messages": [AIMessage(content=f"[{agent_name}]: {output}")],
            "agent_outputs": {**state.agent_outputs, agent_name: output},
        }

    return agent_node


def create_finish_node():
    """Create the final response synthesis node."""

    def finish_node(state: AgentState) -> dict[str, Any]:
        if state.agent_outputs:
            if len(state.agent_outputs) == 1:
                final = list(state.agent_outputs.values())[0]
            else:
                parts = []
                for agent, output in state.agent_outputs.items():
                    parts.append(output)
                final = "\n\n---\n\n".join(parts)
        else:
            final = "I wasn't able to process your request. Please try again."

        return {
            "final_response": final,
            "messages": [AIMessage(content=final)],
        }

    return finish_node


# --- Graph Construction ---


def route_to_agent(state: AgentState) -> str:
    """Route to the next agent based on supervisor decision."""
    if state.next_agent == "FINISH":
        return "finish"
    return state.next_agent


def create_supervisor_graph(vectorstore: Any = None) -> StateGraph:
    """Build and compile the multi-agent supervisor graph.

    Args:
        vectorstore: Optional ChromaDB vector store for the RAG agent.

    Returns:
        Compiled LangGraph StateGraph ready for invocation.
    """
    llm = ChatOpenAI(
        model=settings.openai_model,
        api_key=settings.openai_api_key,
        temperature=0,
    )

    # Create agent executors
    researcher = create_researcher_agent(llm)
    writer = create_writer_agent(llm)
    rag_agent = create_rag_agent(llm, vectorstore)

    # Build graph
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("supervisor", create_supervisor_node(llm))
    graph.add_node("researcher", create_agent_node("researcher", researcher))
    graph.add_node("writer", create_agent_node("writer", writer))
    graph.add_node("rag_agent", create_agent_node("rag_agent", rag_agent))
    graph.add_node("finish", create_finish_node())

    # Set entry point
    graph.set_entry_point("supervisor")

    # Add conditional edges from supervisor
    graph.add_conditional_edges(
        "supervisor",
        route_to_agent,
        {
            "researcher": "researcher",
            "writer": "writer",
            "rag_agent": "rag_agent",
            "finish": "finish",
        },
    )

    # All agents route back to supervisor for evaluation
    graph.add_edge("researcher", "supervisor")
    graph.add_edge("writer", "supervisor")
    graph.add_edge("rag_agent", "supervisor")

    # Finish goes to END
    graph.add_edge("finish", END)

    logger.info("Supervisor graph compiled successfully")
    return graph.compile()
