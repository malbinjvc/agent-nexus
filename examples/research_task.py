"""Research task example showing the researcher agent in action.

This example sends research-focused queries to the multi-agent system
and demonstrates how the supervisor delegates to the researcher agent.

Usage:
    python examples/research_task.py
"""

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agent_nexus.agents.supervisor import create_supervisor_graph

load_dotenv()


def main():
    print("=" * 60)
    print("  AgentNexus - Research Agent Demo")
    print("=" * 60)

    graph = create_supervisor_graph()
    print("\nGraph compiled. Sending research query...\n")

    query = (
        "Research the current state of LangGraph and LangChain ecosystem. "
        "What are the key features, recent updates, and how do they compare "
        "to other agent frameworks like CrewAI and AutoGen?"
    )

    print(f"Query: {query}\n")
    print("Processing (this may take a moment)...\n")

    result = graph.invoke({"messages": [HumanMessage(content=query)]})

    response = result.get("final_response", "No response")
    agents = list(result.get("agent_outputs", {}).keys())
    iterations = result.get("iteration_count", 0)

    print(f"Agents used: {', '.join(agents)}")
    print(f"Iterations: {iterations}")
    print(f"\n{'─' * 60}")
    print(f"Research Results:\n{response}")
    print(f"{'─' * 60}")


if __name__ == "__main__":
    main()
