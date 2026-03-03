"""Basic chat example using the AgentNexus multi-agent system.

This example demonstrates how to interact with the supervisor agent
that automatically routes your requests to the appropriate specialized agent.

Usage:
    python examples/basic_chat.py
"""

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from agent_nexus.agents.supervisor import create_supervisor_graph

load_dotenv()


def main():
    print("=" * 60)
    print("  AgentNexus - Multi-Agent Chat")
    print("=" * 60)
    print("\nInitializing agents...")

    graph = create_supervisor_graph()
    print("Agents ready: researcher, writer, rag_agent\n")

    queries = [
        "What are the latest trends in AI agent frameworks in 2025?",
        "Write a concise summary of why multi-agent systems are useful for businesses.",
    ]

    for query in queries:
        print(f"\n{'─' * 60}")
        print(f"User: {query}")
        print(f"{'─' * 60}")

        result = graph.invoke({"messages": [HumanMessage(content=query)]})

        response = result.get("final_response", "No response")
        agents = list(result.get("agent_outputs", {}).keys())

        print(f"\nAgents used: {', '.join(agents)}")
        print(f"\nResponse:\n{response}")

    print(f"\n{'=' * 60}")
    print("  Demo complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
