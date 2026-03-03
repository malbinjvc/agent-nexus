"""Research agent specialized in web search and information gathering."""

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from agent_nexus.tools.calculator import calculator, get_current_datetime
from agent_nexus.tools.web_search import get_search_tool
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.agents.researcher")

RESEARCHER_SYSTEM_PROMPT = """You are a research specialist AI agent. Your role is to find accurate, \
up-to-date information using web search and analytical tools.

Guidelines:
- Always search for information before making claims about current events or data.
- Cross-reference multiple sources when possible.
- Clearly distinguish between facts and opinions.
- Include relevant dates to establish information recency.
- If you cannot find reliable information, say so honestly.
- Provide concise but comprehensive answers.
- Use the calculator for any numerical analysis needed."""


def create_researcher_agent(llm: ChatOpenAI) -> AgentExecutor:
    """Create a research agent with web search and utility tools.

    Args:
        llm: The language model to use for the agent.

    Returns:
        Configured AgentExecutor for research tasks.
    """
    tools = [
        get_search_tool(),
        calculator,
        get_current_datetime,
    ]

    prompt = ChatPromptTemplate.from_messages([
        ("system", RESEARCHER_SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)

    logger.info("Researcher agent created with %d tools", len(tools))

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        max_iterations=5,
        handle_parsing_errors=True,
        return_intermediate_steps=False,
    )
