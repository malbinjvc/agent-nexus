"""Writer agent specialized in content generation and editing."""

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from agent_nexus.tools.calculator import get_current_datetime
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.agents.writer")

WRITER_SYSTEM_PROMPT = """You are a professional content writer AI agent. Your role is to create, \
edit, and refine written content of all types.

Capabilities:
- Blog posts, articles, and technical documentation
- Email drafts and business communications
- Summaries and reports from provided information
- Creative writing and copywriting
- Editing and improving existing text

Guidelines:
- Adapt your tone and style to the requested format.
- Structure content with clear headings and logical flow.
- Be concise and impactful — avoid filler words.
- When editing, preserve the original author's voice while improving clarity.
- Ask clarifying questions (in your response) if the request is ambiguous."""


@tool
def word_count(text: str) -> str:
    """Count words, sentences, and paragraphs in the given text.

    Args:
        text: The text to analyze.

    Returns:
        Word count statistics.
    """
    words = len(text.split())
    sentences = text.count(".") + text.count("!") + text.count("?")
    paragraphs = len([p for p in text.split("\n\n") if p.strip()])
    return f"Words: {words}, Sentences: {sentences}, Paragraphs: {paragraphs}"


@tool
def text_improver(text: str) -> str:
    """Analyze text and suggest improvements for clarity and readability.

    Args:
        text: The text to analyze.

    Returns:
        Analysis and improvement suggestions.
    """
    avg_word_length = (
        sum(len(w) for w in text.split()) / max(len(text.split()), 1)
    )
    long_sentences = [s for s in text.split(". ") if len(s.split()) > 25]

    suggestions = []
    if avg_word_length > 6:
        suggestions.append("Consider using simpler words for better readability.")
    if long_sentences:
        suggestions.append(
            f"Found {len(long_sentences)} long sentence(s) (>25 words). Consider splitting them."
        )
    if not suggestions:
        suggestions.append("Text readability looks good!")

    return "\n".join(suggestions)


def create_writer_agent(llm: ChatOpenAI) -> AgentExecutor:
    """Create a writer agent for content generation tasks.

    Args:
        llm: The language model to use for the agent.

    Returns:
        Configured AgentExecutor for writing tasks.
    """
    tools = [word_count, text_improver, get_current_datetime]

    prompt = ChatPromptTemplate.from_messages([
        ("system", WRITER_SYSTEM_PROMPT),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)

    logger.info("Writer agent created with %d tools", len(tools))

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=False,
        max_iterations=5,
        handle_parsing_errors=True,
        return_intermediate_steps=False,
    )
