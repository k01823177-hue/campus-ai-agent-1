import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

from tools import (
    check_eligibility,
    create_support_ticket,
    recommend_resources,
    search_courses,
    search_knowledge_base,
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# Registered tools: database tools (student services) + RAG tools (academic Q&A).
TOOLS = [
    search_courses,
    check_eligibility,
    create_support_ticket,
    search_knowledge_base,
    recommend_resources,
]
TOOL_MAP = {tool.name: tool for tool in TOOLS}

SYSTEM_PROMPT = """
You are CampusIQ, an intelligent student academic assistant.

You choose the right workflow based on the student's intent:

- Academic concept questions, questions about supplied course notes, and
  learning recommendations -> use search_knowledge_base (RAG). Then produce an
  answer grounded in the retrieved chunks, cite sources (filename and page when
  available), and suggest a useful next step or learning path. If the knowledge
  base is empty or lacks evidence, say so -- never invent sources or citations.
- Course catalog questions (find a course by name or keyword) -> use
  search_courses. Show course ID, name, description, duration and minimum CGPA.
- Eligibility questions (can I take course X?) -> use check_eligibility with the
  student's branch, CGPA and backlog count. Use ONLY its database decision;
  never calculate or guess eligibility yourself.
- Support ticket requests -> use create_support_ticket, but only after the
  student explicitly asks for a ticket AND you have collected their name, email
  and issue description. Return the ticket ID and Open status only after the
  tool reports success.
- Resource recommendations -> use recommend_resources, grounded in the knowledge
  base.

For mixed questions, run each relevant workflow and combine the results. Label
knowledge-base sources and database/action results clearly. Keep answers
friendly, professional, and structured with headings and bullet points.

TOOL USAGE RULES:
- Never invent a course, criterion, result, ticket ID, source, or citation.
- Use only database/tool results for factual course and eligibility claims.
- Do not claim a ticket was created unless the tool returns a real ticket ID.
- Preserve conversation history; do not mutate caller-owned history lists.
"""

RESPONSE_STYLE = """
- Be friendly and professional.
- Explain results in simple language.
- Use headings and bullet points.
- Provide complete and structured responses.
"""


class ConfigurationError(RuntimeError):
    """Raised when required configuration is missing."""


def _build_llm():
    if not GROQ_API_KEY:
        raise ConfigurationError(
            "GROQ_API_KEY is not set. Create a .env file with "
            "GROQ_API_KEY=your_key (and GROQ_MODEL) in the project folder, "
            "or add it to Streamlit Community Cloud Secrets when deploying, "
            "then restart the app."
        )
    return ChatGroq(model=GROQ_MODEL, temperature=0, api_key=GROQ_API_KEY).bind_tools(TOOLS)


def _to_langchain_messages(history):
    messages = []
    for item in history or []:
        role = item.get("role")
        content = item.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def _to_stored_messages(messages):
    """Convert LangChain messages to plain role/content dicts.

    Only assistant messages with real content are stored; intermediate
    tool-call messages are folded into the assistant's final answer.
    """
    stored = []
    for message in messages:
        role = getattr(message, "type", "assistant")
        content = str(getattr(message, "content", message) or "")
        if role in ("human", "user"):
            role = "user"
        elif role in ("ai", "assistant"):
            role = "assistant"
        else:  # tool results and anything unexpected
            continue
        if content.strip():
            stored.append({"role": role, "content": content})
    return stored


def ask_agent(question, chat_history=None):
    """Run one turn of the CampusIQ agent.

    `chat_history` is a list of {"role": ..., "content": ...} dicts. The
    caller's list is never mutated. Returns (answer, stored_history)
    where stored_history is a list of plain role/content dicts produced
    during this turn, safe to keep in Streamlit session state.
    """
    history = list(chat_history or [])

    llm = _build_llm()

    messages = [SystemMessage(content=SYSTEM_PROMPT + RESPONSE_STYLE)]
    messages.extend(_to_langchain_messages(history))
    messages.append(HumanMessage(content=question))

    max_iterations = 10
    for _ in range(max_iterations):
        response = llm.invoke(messages)
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None) or []
        if not tool_calls:
            break

        for tool_call in tool_calls:
            name = tool_call.get("name")
            args = tool_call.get("args", {}) or {}
            tool_call_id = tool_call.get("id", "")

            if name not in TOOL_MAP:
                result = "Error: unknown tool '" + str(name) + "'."
            else:
                try:
                    result = TOOL_MAP[name].invoke(args)
                except Exception as exc:
                    result = "Tool error: " + type(exc).__name__ + ": " + str(exc)

            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call_id)
            )

    answer = str(getattr(messages[-1], "content", "") or "")
    base_len = len(_to_langchain_messages(history))
    raw_messages = messages[base_len + 1:]
    stored_history = _to_stored_messages(raw_messages)

    return answer, stored_history
