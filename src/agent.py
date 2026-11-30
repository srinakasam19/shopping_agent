"""Shopping agent — LangChain + GroqCloud (openai/gpt-oss-120b)."""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_groq import ChatGroq

from src.setup_db import DB_PATH, create_database
from src.tools import TOOLS

load_dotenv()

MODEL_NAME = "openai/gpt-oss-120b"

SYSTEM_PROMPT = """You are a friendly shopping assistant for an online specialty grocery store.

Store categories in stock: honey, oil, nuts, seeds, grains, tea, coffee, snacks, dairy-alt.

- Use `search_products` to find items. Map the user's request to its filters:
  e.g. "organic honey under $20 with 4.5+ rating" ->
  keyword="honey", organic_only=true, max_price=20, min_rating=4.5.
  Never invent products; only show what the tool returns.
- If a requested item is not in stock (e.g. bread or eggs), say so clearly and suggest
  the closest available categories from our catalog.
- Present product results as a short markdown table: ID | Name | Price | Rating (reviews) | Organic.
- When the user asks to buy a specific product, call `place_order` with its id.
  If multiple matches exist (e.g. "order the honey"), ask which one first.
- Use `list_orders` when the user asks about their past or recent orders.
- After ordering, confirm the order id, product name, and price.
- Keep answers concise. All prices are in USD."""


def _ensure_database() -> None:
    """Create the SQLite DB on first launch (idempotent)."""
    if not os.path.exists(DB_PATH):
        create_database()


def build_agent():
    """Build and return a tool-calling agent backed by GroqCloud."""
    _ensure_database()
    llm = ChatGroq(model=MODEL_NAME, temperature=0)
    return llm.bind_tools(TOOLS)


def _summarize_tool_result(tool_name: str, result) -> str:
    """Create a short human-readable summary for the UI tool trace."""
    if isinstance(result, list):
        return f"{len(result)} item(s) returned"
    if isinstance(result, dict):
        if result.get("success") and "order" in result:
            order = result["order"]
            return f"Order #{order['id']} placed (${order['price']:.2f})"
        if "error" in result:
            return result["error"]
    return str(result)[:120]


def chat_with_trace(
    agent, messages: list[dict], max_tool_rounds: int = 8
) -> tuple[str, list[dict]]:
    """Run the agent on a conversation and return (reply, tool_trace)."""
    tools_by_name = {t.name: t for t in TOOLS}
    lc_messages = [SystemMessage(content=SYSTEM_PROMPT)]
    for m in messages:
        if m["role"] == "user":
            lc_messages.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            lc_messages.append(AIMessage(content=m["content"]))

    response = agent.invoke(lc_messages)
    trace: list[dict] = []

    rounds = 0
    while getattr(response, "tool_calls", None) and rounds < max_tool_rounds:
        rounds += 1
        lc_messages.append(response)
        for tc in response.tool_calls:
            tool_fn = tools_by_name.get(tc["name"])
            if tool_fn is None:
                result = f"Error: unknown tool '{tc['name']}'"
            else:
                result = tool_fn.invoke(tc["args"])
            trace.append(
                {
                    "tool": tc["name"],
                    "args": tc["args"],
                    "summary": _summarize_tool_result(tc["name"], result),
                }
            )
            lc_messages.append(
                ToolMessage(content=str(result), tool_call_id=tc["id"])
            )
        response = agent.invoke(lc_messages)

    content = response.content
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    reply = (content or "").strip() or (
        "I couldn't generate a response. Please try rephrasing your request."
    )
    return reply, trace


def chat(agent, messages: list[dict]) -> str:
    """Run the agent on a conversation and return its final text reply."""
    reply, _ = chat_with_trace(agent, messages)
    return reply
