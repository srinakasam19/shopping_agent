"""Streamlit UI for the AI Shopping Agent."""

import os

import streamlit as st

from src.agent import MODEL_NAME, build_agent, chat_with_trace
from src.tools import get_catalog_categories, get_recent_orders

st.set_page_config(page_title="AI Shopping Agent", page_icon="🛒", layout="centered")

SAMPLE_QUESTIONS = [
    "Find me organic honey under $20 with 4.5+ rating",
    "Show organic snacks under $10",
    "What's the best rated coffee?",
    "Find dairy alternatives rated 4.5 or higher",
    "Cheapest grains you have?",
]

if "messages" not in st.session_state:
    st.session_state.messages = []


@st.cache_resource
def get_agent():
    """Build the agent once and cache it for the session."""
    return build_agent()


def _render_tool_trace(trace: list[dict]) -> None:
    """Display tool calls made by the agent in a collapsible expander."""
    if not trace:
        return
    label = f"🔧 Agent Tool Trace ({len(trace)} call{'s' if len(trace) != 1 else ''})"
    with st.expander(label, expanded=False):
        for step in trace:
            args_str = ", ".join(f"{k}={v!r}" for k, v in step["args"].items())
            st.markdown(f"- **`{step['tool']}({args_str})`** → {step['summary']}")


# ── Main Guard ───────────────────────────────────────────────────────────────
if not os.getenv("GROQ_API_KEY"):
    st.title("🛒 AI Shopping Agent")
    st.error("**GROQ_API_KEY** is not set. Add it to a `.env` file in the project root.")
    st.stop()

agent = get_agent()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🛒 AI Shopping Agent")
    st.caption(f"Model: `{MODEL_NAME}` • GroqCloud")
    st.divider()

    if st.button("➕ New chat", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("#### 💡 Try asking")
    pending = None
    for q in SAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            pending = q

    st.divider()
    with st.expander("📦 Store Categories (32 items)", expanded=False):
        for cat in get_catalog_categories():
            st.caption(f"• **{cat['category']}** ({cat['count']})")

    orders = get_recent_orders(limit=5)
    with st.expander(f"🧾 Recent Orders ({len(orders)})", expanded=bool(orders)):
        if not orders:
            st.caption("No orders yet. Ask the agent to buy something!")
        else:
            for o in orders:
                st.caption(f"**#{o['id']}** {o['product_name']} — ${o['price']:.2f}")

# ── Main Chat ────────────────────────────────────────────────────────────────
st.title("🛒 AI Shopping Agent")
st.caption("Search products, inspect ratings, and place orders via LangChain tool-calling.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant" and m.get("trace"):
            _render_tool_trace(m["trace"])

prompt = st.chat_input("Ask for a product or place an order…") or pending

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                reply, trace = chat_with_trace(agent, st.session_state.messages)
            except Exception as e:
                reply, trace = f"Sorry, something went wrong: `{e}`", []
        st.markdown(reply)
        _render_tool_trace(trace)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "trace": trace}
    )
