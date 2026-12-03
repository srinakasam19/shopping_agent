"""Modern e-commerce Streamlit UI for the AI Shopping Assistant."""

from __future__ import annotations

import html
import os

import streamlit as st

from src.agent import MODEL_NAME, build_agent, chat_with_products
from src.tools import get_catalog_categories, get_recent_orders

st.set_page_config(
    page_title="AI Shopping Assistant",
    page_icon=":material/shopping_bag:",
    layout="wide",
)

SUGGESTED_QUERIES = [
    "Find organic honey under $20 with 4.5+ rating",
    "Show organic snacks under $10",
    "Find the best-rated coffee",
    "Find dairy alternatives rated 4.5 or higher",
    "Cheapest grains you have?",
]

CATEGORY_LABELS = {
    "honey": "Honey & Sweeteners",
    "oil": "Cooking Oils",
    "nuts": "Nuts",
    "seeds": "Seeds",
    "grains": "Grains & Oats",
    "tea": "Tea",
    "coffee": "Coffee",
    "snacks": "Snacks",
    "dairy-alt": "Dairy Alternatives",
}

if "messages" not in st.session_state:
    st.session_state.messages = []
if "queued_prompt" not in st.session_state:
    st.session_state.queued_prompt = None


def _on_pill_select() -> None:
    """Queue the clicked suggestion pill once and clear selection."""
    choice = st.session_state.get("suggested_query_pills")
    if choice:
        st.session_state.queued_prompt = choice
        st.session_state.suggested_query_pills = None


@st.cache_resource
def get_agent():
    """Build the LangChain + GroqCloud agent once and cache it."""
    return build_agent()


def _render_image_or_placeholder(product: dict) -> None:
    """Render product image_url if available, otherwise a clean placeholder."""
    image_url = product.get("image_url")
    if isinstance(image_url, str) and image_url.strip():
        src = image_url.strip()
        is_remote = src.startswith(("http://", "https://"))
        if is_remote or os.path.exists(src):
            try:
                st.image(src, alt=product["name"], width="stretch")
                return
            except Exception:
                pass

    category = html.escape(CATEGORY_LABELS.get(product.get("category", ""), "Grocery"))
    st.html(
        f"""
        <div style="
            background: #F4F4F5;
            border: 1px solid #E4E4E7;
            border-radius: 6px;
            height: 120px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #71717A;
            font-size: 12px;
            font-weight: 500;
            letter-spacing: 0.02em;
        ">
            {category}
        </div>
        """
    )


def _render_product_grid(products: list[dict], msg_idx: int) -> None:
    """Display returned products in a responsive 3-column card grid."""
    if not products:
        return

    with st.grid(3, gap="medium"):
        for product in products:
            with st.container(border=True, height="stretch"):
                _render_image_or_placeholder(product)

                title_row = product["name"]
                if product.get("is_organic"):
                    st.markdown(f"**{title_row}**  :green-badge[Organic]")
                else:
                    st.markdown(f"**{title_row}**")

                rating = product.get("average_rating", 0.0)
                reviews = product.get("review_count", 0)
                st.markdown(
                    f"**${product['price']:.2f}** &nbsp;·&nbsp; "
                    f":material/star: **{rating:.2f}** ({reviews} reviews)"
                )

                if product.get("description"):
                    st.caption(product["description"])

                product_url = product.get("url") or product.get("product_url")
                if isinstance(product_url, str) and product_url.strip():
                    st.link_button(
                        "View product",
                        url=product_url.strip(),
                        icon=":material/open_in_new:",
                        width="stretch",
                    )

                if st.button(
                    "Order now",
                    key=f"order_{msg_idx}_{product['id']}",
                    icon=":material/shopping_cart:",
                    type="primary",
                    width="stretch",
                ):
                    st.session_state.queued_prompt = (
                        f"Order product ID {product['id']} ({product['name']})"
                    )
                    st.rerun()


def _render_tool_trace(trace: list[dict]) -> None:
    """Display tool calls made by the agent in a collapsible compact block."""
    if not trace:
        return
    label = f"Agent tool trace ({len(trace)} call{'s' if len(trace) != 1 else ''})"
    with st.expander(label, expanded=False, icon=":material/build:"):
        for step in trace:
            args_str = ", ".join(f"{k}={v!r}" for k, v in step["args"].items())
            st.markdown(f"- **`{step['tool']}({args_str})`** → {step['summary']}")


# ── API Key Guard ────────────────────────────────────────────────────────────
if not os.getenv("GROQ_API_KEY"):
    st.title("AI Shopping Assistant")
    st.error(
        "GROQ_API_KEY is not set. Add it to a `.env` file in the project root.",
        title="Missing API key",
    )
    st.stop()

agent = get_agent()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### AI Shopping Assistant")
    st.caption(f"Powered by `{MODEL_NAME}` on GroqCloud")

    if st.button(
        "New shopping session",
        icon=":material/add:",
        type="primary",
        width="stretch",
    ):
        st.session_state.messages = []
        st.session_state.queued_prompt = None
        st.rerun()

    with st.expander("Store categories (32 items)", expanded=False, icon=":material/category:"):
        for cat in get_catalog_categories():
            label = CATEGORY_LABELS.get(cat["category"], cat["category"])
            st.caption(f"• **{label}** (`{cat['category']}`) — {cat['count']} items")

    sidebar_orders_slot = st.container()

# ── Header & Prominent Search Bar ────────────────────────────────────────────
st.title("AI Shopping Assistant")
st.caption(
    "Search our specialty grocery catalog in plain English, compare ratings, and place orders."
)

with st.container(border=True):
    with st.form("prominent_search_form", clear_on_submit=True, border=False):
        col_input, col_btn = st.columns([5, 1], vertical_alignment="bottom")
        with col_input:
            search_query = st.text_input(
                "Search products",
                placeholder="Search e.g. 'organic honey under $20 with 4.5+ rating'...",
                label_visibility="collapsed",
            )
        with col_btn:
            submitted = st.form_submit_button(
                "Search",
                icon=":material/search:",
                type="primary",
                width="stretch",
            )
        if submitted and search_query.strip():
            st.session_state.queued_prompt = search_query.strip()

    st.caption("Suggested queries")
    st.pills(
        "Suggested queries",
        SUGGESTED_QUERIES,
        key="suggested_query_pills",
        on_change=_on_pill_select,
        label_visibility="collapsed",
    )

# ── Chat History ─────────────────────────────────────────────────────────────
for idx, m in enumerate(st.session_state.messages):
    avatar = ":material/person:" if m["role"] == "user" else ":material/storefront:"
    with st.chat_message(m["role"], avatar=avatar):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            if m.get("products"):
                _render_product_grid(m["products"], msg_idx=idx)
            if m.get("trace"):
                _render_tool_trace(m["trace"])

# ── Handle New Prompt (from Chat Input, Search Bar, Pill, or Order Button) ───
chat_prompt = st.chat_input("Ask for a product, compare options, or place an order…")
prompt = chat_prompt or st.session_state.queued_prompt
st.session_state.queued_prompt = None

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(prompt)

    msg_idx = len(st.session_state.messages)
    with st.chat_message("assistant", avatar=":material/storefront:"):
        with st.status(":shimmer[Searching catalog & checking ratings...]", type="compact") as status:
            try:
                reply, trace, products = chat_with_products(agent, st.session_state.messages)
                status.update(label="Done", state="complete")
            except Exception as e:
                reply, trace, products = f"Sorry, something went wrong: `{e}`", [], []
                status.update(label="Error", state="error")

        st.markdown(reply)
        if products:
            _render_product_grid(products, msg_idx=msg_idx)
        if trace:
            _render_tool_trace(trace)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply,
            "products": products,
            "trace": trace,
        }
    )

# Render sidebar orders after prompt handling so newly placed orders appear immediately
with sidebar_orders_slot:
    orders = get_recent_orders(limit=5)
    with st.expander(
        f"Recent orders ({len(orders)})",
        expanded=bool(orders),
        icon=":material/receipt_long:",
    ):
        if not orders:
            st.caption("No orders placed yet. Click **Order now** on any product card.")
        else:
            for o in orders:
                st.caption(f"**#{o['id']}** {o['product_name']} — ${o['price']:.2f}")
