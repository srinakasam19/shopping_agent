# 🛒 AI Shopping Agent

> **An AI-powered grocery shopping assistant** — search products, compare prices, read ratings, and place orders through natural conversation. Built with **LangChain**, **Streamlit**, and **GroqCloud**.
>
> 🔗 **Live Demo**: [shopping-agent-skwk.onrender.com](https://shopping-agent-skwk.onrender.com)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.5+-1C3C3C?logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67+-FF4B4B?logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔍 **Smart Search** | Natural language queries → structured catalog search with filters for price, rating, category & organic |
| ⭐ **Live Ratings** | Aggregated customer reviews from an internal ratings API |
| 🛒 **One-Click Orders** | Say *"order the honey"* and the agent confirms & places it |
| 🤖 **Tool-Calling Agent** | LangChain agent with `search_products`, `place_order`, and `list_orders` tools |
| 🔧 **Live Tool Trace** | Expandable trace under every reply showing exact function calls & arguments |
| 🧾 **Order Persistence** | Live order history in the sidebar backed by SQLite |
| ⚡ **Blazing Fast** | Powered by `openai/gpt-oss-120b` on **GroqCloud** for ultra-low latency inference |
| 🐳 **Docker Ready** | One-command deploy with `docker compose` |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Streamlit UI                       │
│               (app.py — port 8501)                   │
└──────────────────┬──────────────────────────────────┘
                   │
         ┌─────────▼─────────┐
         │   LangChain Agent  │  ← GroqCloud LLM (openai/gpt-oss-120b)
         │    (src/agent.py)  │
         └────┬─────────┬────┘
              │         │
     ┌────────▼──┐  ┌───▼──────────┐
     │  search   │  │  place_order │  ← Tool-calling
     │ _products │  │              │
     └────┬──────┘  └──────┬───────┘
          │                │
    ┌─────▼────────────────▼─────┐
    │     SQLite (store.db)       │  ← 32 products, 90+ reviews, orders
    │   + Reviews Rating API      │
    └─────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.12+**
- [**uv**](https://docs.astral.sh/uv/getting-started/installation/) (fast Python package manager)
- A free **GroqCloud API key** → [console.groq.com/keys](https://console.groq.com/keys)

### Run with one command

```bash
# 1. Clone and enter the project
git clone https://github.com/srinakasam19/shopping_agent.git
cd shopping-agent

# 2. Add your API key
cp .env.example .env
# Edit .env and paste your GROQ_API_KEY

# 3. Run! 🚀
uv run streamlit run app.py
```

The app opens at **http://localhost:8501**. The SQLite database is auto-created on first launch.

### 🐳 Or with Docker (zero setup)

```bash
cp .env.example .env   # add your GROQ_API_KEY
docker compose up       # builds + runs → localhost:8501
```

---

## 💬 Example Conversations

```
You:   Find me organic honey under $20 with 4.5+ rating
Agent: Here are the matching products:
       | ID | Name                    | Price  | Rating        | Organic |
       |----|-------------------------|--------|---------------|---------|
       | 7  | Organic Acacia Honey    | $17.99 | 4.75 (4)      | ✅       |
       | 1  | Organic Raw Honey       | $14.99 | 4.63 (4)      | ✅       |
       | 5  | Organic Buckwheat Honey | $18.99 | 4.63 (4)      | ✅       |

You:   Order the Acacia Honey
Agent: ✅ Order placed! Order #1 — Organic Acacia Honey — $17.99
```

---

## 📂 Project Structure

```
shopping-agent/
├── app.py               # Streamlit UI entry point
├── src/
│   ├── agent.py         # LangChain agent (GroqCloud LLM + tools)
│   ├── tools.py         # search_products & place_order tools
│   ├── reviews_api.py   # Aggregated product ratings from SQLite
│   └── setup_db.py      # DB schema + seed data (32 products, 90+ reviews)
├── tests/
│   └── test_store.py    # Unit tests for search, ratings & orders
├── compose.yaml         # Docker Compose config
├── Dockerfile           # Multi-stage build with uv
├── pyproject.toml       # Dependencies
└── .env.example         # Template for API keys
```

---

## 🛠️ Tech Stack

- **LLM**: `openai/gpt-oss-120b` via [GroqCloud](https://groq.com/) — sub-second inference
- **Framework**: [LangChain](https://python.langchain.com/) — tool-calling agent pattern
- **Frontend**: [Streamlit](https://streamlit.io/) — chat UI with session state
- **Database**: SQLite — zero-config, embedded, 32 grocery products + reviews
- **Package Manager**: [uv](https://docs.astral.sh/uv/) — 10-100x faster than pip
- **Container**: Docker + Compose with health checks

---

## 🧪 Run Tests

```bash
uv run python -m unittest discover -s tests -v
```

---

## ☁️ Deploy to Render (Free)

1. Push this repo to **GitHub**
2. Go to [render.com](https://render.com) → **New** → **Web Service**
3. Connect your GitHub repo → select `shopping-agent`
4. Set **Build Command**: `pip install uv && uv sync --frozen --no-dev`
5. Set **Start Command**: `streamlit run app.py --server.address=0.0.0.0 --server.port=$PORT --server.headless=true`
6. Add environment variable: `GROQ_API_KEY` = your key
7. Wait for the build (~2 min) → your app is live! 🎉

> 💡 Free tier spins down after 15 min of inactivity. First visit after sleep takes ~30s to wake up.

---

## 📝 License

MIT — feel free to fork, modify, and share!

---

<p align="center">
  Built with ❤️ using LangChain + GroqCloud + Streamlit
</p>
