# agentic_finance

A small lab for practicing **LangGraph** and **AutoGen** orchestration on a
**financial document intelligence** task — the kind of enterprise NLP work
investment-bank data-science roles ask for (NER, classification, summarization,
sentiment, agentic pipelines).

Backend: **Kimi (Moonshot)** via its OpenAI-compatible API. Swap providers by
editing `.env` only.

## Setup

```bash
cd agentic_finance
cp .env.example .env          # then paste your Kimi key into .env
uv sync                       # builds a Python 3.12 venv with all deps
```

Set in `.env`:
- `LLM_API_KEY` — your Kimi key
- `LLM_BASE_URL` — `https://api.moonshot.ai/v1` (intl) or `https://api.moonshot.cn/v1` (CN)
- `LLM_MODEL` — e.g. `moonshot-v1-32k` (check your Moonshot console)

## Run the demos

```bash
uv run python -m langgraph_demos.pipeline        # linear graph
uv run python -m langgraph_demos.router          # conditional routing
uv run python -m autogen_demos.analyst_critic    # multi-agent + tool calling
```

## What each piece teaches

| File | Concept | Enterprise NLP capability |
|------|---------|---------------------------|
| `langgraph_demos/pipeline.py` | StateGraph, nodes as a state machine, structured extraction | NER, document classification, summarization, NLP pipelines |
| `langgraph_demos/router.py` | `add_conditional_edges`, branching control flow | AI solution architecture |
| `autogen_demos/analyst_critic.py` | Multi-agent conversation, tool calling, termination | LLM-based agentic AI architectures |
| `common/schemas.py` | Pydantic output contracts | reliable, deployable extraction |
| `common/config.py` | One provider config for both frameworks | deployable with stable, structured output |

## Where to take it next

- Add a node that does **topic modeling** across many documents (unsupervised).
- Add a **human-in-the-loop** interrupt in the LangGraph (`interrupt_before`).
- Feed real filings/news and compare LangGraph vs AutoGen on the same task.
- Add an **eval**: a small labelled set + accuracy/precision on entities & sentiment.

## Layout

```
common/      shared LLM config + pydantic schemas
data/        sample financial documents (fictional)
langgraph_demos/   graph-based orchestration
autogen_demos/     conversation-based orchestration
```
