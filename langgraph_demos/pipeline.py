"""LangGraph demo 1 — a linear document-intelligence pipeline.

Flow:  extract entities -> classify -> summarize -> score sentiment

This is the "graph as a state machine" idea. Each node reads the shared
state, does one job with the LLM, and writes its result back. LangGraph
runs them in the order the edges define.

Run:  uv run python -m langgraph_demos.pipeline
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from common.config import get_langchain_llm
from common.schemas import Classification, Entities, Sentiment, Summary
from data.samples import EARNINGS

llm = get_langchain_llm()


class DocState(TypedDict):
    text: str
    entities: Entities
    category: Classification
    summary: Summary
    sentiment: Sentiment


def extract_entities(state: DocState) -> dict:
    chain = llm.with_structured_output(Entities)
    result = chain.invoke(
        "Extract named entities from this financial document.\n\n" + state["text"]
    )
    return {"entities": result}


def classify(state: DocState) -> dict:
    chain = llm.with_structured_output(Classification)
    result = chain.invoke(
        "Classify the type of this financial document.\n\n" + state["text"]
    )
    return {"category": result}


def summarize(state: DocState) -> dict:
    chain = llm.with_structured_output(Summary)
    result = chain.invoke(
        "Summarize this financial document for a busy analyst.\n\n" + state["text"]
    )
    return {"summary": result}


def score_sentiment(state: DocState) -> dict:
    chain = llm.with_structured_output(Sentiment)
    result = chain.invoke(
        "Score the market sentiment of this financial document.\n\n" + state["text"]
    )
    return {"sentiment": result}


def build_graph():
    g = StateGraph(DocState)
    g.add_node("extract_entities", extract_entities)
    g.add_node("classify", classify)
    g.add_node("summarize", summarize)
    g.add_node("score_sentiment", score_sentiment)

    g.add_edge(START, "extract_entities")
    g.add_edge("extract_entities", "classify")
    g.add_edge("classify", "summarize")
    g.add_edge("summarize", "score_sentiment")
    g.add_edge("score_sentiment", END)
    return g.compile()


def main():
    graph = build_graph()
    final = graph.invoke({"text": EARNINGS})

    print("\n=== ENTITIES ===")
    print(final["entities"].model_dump_json(indent=2))
    print("\n=== CATEGORY ===")
    print(final["category"].model_dump_json(indent=2))
    print("\n=== SUMMARY ===")
    print(final["summary"].model_dump_json(indent=2))
    print("\n=== SENTIMENT ===")
    print(final["sentiment"].model_dump_json(indent=2))


if __name__ == "__main__":
    main()
