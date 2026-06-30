"""LangGraph demo 2 — conditional routing.

Not every document needs the same treatment. Here the graph first classifies
the document, then branches:

    news / research_note  -> sentiment scoring (what's the market read?)
    everything else       -> summarization (give me the gist)

This shows conditional_edges — the part of LangGraph that makes it a real
control-flow engine, not just a fixed chain.

Run:  uv run python -m langgraph_demos.router
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from common.config import get_langchain_llm
from common.schemas import Classification, Sentiment, Summary
from data.samples import EARNINGS, NEWS

llm = get_langchain_llm()


class DocState(TypedDict):
    text: str
    category: Classification
    summary: Summary
    sentiment: Sentiment


def classify(state: DocState) -> dict:
    chain = llm.with_structured_output(Classification)
    return {"category": chain.invoke("Classify this financial document.\n\n" + state["text"])}


def route(state: DocState) -> str:
    """Pick the next node based on the classification result."""
    if state["category"].category in ("news", "research_note"):
        return "score_sentiment"
    return "summarize"


def summarize(state: DocState) -> dict:
    chain = llm.with_structured_output(Summary)
    return {"summary": chain.invoke("Summarize this document.\n\n" + state["text"])}


def score_sentiment(state: DocState) -> dict:
    chain = llm.with_structured_output(Sentiment)
    return {"sentiment": chain.invoke("Score the market sentiment.\n\n" + state["text"])}


def build_graph():
    g = StateGraph(DocState)
    g.add_node("classify", classify)
    g.add_node("summarize", summarize)
    g.add_node("score_sentiment", score_sentiment)

    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route, ["summarize", "score_sentiment"])
    g.add_edge("summarize", END)
    g.add_edge("score_sentiment", END)
    return g.compile()


def main():
    graph = build_graph()
    for name, doc in [("NEWS", NEWS), ("EARNINGS", EARNINGS)]:
        print(f"\n########## {name} ##########")
        final = graph.invoke({"text": doc})
        print("category:", final["category"].category, "->", final["category"].reason)
        if "sentiment" in final:
            print("took sentiment branch:")
            print(final["sentiment"].model_dump_json(indent=2))
        if "summary" in final:
            print("took summary branch:")
            print(final["summary"].model_dump_json(indent=2))


if __name__ == "__main__":
    main()
