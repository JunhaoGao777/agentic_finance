"""AutoGen demo — two agents that talk to each other, plus a tool.

LangGraph wires nodes you control. AutoGen instead lets agents converse and
decide who speaks next. Here:

  - analyst   reads the document, can call a ticker-lookup tool, writes an analysis
  - reviewer  critiques it; replies 'APPROVED' when the analysis is good enough

A RoundRobinGroupChat alternates them until 'APPROVED' shows up or we hit the
message cap. This is the multi-agent orchestration pattern enterprise roles
list under "Agentic AI frameworks".

Run:  uv run python -m autogen_demos.analyst_critic
"""
import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination, TextMentionTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

from common.config import get_autogen_client
from data.samples import NEWS

# A fake "tool" the analyst can call. In a real system this would hit a market
# data API. AutoGen turns this plain function into a callable tool automatically.
_TICKERS = {
    "northgate bank": "NGB.L",
    "northgate": "NGB.L",
    "meridian capital group": "MCG.N",
    "meridian": "MCG.N",
}


def lookup_ticker(company: str) -> str:
    """Return the stock ticker for a company name, or 'UNKNOWN'."""
    return _TICKERS.get(company.strip().lower(), "UNKNOWN")


async def main():
    client = get_autogen_client()

    analyst = AssistantAgent(
        "analyst",
        model_client=client,
        tools=[lookup_ticker],
        reflect_on_tool_use=True,
        system_message=(
            "You are a sell-side analyst. Read the financial document, extract the "
            "key facts, named entities, and market sentiment. Use the lookup_ticker "
            "tool to confirm any ticker. Produce a short structured analysis."
        ),
    )

    reviewer = AssistantAgent(
        "reviewer",
        model_client=client,
        system_message=(
            "You review the analyst's work for accuracy and completeness. If a key "
            "fact, entity, or risk is missing, say what to fix. When the analysis is "
            "solid, reply with exactly 'APPROVED' and nothing else."
        ),
    )

    termination = TextMentionTermination("APPROVED") | MaxMessageTermination(6)
    team = RoundRobinGroupChat([analyst, reviewer], termination_condition=termination)

    await Console(team.run_stream(task="Analyze this document:\n\n" + NEWS))
    await client.close()


if __name__ == "__main__":
    asyncio.run(main())
