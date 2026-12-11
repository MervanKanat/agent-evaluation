import asyncio

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402

from agent_eval import Case, RunContext  # noqa: E402
from agent_eval.integrations.langgraph import LangGraphAgent  # noqa: E402


def scripted_graph():
    """A graph with no LLM: one node 'calls' a tool, a second answers."""

    def planner(state: MessagesState):
        return {"messages": [AIMessage(content="", name="planner", tool_calls=[
            {"name": "get_weather", "args": {"city": "Istanbul"}, "id": "t1"}],
            usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
            response_metadata={"model_name": "claude-opus-5-5"})]}

    def tool(state: MessagesState):
        return {"messages": [ToolMessage(content='{"temp_c": 18}', tool_call_id="t1")]}

    def answer(state: MessagesState):
        return {"messages": [AIMessage(content="It's 18°C in Istanbul.", name="writer")]}

    g = StateGraph(MessagesState)
    for name, fn in [("planner", planner), ("tool", tool), ("answer", answer)]:
        g.add_node(name, fn)
    g.add_edge(START, "planner")
    g.add_edge("planner", "tool")
    g.add_edge("tool", "answer")
    g.add_edge("answer", END)
    return g.compile()


def test_adapter_extracts_trajectory():
    traj = asyncio.run(LangGraphAgent(scripted_graph()).run(Case("w", "Weather in Istanbul?"), RunContext()))
    assert traj.output == "It's 18°C in Istanbul."
    assert traj.tool_names == ["get_weather"]
    assert traj.tool_calls[0].args == {"city": "Istanbul"}
    assert traj.tool_calls[0].result == '{"temp_c": 18}'
    assert traj.metadata["agent_path"] == ["planner", "writer"]
    assert traj.usage.input_tokens == 100 and traj.usage.cost_usd > 0
