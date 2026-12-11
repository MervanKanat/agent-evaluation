"""Checks the Claude agent's tool loop against a fake client (no API calls)."""
import asyncio
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("anthropic")

from agent_eval import Case, RunContext  # noqa: E402
from examples.claude_agent import ClaudeAgent  # noqa: E402


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def response(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks), model="claude-opus-5-5",
              usage=NS(input_tokens=1000, output_tokens=100))


def test_tool_loop_records_calls_and_usage(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    agent = ClaudeAgent()
    fake = FakeMessages([
        response("tool_use", NS(type="tool_use", id="t1", name="get_weather", input={"city": "Istanbul"})),
        response("end_turn", NS(type="text", text="It's 18°C in Istanbul.")),
    ])
    agent.client = NS(beta=NS(messages=fake))
    traj = asyncio.run(agent.run(Case("w", "Weather in Istanbul?"), RunContext()))

    assert traj.output == "It's 18°C in Istanbul."
    assert traj.tool_calls[0].result["temp_c"] == 18
    assert traj.usage.input_tokens == 2000
    assert traj.usage.cost_usd == pytest.approx(2 * (1000 * 4 + 100 * 20) / 1e6)
    tool_result = fake.calls[1]["messages"][2]["content"][0]  # list is shared; index 2 = tool results
    assert tool_result["type"] == "tool_result" and tool_result["is_error"] is False
