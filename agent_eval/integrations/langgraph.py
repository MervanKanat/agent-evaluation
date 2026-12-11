"""Evaluate any compiled LangGraph graph whose state has a `messages` list
(create_react_agent, supervisor/swarm multi-agent graphs, custom StateGraphs).

    from agent_eval.integrations.langgraph import LangGraphAgent
    agent = LangGraphAgent(graph)

Tool calls, tool results/errors, token usage and the order in which named
agents spoke (useful for multi-agent routing checks) are pulled from the
message history.
"""
from __future__ import annotations

from typing import Any, Callable

from ..agent import RunContext
from ..core import Case, ToolCall, Trajectory, Usage
from ..models import cost_usd


class LangGraphAgent:
    def __init__(
        self,
        graph: Any,
        config: dict[str, Any] | None = None,
        build_input: Callable[[Case, str, list[Any]], dict[str, Any]] | None = None,
        output_key: str = "messages",
    ):
        self.graph = graph
        self.config = config or {}
        self.build_input = build_input or (lambda case, turn, history: {"messages": [*history, ("user", turn)]})
        self.output_key = output_key

    async def run(self, case: Case, ctx: RunContext) -> Trajectory:
        config = {**self.config, "configurable": {"thread_id": f"{case.id}-{ctx.trial}", **self.config.get("configurable", {})}}
        history: list[Any] = []
        state: dict[str, Any] = {}
        for turn in case.turns:
            state = await self.graph.ainvoke(self.build_input(case, turn, history), config)
            history = list(state.get(self.output_key, []))
        return messages_to_trajectory(history, state)


def messages_to_trajectory(messages: list[Any], state: dict[str, Any] | None = None) -> Trajectory:
    traj = Trajectory(metadata={"agent_path": []})
    by_id: dict[str, ToolCall] = {}
    for m in messages:
        kind = getattr(m, "type", "")
        content = m.content if isinstance(getattr(m, "content", None), str) else str(getattr(m, "content", ""))
        if kind == "human":
            traj.messages.append({"role": "user", "content": content})
        elif kind == "ai":
            if getattr(m, "name", None):
                traj.metadata["agent_path"].append(m.name)
            if content:
                traj.messages.append({"role": "assistant", "content": content})
            for tc in getattr(m, "tool_calls", None) or []:
                call = ToolCall(name=tc["name"], args=dict(tc.get("args") or {}))
                traj.tool_calls.append(call)
                if tc.get("id"):
                    by_id[tc["id"]] = call
            um = getattr(m, "usage_metadata", None) or {}
            if um:
                model = (getattr(m, "response_metadata", None) or {}).get("model_name", "")
                i, o = um.get("input_tokens", 0), um.get("output_tokens", 0)
                traj.usage.add(Usage(i, o, cost_usd(model, i, o)))
        elif kind == "tool":
            call = by_id.get(getattr(m, "tool_call_id", ""))
            if call is not None:
                if getattr(m, "status", "success") == "error":
                    call.error = content
                else:
                    call.result = content
    finals = [m for m in messages if getattr(m, "type", "") == "ai" and not getattr(m, "tool_calls", None)]
    if finals:
        c = finals[-1].content
        traj.output = c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict))
    return traj
