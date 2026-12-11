"""A Claude tool-use agent (manual loop) with the same tools as the toy agent.

Needs `pip install anthropic` and credentials (`ant auth login` or ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import json

from agent_eval import Case, RunContext, ToolRecorder, Trajectory, Usage
from agent_eval.models import DEFAULT_MODEL, cost_usd

from .tools import TOOL_SPECS, TOOLS

SYSTEM = (
    "You are a concise assistant with weather, currency and calculator tools. "
    "Use a tool whenever the answer depends on data or arithmetic; never guess values. "
    "Reply in the user's language."
)


class ClaudeAgent:
    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", max_steps: int = 10):
        import anthropic

        self.client = anthropic.AsyncAnthropic()
        self.model = model
        self.effort = effort
        self.max_steps = max_steps

    async def run(self, case: Case, ctx: RunContext) -> Trajectory:
        traj = Trajectory()
        tools = ToolRecorder(traj, TOOLS)
        messages: list[dict] = []
        for turn in case.turns:
            traj.messages.append({"role": "user", "content": turn})
            messages.append({"role": "user", "content": turn})
            text = await self._loop(messages, tools, traj)
            traj.messages.append({"role": "assistant", "content": text})
            if traj.error:
                break
        traj.output = traj.messages[-1]["content"]
        return traj

    async def _loop(self, messages: list[dict], tools: ToolRecorder, traj: Trajectory) -> str:
        for _ in range(self.max_steps):
            resp = await self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM,
                tools=TOOL_SPECS,
                messages=messages,
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",  # re-run on a fallback model if a safety classifier declines
            )
            u = resp.usage
            traj.usage.add(Usage(u.input_tokens, u.output_tokens, cost_usd(resp.model, u.input_tokens, u.output_tokens)))
            messages.append({"role": "assistant", "content": resp.content})  # keep thinking blocks as-is
            text = "".join(b.text for b in resp.content if b.type == "text")

            if resp.stop_reason == "refusal":
                traj.error = "refusal"
                return text
            if resp.stop_reason == "max_tokens":
                traj.error = "max_tokens"
                return text
            if resp.stop_reason != "tool_use":
                return text

            results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                out = tools.call(block.name, **block.input)
                is_error = isinstance(out, dict) and "error" in out
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(out), "is_error": is_error})
            messages.append({"role": "user", "content": results})  # all results in one message
        traj.error = f"exceeded {self.max_steps} steps"
        return ""
