"""The agent interface. Anything that can turn a Case into a Trajectory can be evaluated."""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Protocol, runtime_checkable

from .core import Case, ToolCall, Trajectory


@dataclass
class RunContext:
    trial: int = 0
    seed: int = 0


@runtime_checkable
class Agent(Protocol):
    async def run(self, case: Case, ctx: RunContext) -> Trajectory: ...


class FunctionAgent:
    """Wrap a plain (sync or async) function `fn(case, ctx) -> Trajectory | str`.

    Returning a str is fine for simple agents; it becomes the trajectory output.
    """

    def __init__(self, fn: Callable[[Case, RunContext], Any]):
        self.fn = fn

    async def run(self, case: Case, ctx: RunContext) -> Trajectory:
        result = self.fn(case, ctx)
        if inspect.isawaitable(result):
            result = await result
        if isinstance(result, str):
            return Trajectory(output=result, messages=[{"role": "user", "content": t} for t in case.turns])
        return result


class ToolRecorder:
    """Wraps tool functions so every call lands in the trajectory.

    tools = ToolRecorder(traj, {"get_weather": get_weather})
    tools.call("get_weather", city="Istanbul")
    """

    def __init__(self, trajectory: Trajectory, tools: dict[str, Callable[..., Any]]):
        self.trajectory = trajectory
        self.tools = tools

    def call(self, name: str, **args: Any) -> Any:
        record = ToolCall(name=name, args=args)
        self.trajectory.tool_calls.append(record)
        if name not in self.tools:
            record.error = f"unknown tool: {name}"
            return {"error": record.error}
        try:
            record.result = self.tools[name](**args)
        except Exception as exc:  # tool errors are data, not crashes
            record.error = f"{type(exc).__name__}: {exc}"
            return {"error": record.error}
        return record.result


async def timed_run(agent: Agent, case: Case, ctx: RunContext) -> Trajectory:
    start = time.perf_counter()
    try:
        traj = await agent.run(case, ctx)
    except Exception as exc:
        traj = Trajectory(error=f"{type(exc).__name__}: {exc}")
    traj.latency_s = traj.latency_s or (time.perf_counter() - start)
    return traj


AsyncAgentFn = Callable[[Case, RunContext], Awaitable[Trajectory]]
