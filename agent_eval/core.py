"""Core data types: what goes into an eval and what comes out of it.

Vocabulary (kept deliberately small):
  Case       one task the agent must solve (input + expectations)
  Trial      one run of the agent on a case; a case is run `trials` times
  Trajectory everything recorded during a trial: messages, tool calls, output, usage
  Grader     a function (case, trajectory) -> Score
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cost_usd += other.cost_usd


@dataclass
class Trajectory:
    """What the agent did during one trial."""

    output: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)  # [{"role": ..., "content": ...}]
    usage: Usage = field(default_factory=Usage)
    latency_s: float = 0.0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]

    def transcript(self, max_chars: int = 20_000) -> str:
        """Plain-text view of the trial, used by LLM judges."""
        lines = [f"{m['role'].upper()}: {m['content']}" for m in self.messages]
        for c in self.tool_calls:
            lines.append(f"TOOL CALL {c.name}({c.args}) -> {c.error or c.result}")
        lines.append(f"FINAL OUTPUT: {self.output}")
        text = "\n".join(lines)
        return text if len(text) <= max_chars else text[:max_chars] + "\n...[truncated]"


@dataclass
class Case:
    id: str
    input: str | list[str]  # a single prompt, or scripted user turns for multi-turn cases
    expected: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def turns(self) -> list[str]:
        return [self.input] if isinstance(self.input, str) else list(self.input)


@dataclass
class Score:
    name: str
    value: float  # 0.0 .. 1.0
    passed: bool
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialResult:
    trial: int
    trajectory: Trajectory
    scores: list[Score]

    @property
    def passed(self) -> bool:
        return self.trajectory.error is None and all(s.passed for s in self.scores)


@dataclass
class CaseResult:
    case: Case
    trials: list[TrialResult]

    @property
    def pass_rate(self) -> float:
        return sum(t.passed for t in self.trials) / len(self.trials)

    @property
    def pass_at_k(self) -> bool:
        """Solved at least once in k trials (capability)."""
        return any(t.passed for t in self.trials)

    @property
    def pass_hat_k(self) -> bool:
        """Solved in every one of k trials (reliability, tau-bench's pass^k)."""
        return all(t.passed for t in self.trials)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": asdict(self.case),
            "pass_rate": self.pass_rate,
            "pass_at_k": self.pass_at_k,
            "pass_hat_k": self.pass_hat_k,
            "trials": [
                {
                    "trial": t.trial,
                    "passed": t.passed,
                    "scores": [asdict(s) for s in t.scores],
                    "trajectory": asdict(t.trajectory),
                }
                for t in self.trials
            ],
        }
