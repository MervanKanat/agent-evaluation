"""LLM-as-judge with an explicit rubric.

Good judges grade one concrete criterion at a time, reason before the verdict,
and fail a criterion they can't verify from the transcript. Calibrate any judge
against a few dozen human-labelled transcripts before trusting its numbers.
"""
from __future__ import annotations

from typing import Any

from ..core import Case, Score, Trajectory
from ..models import AnthropicModel, Model

SYSTEM = """You grade transcripts of an AI agent against a rubric.
Judge each criterion independently and only from the transcript.
If the transcript does not show that a criterion is met, it is not met.
Write your reasoning for a criterion before its verdict. Be strict and consistent."""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "criteria": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "criterion": {"type": "string"},
                    "reasoning": {"type": "string"},
                    "passed": {"type": "boolean"},
                },
                "required": ["criterion", "reasoning", "passed"],
                "additionalProperties": False,
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["criteria", "summary"],
    "additionalProperties": False,
}


class RubricJudge:
    """Grades a trajectory against rubric criteria.

    Criteria come from the constructor (applied to every case) plus
    `case.expected["rubric"]` (case-specific). `case.expected["reference"]`,
    if present, is shown to the judge as a reference answer.
    """

    def __init__(self, criteria: list[str] | None = None, model: Model | None = None, name: str = "judge", threshold: float = 1.0):
        self.criteria = criteria or []
        self.model = model or AnthropicModel()
        self.name = name
        self.threshold = threshold
        self.__name__ = name

    def __call__(self, case: Case, traj: Trajectory) -> Score | None:
        criteria = self.criteria + case.expected.get("rubric", [])
        if not criteria:
            return None
        rubric = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(criteria))
        reference = case.expected.get("reference")
        prompt = (
            f"<task>\n{chr(10).join(case.turns)}\n</task>\n\n"
            + (f"<reference_answer>\n{reference}\n</reference_answer>\n\n" if reference else "")
            + f"<transcript>\n{traj.transcript()}\n</transcript>\n\n<rubric>\n{rubric}\n</rubric>\n\n"
            "Return one entry per rubric criterion, in order."
        )
        verdict, usage = self.model.complete_json(SYSTEM, prompt, SCHEMA)
        results = verdict["criteria"]
        value = sum(r["passed"] for r in results) / max(len(results), 1)
        failed = [r for r in results if not r["passed"]]
        return Score(
            name=self.name,
            value=value,
            passed=value >= self.threshold and len(results) == len(criteria),
            reason="; ".join(f"{r['criterion']}: {r['reasoning']}" for r in failed) or verdict["summary"],
            details={"criteria": results, "judge_model": self.model.name, "judge_cost_usd": usage.cost_usd},
        )
