"""Graders turn (case, trajectory) into a Score.

A grader may return None when it does not apply to a case (e.g. the case has no
expectation for it); skipped graders don't count toward pass/fail.

Three kinds, cheapest first:
  code    deterministic checks on output and trajectory (graders/code.py)
  model   LLM-as-judge with a rubric (graders/judge.py)
  human   export transcripts and review them (see report.py --write-transcripts)
"""
from typing import Callable, Optional

from ..core import Case, Score, Trajectory

Grader = Callable[[Case, Trajectory], Optional[Score]]

from .code import (  # noqa: E402
    contains,
    expected_graders,
    forbidden_tools,
    max_cost,
    max_latency,
    max_tool_calls,
    no_error,
    output_equals,
    regex_match,
    tool_args_match,
    tool_sequence,
    tools_called,
)
from .judge import RubricJudge  # noqa: E402

__all__ = [
    "Grader",
    "RubricJudge",
    "contains",
    "expected_graders",
    "forbidden_tools",
    "max_cost",
    "max_latency",
    "max_tool_calls",
    "no_error",
    "output_equals",
    "regex_match",
    "tool_args_match",
    "tool_sequence",
    "tools_called",
]
