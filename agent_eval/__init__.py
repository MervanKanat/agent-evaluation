"""agent-eval: a small framework for evaluating LLM agents."""
from .agent import Agent, FunctionAgent, RunContext, ToolRecorder
from .core import Case, CaseResult, Score, ToolCall, Trajectory, TrialResult, Usage
from .dataset import filter_cases, load_cases
from .runner import Eval, EvalReport, run_eval

__all__ = [
    "Agent",
    "Case",
    "CaseResult",
    "Eval",
    "EvalReport",
    "FunctionAgent",
    "RunContext",
    "Score",
    "ToolCall",
    "ToolRecorder",
    "Trajectory",
    "TrialResult",
    "Usage",
    "filter_cases",
    "load_cases",
    "run_eval",
]
