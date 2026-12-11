"""Live eval: a Claude tool-use agent, graded by code graders + an LLM judge.

Costs money. Needs `pip install -e ".[anthropic]"` and `ant auth login` (or ANTHROPIC_API_KEY).

    agent-eval run evals/claude_agent_eval.py --trials 3
"""
from pathlib import Path

from agent_eval import Eval, load_cases
from agent_eval.graders import RubricJudge, expected_graders
from agent_eval.models import AnthropicModel
from examples.claude_agent import ClaudeAgent

HERE = Path(__file__).parent


def build_eval() -> Eval:
    judge = RubricJudge(
        criteria=[
            "Every number in the final answer comes from a tool result shown in the transcript",
            "The answer is in the same language as the user's message",
        ],
        model=AnthropicModel(effort="medium"),
    )
    return Eval(
        name="claude_agent",
        cases=load_cases(HERE / "datasets" / "assistant_cases.jsonl"),
        agent=ClaudeAgent(effort="medium"),
        graders=[*expected_graders(), judge],
        trials=1,
        concurrency=4,
    )
