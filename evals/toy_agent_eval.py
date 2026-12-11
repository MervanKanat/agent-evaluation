"""Offline eval: the rule-based toy agent, code graders only. No API key needed.

    agent-eval run evals/toy_agent_eval.py --trials 3 --baseline evals/baselines/toy_agent.json
"""
from pathlib import Path

from agent_eval import Eval, load_cases
from agent_eval.graders import expected_graders
from examples.toy_agent import ToyAgent

HERE = Path(__file__).parent


def build_eval() -> Eval:
    return Eval(
        name="toy_agent",
        cases=load_cases(HERE / "datasets" / "assistant_cases.jsonl"),
        agent=ToyAgent(flakiness=0.25),
        graders=expected_graders(),
        trials=3,
    )
