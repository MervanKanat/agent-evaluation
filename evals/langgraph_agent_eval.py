"""Live eval of a LangGraph agent through the LangGraphAgent adapter.

Needs `pip install -e ".[langgraph]"` and Anthropic credentials. Swap
`build_graph()` for your own compiled graph (supervisor, swarm, custom StateGraph).
"""
from pathlib import Path

from agent_eval import Eval, load_cases
from agent_eval.graders import expected_graders
from agent_eval.integrations.langgraph import LangGraphAgent
from examples.langgraph_agent import build_graph

HERE = Path(__file__).parent


def build_eval() -> Eval:
    return Eval(
        name="langgraph_agent",
        cases=load_cases(HERE / "datasets" / "assistant_cases.jsonl"),
        agent=LangGraphAgent(build_graph()),
        graders=expected_graders(),
    )
