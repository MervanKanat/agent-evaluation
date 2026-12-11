"""A LangGraph ReAct agent over the example tools, for the LangGraphAgent adapter.

Needs `pip install -e ".[langgraph]"` and Anthropic credentials. Any compiled
graph with a `messages` state works the same way, multi-agent graphs included.
"""
from __future__ import annotations

from langchain_anthropic import ChatAnthropic
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from agent_eval.models import DEFAULT_MODEL

from . import tools as t
from .claude_agent import SYSTEM


@tool
def get_weather(city: str) -> dict:
    """Current weather for a city. Returns temperature in Celsius and a condition."""
    return t.get_weather(city)


@tool
def convert_currency(amount: float, from_ccy: str, to_ccy: str) -> dict:
    """Convert an amount between currencies (ISO codes: TRY, USD, EUR, GBP)."""
    return t.convert_currency(amount, from_ccy, to_ccy)


@tool
def calculator(expression: str) -> float:
    """Evaluate an arithmetic expression with + - * / ** and parentheses."""
    return t.calculator(expression)


def build_graph():
    llm = ChatAnthropic(model=DEFAULT_MODEL, max_tokens=16000)
    return create_react_agent(llm, [get_weather, convert_currency, calculator], prompt=SYSTEM)
