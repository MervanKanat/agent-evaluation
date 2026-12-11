"""Tools shared by the example agents. Data is fixed so evals are reproducible."""
from __future__ import annotations

import ast
import operator

WEATHER = {
    "istanbul": {"temp_c": 18, "condition": "cloudy"},
    "ankara": {"temp_c": 9, "condition": "sunny"},
    "eskisehir": {"temp_c": 7, "condition": "foggy"},
    "london": {"temp_c": 11, "condition": "rainy"},
}
RATES_TO_TRY = {"TRY": 1.0, "USD": 34.5, "EUR": 37.0, "GBP": 43.5}


def normalize_city(city: str) -> str:
    return city.casefold().translate(str.maketrans("şçğüöı", "scguoi")).replace("̇", "").strip()


def get_weather(city: str) -> dict:
    key = normalize_city(city)
    if key not in WEATHER:
        raise ValueError(f"no weather data for {city}")
    return {"city": city, **WEATHER[key]}


def convert_currency(amount: float, from_ccy: str, to_ccy: str) -> dict:
    f, t = from_ccy.upper(), to_ccy.upper()
    if f not in RATES_TO_TRY or t not in RATES_TO_TRY:
        raise ValueError(f"unsupported currency pair {f}/{t}")
    return {"amount": amount, "from": f, "to": t, "result": round(amount * RATES_TO_TRY[f] / RATES_TO_TRY[t], 2)}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg}


def calculator(expression: str) -> float:
    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression: {expression}")

    return ev(ast.parse(expression, mode="eval").body)


TOOLS = {"get_weather": get_weather, "convert_currency": convert_currency, "calculator": calculator}

# JSON schemas for LLM agents (Claude tool format; strict mode keeps arguments schema-valid).
TOOL_SPECS = [
    {
        "name": "get_weather",
        "description": "Current weather for a city. Returns temperature in Celsius and a condition.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}},
                         "required": ["city"], "additionalProperties": False},
    },
    {
        "name": "convert_currency",
        "description": "Convert an amount between currencies (ISO codes: TRY, USD, EUR, GBP).",
        "strict": True,
        "input_schema": {"type": "object", "properties": {
            "amount": {"type": "number"}, "from_ccy": {"type": "string"}, "to_ccy": {"type": "string"}},
            "required": ["amount", "from_ccy", "to_ccy"], "additionalProperties": False},
    },
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression with + - * / ** and parentheses.",
        "strict": True,
        "input_schema": {"type": "object", "properties": {"expression": {"type": "string"}},
                         "required": ["expression"], "additionalProperties": False},
    },
]
