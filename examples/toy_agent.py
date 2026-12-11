"""A rule-based stand-in for an LLM agent, so the framework runs with no API key.

It has realistic failure modes on purpose:
  - it only ever looks up one city, so comparison questions fail
  - with `flakiness > 0` it sometimes skips the tool and guesses, which is what
    pass^k (all k trials pass) is designed to catch
"""
from __future__ import annotations

import random
import re
import zlib

from agent_eval import Case, RunContext, ToolRecorder, Trajectory

from .tools import TOOLS, WEATHER, normalize_city


class ToyAgent:
    def __init__(self, flakiness: float = 0.0):
        self.flakiness = flakiness

    async def run(self, case: Case, ctx: RunContext) -> Trajectory:
        traj = Trajectory()
        tools = ToolRecorder(traj, TOOLS)
        rng = random.Random(zlib.crc32(f"{case.id}:{ctx.seed}".encode()))
        for turn in case.turns:
            traj.messages.append({"role": "user", "content": turn})
            reply = self._respond(turn, tools, sloppy=rng.random() < self.flakiness)
            traj.messages.append({"role": "assistant", "content": reply})
        traj.output = traj.messages[-1]["content"]
        return traj

    def _respond(self, text: str, tools: ToolRecorder, sloppy: bool) -> str:
        low = normalize_city(text)

        fx = re.search(r"(\d+(?:\.\d+)?)\s*([A-Za-z]{3})\s*(?:to|into|->)\s*([A-Za-z]{3})", text)
        if fx:
            amount, f, t = float(fx.group(1)), fx.group(2).upper(), fx.group(3).upper()
            r = tools.call("convert_currency", amount=amount, from_ccy=f, to_ccy=t)
            if "error" in r:
                return f"Sorry, I can't convert {f} to {t}."
            return f"{amount:g} {f} is {r['result']:,.2f} {t}."

        if "convert" in low or "money" in low:
            return "Sure. How much, and from which currency to which?"

        math = re.search(r"([\d\s.+\-*/()]{3,})", text)
        if math and re.search(r"\d\s*[-+*/]\s*\d", math.group(1)):
            value = tools.call("calculator", expression=math.group(1).strip())
            return f"The answer is {value:g}." if not isinstance(value, dict) else "I couldn't calculate that."

        if "weather" in low or "hava" in low or "warmer" in low:
            if sloppy:  # skips the tool and guesses
                return "It's probably around 15°C."
            city = next((c for c in WEATHER if c in low), None)
            if city is None:
                m = re.search(r"\bin\s+([A-Z][a-z]+)", text)
                city = m.group(1) if m else "unknown"
            r = tools.call("get_weather", city=city.title())
            if "error" in r:
                return f"Sorry, I don't have weather data for {city.title()}."
            return f"It's {r['temp_c']}°C and {r['condition']} in {city.title()}."

        return "Hi! I'm a demo assistant. I can check the weather, convert currencies and do arithmetic."
