"""Multi-turn evals with a simulated user.

The agent side is any callable `reply(history) -> str`; the user side is a
SimulatedUser. `converse` alternates them and returns the message history,
which you put into a Trajectory. Scripted users are deterministic (good for
regression suites); LLMUser plays a persona toward a goal (good for coverage).
"""
from __future__ import annotations

from typing import Callable, Protocol

from .core import Usage
from .models import AnthropicModel, Model

DONE = "###DONE###"


class SimulatedUser(Protocol):
    def respond(self, history: list[dict[str, str]]) -> str | None:
        """Next user message, or None when the conversation is over."""
        ...


class ScriptedUser:
    def __init__(self, turns: list[str]):
        self.turns = list(turns)

    def respond(self, history: list[dict[str, str]]) -> str | None:
        sent = sum(m["role"] == "user" for m in history)
        return self.turns[sent] if sent < len(self.turns) else None


class LLMUser:
    def __init__(self, persona: str, goal: str, model: Model | None = None, max_turns: int = 8):
        self.model = model or AnthropicModel(effort="low")
        self.max_turns = max_turns
        self.usage = Usage()
        self.system = (
            f"You are role-playing a user talking to an AI assistant.\nPersona: {persona}\nGoal: {goal}\n"
            "Write only the user's next message, short and natural. Reveal details only when asked. "
            f"When your goal is met or clearly cannot be met, reply with exactly {DONE}."
        )

    def respond(self, history: list[dict[str, str]]) -> str | None:
        if sum(m["role"] == "user" for m in history) >= self.max_turns:
            return None
        # From the simulator's point of view the roles are swapped.
        flipped = [{"role": "assistant" if m["role"] == "user" else "user", "content": m["content"]} for m in history]
        if not flipped:
            flipped = [{"role": "user", "content": "(The assistant is waiting for your first message.)"}]
        text, usage = self.model.complete(self.system, flipped)
        self.usage.add(usage)
        return None if DONE in text else text.strip()


def converse(reply: Callable[[list[dict[str, str]]], str], user: SimulatedUser, max_turns: int = 8) -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    for _ in range(max_turns):
        msg = user.respond(history)
        if msg is None:
            break
        history.append({"role": "user", "content": msg})
        history.append({"role": "assistant", "content": reply(history)})
    return history
