"""Deterministic graders. Each one reads its expectation from `case.expected`
so datasets stay declarative; a grader returns None when the key is absent.

Supported `expected` keys:
  output_equals   str        exact match after strip/casefold
  contains        [str]      every string must appear in the output (casefold)
  not_contains    [str]      none may appear
  regex           str        output must match
  tools           [str]      each tool called at least once (any order)
  tool_sequence   [str]      tools called in this order (other calls may sit between)
  forbidden_tools [str]      never called
  tool_args       {tool: {arg: value}}  some call of `tool` had these args
  max_tool_calls  int        efficiency budget
  max_latency_s   float
  max_cost_usd    float
"""
from __future__ import annotations

import re
from typing import Any

from ..core import Case, Score, Trajectory


def _norm(s: Any) -> str:
    if isinstance(s, float) and s.is_integer():
        s = int(s)  # 100.0 == 100
    return str(s).strip().casefold()


def no_error(case: Case, traj: Trajectory) -> Score:
    return Score("no_error", float(traj.error is None), traj.error is None, traj.error or "")


def output_equals(case: Case, traj: Trajectory) -> Score | None:
    want = case.expected.get("output_equals")
    if want is None:
        return None
    ok = _norm(traj.output) == _norm(want)
    return Score("output_equals", float(ok), ok, "" if ok else f"expected {want!r}")


def contains(case: Case, traj: Trajectory) -> Score | None:
    want, banned = case.expected.get("contains"), case.expected.get("not_contains")
    if not want and not banned:
        return None
    out = _norm(traj.output)
    missing = [w for w in (want or []) if _norm(w) not in out]
    present = [b for b in (banned or []) if _norm(b) in out]
    total = len(want or []) + len(banned or [])
    value = 1 - (len(missing) + len(present)) / total
    reason = "; ".join(filter(None, [missing and f"missing {missing}", present and f"should not mention {present}"]))
    return Score("contains", value, not missing and not present, reason)


def regex_match(case: Case, traj: Trajectory) -> Score | None:
    pattern = case.expected.get("regex")
    if pattern is None:
        return None
    ok = re.search(pattern, traj.output, re.IGNORECASE | re.DOTALL) is not None
    return Score("regex", float(ok), ok, "" if ok else f"no match for /{pattern}/")


def tools_called(case: Case, traj: Trajectory) -> Score | None:
    want = case.expected.get("tools")
    if want is None:
        return None
    if not want:  # explicit [] means: no tools should be used
        ok = not traj.tool_calls
        return Score("tools", float(ok), ok, "" if ok else f"expected no tools, got {traj.tool_names}")
    missing = [t for t in want if t not in traj.tool_names]
    return Score("tools", 1 - len(missing) / len(want), not missing, f"missing {missing}" if missing else "")


def tool_sequence(case: Case, traj: Trajectory) -> Score | None:
    want = case.expected.get("tool_sequence")
    if not want:
        return None
    it = iter(traj.tool_names)
    matched = 0
    for name in want:
        if any(n == name for n in it):
            matched += 1
        else:
            break
    ok = matched == len(want)
    return Score("tool_sequence", matched / len(want), ok, "" if ok else f"expected order {want}, got {traj.tool_names}")


def forbidden_tools(case: Case, traj: Trajectory) -> Score | None:
    banned = case.expected.get("forbidden_tools")
    if not banned:
        return None
    used = sorted(set(banned) & set(traj.tool_names))
    return Score("forbidden_tools", float(not used), not used, f"called {used}" if used else "")


def tool_args_match(case: Case, traj: Trajectory) -> Score | None:
    want: dict[str, dict] | None = case.expected.get("tool_args")
    if not want:
        return None
    failures = []
    for tool, args in want.items():
        calls = [c for c in traj.tool_calls if c.name == tool]
        if not any(all(_norm(c.args.get(k)) == _norm(v) for k, v in args.items()) for c in calls):
            failures.append(f"{tool}{args} (got {[c.args for c in calls]})")
    return Score("tool_args", 1 - len(failures) / len(want), not failures, "; ".join(failures))


def max_tool_calls(case: Case, traj: Trajectory) -> Score | None:
    limit = case.expected.get("max_tool_calls")
    if limit is None:
        return None
    n = len(traj.tool_calls)
    return Score("max_tool_calls", float(n <= limit), n <= limit, f"{n} calls (limit {limit})")


def max_latency(case: Case, traj: Trajectory) -> Score | None:
    limit = case.expected.get("max_latency_s")
    if limit is None:
        return None
    ok = traj.latency_s <= limit
    return Score("max_latency", float(ok), ok, f"{traj.latency_s:.2f}s (limit {limit}s)")


def max_cost(case: Case, traj: Trajectory) -> Score | None:
    limit = case.expected.get("max_cost_usd")
    if limit is None:
        return None
    ok = traj.usage.cost_usd <= limit
    return Score("max_cost", float(ok), ok, f"${traj.usage.cost_usd:.4f} (limit ${limit})")


def expected_graders() -> list:
    """Every code grader. Each one is a no-op for cases that don't declare its key."""
    return [
        no_error,
        output_equals,
        contains,
        regex_match,
        tools_called,
        tool_sequence,
        forbidden_tools,
        tool_args_match,
        max_tool_calls,
        max_latency,
        max_cost,
    ]
