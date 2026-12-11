from agent_eval import Case, ToolCall, Trajectory
from agent_eval.graders import code


def traj(output="", calls=()):
    return Trajectory(output=output, tool_calls=[ToolCall(n, a) for n, a in calls])


def test_contains_and_not_contains():
    case = Case("c", "q", expected={"contains": ["18"], "not_contains": ["rain"]})
    assert code.contains(case, traj("It is 18°C")).passed
    s = code.contains(case, traj("18°C and rain"))
    assert not s.passed and s.value == 0.5


def test_grader_skips_when_key_absent():
    assert code.contains(Case("c", "q"), traj("x")) is None


def test_tools_empty_list_means_no_tools():
    case = Case("c", "q", expected={"tools": []})
    assert code.tools_called(case, traj("hi")).passed
    assert not code.tools_called(case, traj("hi", [("get_weather", {})])).passed


def test_tool_sequence_allows_gaps_and_repeats():
    case = Case("c", "q", expected={"tool_sequence": ["a", "a", "b"]})
    assert code.tool_sequence(case, traj(calls=[("a", {}), ("x", {}), ("a", {}), ("b", {})])).passed
    s = code.tool_sequence(case, traj(calls=[("a", {}), ("b", {})]))
    assert not s.passed and abs(s.value - 1 / 3) < 1e-9


def test_tool_args_normalizes_values():
    case = Case("c", "q", expected={"tool_args": {"fx": {"amount": 100, "to": "TRY"}}})
    assert code.tool_args_match(case, traj(calls=[("fx", {"amount": 100.0, "to": "try"})])).passed
    assert not code.tool_args_match(case, traj(calls=[("fx", {"amount": 5, "to": "TRY"})])).passed


def test_forbidden_tools():
    case = Case("c", "q", expected={"forbidden_tools": ["calculator"]})
    assert not code.forbidden_tools(case, traj(calls=[("calculator", {})])).passed
