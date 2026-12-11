import asyncio
import json

from agent_eval import Case, Eval, FunctionAgent, run_eval
from agent_eval.graders import expected_graders
from agent_eval.report import compare_to_baseline, save_run, write_baseline


def make_eval(answer_fn, trials=3):
    cases = [Case("a", "q", expected={"contains": ["yes"]}), Case("b", "q", expected={"contains": ["yes"]})]
    return Eval("t", cases, FunctionAgent(answer_fn), expected_graders(), trials=trials)


def test_pass_at_k_vs_pass_hat_k():
    # case a always passes, case b passes only on trial 0
    ev = make_eval(lambda case, ctx: "yes" if case.id == "a" or ctx.trial == 0 else "no")
    s = asyncio.run(run_eval(ev, progress=False)).summary()
    assert s["pass_at_k"] == 1.0
    assert s["pass_hat_k"] == 0.5
    assert abs(s["pass_rate"] - (1 + 1 / 3) / 2) < 1e-9


def test_agent_exception_is_recorded_not_raised():
    def boom(case, ctx):
        raise RuntimeError("tool crashed")

    report = asyncio.run(run_eval(make_eval(boom, trials=1), progress=False))
    assert report.summary()["errors"] == 2
    assert not report.results[0].trials[0].passed


def test_baseline_regression(tmp_path):
    good = asyncio.run(run_eval(make_eval(lambda c, x: "yes"), progress=False))
    write_baseline(good, tmp_path / "base.json")
    assert compare_to_baseline(good, tmp_path / "base.json") == []

    bad = asyncio.run(run_eval(make_eval(lambda c, x: "yes" if c.id == "a" else "no"), progress=False))
    problems = compare_to_baseline(bad, tmp_path / "base.json")
    assert any(p.startswith("b:") for p in problems)

    run_dir = save_run(bad, tmp_path / "runs")
    data = json.loads((run_dir / "results.json").read_text())
    assert data["summary"]["cases"] == 2
