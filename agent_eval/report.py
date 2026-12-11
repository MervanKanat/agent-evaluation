"""Console summary, run artifacts on disk, and regression checks against a baseline."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .runner import EvalReport


def format_summary(report: EvalReport) -> str:
    s = report.summary()
    k = s["trials_per_case"]
    lines = [
        f"\n== {s['name']} ==  {s['cases']} cases x {k} trials",
        f"pass rate        {s['pass_rate']:.1%}",
        f"{f'pass@{k}':<17}{s['pass_at_k']:.1%}   (solved at least once)",
        f"{f'pass^{k}':<17}{s['pass_hat_k']:.1%}   (solved every time)",
        f"errors           {s['errors']}",
        f"latency p50/p95  {s['latency_p50_s']:.2f}s / {s['latency_p95_s']:.2f}s",
        f"tokens in/out    {s['input_tokens']:,} / {s['output_tokens']:,}",
        f"cost agent/judge ${s['agent_cost_usd']:.4f} / ${s['judge_cost_usd']:.4f}",
        "graders:",
        *[f"  {name:<16} {v:.2f}" for name, v in s["graders"].items()],
    ]
    if s["tags"]:
        lines += ["by tag:", *[f"  {t:<16} {v:.1%}" for t, v in s["tags"].items()]]
    failing = [r for r in report.results if not r.pass_hat_k]
    if failing:
        lines.append("failing cases:")
        for r in failing:
            t = next(t for t in r.trials if not t.passed)
            why = t.trajectory.error or "; ".join(f"{sc.name}: {sc.reason}" for sc in t.scores if not sc.passed)
            lines.append(f"  {r.case.id} ({r.pass_rate:.0%}) {why}")
    return "\n".join(lines)


def save_run(report: EvalReport, out_dir: str | Path) -> Path:
    stamp = report.started_at.replace(":", "").replace("-", "").replace("+0000", "Z")
    run_dir = Path(out_dir) / f"{stamp}-{report.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {"summary": report.summary(), "cases": [r.to_dict() for r in report.results]}
    (run_dir / "results.json").write_text(json.dumps(payload, indent=2, default=str))
    (run_dir / "summary.txt").write_text(format_summary(report) + "\n")
    with (run_dir / "transcripts.md").open("w") as f:  # for human review
        for r in report.results:
            for t in r.trials:
                f.write(f"## {r.case.id} / trial {t.trial + 1} - {'PASS' if t.passed else 'FAIL'}\n\n```\n{t.trajectory.transcript()}\n```\n\n")
    return run_dir


def baseline_of(report: EvalReport) -> dict[str, Any]:
    s = report.summary()
    return {
        "name": s["name"],
        "pass_rate": s["pass_rate"],
        "pass_hat_k": s["pass_hat_k"],
        "cases": {r.case.id: r.pass_rate for r in report.results},
    }


def write_baseline(report: EvalReport, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(baseline_of(report), indent=2) + "\n")


def compare_to_baseline(report: EvalReport, path: str | Path, tolerance: float = 0.0) -> list[str]:
    """Regressions: overall pass rate dropped by more than `tolerance`, or a case
    that always passed in the baseline no longer always passes."""
    base = json.loads(Path(path).read_text())
    now = baseline_of(report)
    problems = []
    if now["pass_rate"] < base["pass_rate"] - tolerance:
        problems.append(f"pass rate {base['pass_rate']:.1%} -> {now['pass_rate']:.1%}")
    for case_id, rate in now["cases"].items():
        before = base["cases"].get(case_id)
        if before == 1.0 and rate < 1.0:
            problems.append(f"{case_id}: {before:.0%} -> {rate:.0%}")
    return problems
