"""Runs an Eval: every case x every trial, graded, with bounded concurrency."""
from __future__ import annotations

import asyncio
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .agent import Agent, RunContext, timed_run
from .core import Case, CaseResult, Score, Trajectory, TrialResult
from .graders import Grader, expected_graders


@dataclass
class Eval:
    name: str
    cases: list[Case]
    agent: Agent
    graders: list[Grader] = field(default_factory=expected_graders)
    trials: int = 1
    concurrency: int = 4
    description: str = ""


@dataclass
class EvalReport:
    name: str
    started_at: str
    trials: int
    results: list[CaseResult]

    def summary(self) -> dict[str, Any]:
        trials = [t for r in self.results for t in r.trials]
        n = len(self.results) or 1
        latencies = sorted(t.trajectory.latency_s for t in trials) or [0.0]
        agent_cost = sum(t.trajectory.usage.cost_usd for t in trials)
        judge_cost = sum(s.details.get("judge_cost_usd", 0.0) for t in trials for s in t.scores)

        graders: dict[str, list[float]] = {}
        for t in trials:
            for s in t.scores:
                graders.setdefault(s.name, []).append(s.value)

        tags: dict[str, list[float]] = {}
        for r in self.results:
            for tag in r.case.tags:
                tags.setdefault(tag, []).append(r.pass_rate)

        return {
            "name": self.name,
            "started_at": self.started_at,
            "cases": len(self.results),
            "trials_per_case": self.trials,
            "pass_rate": statistics.fmean(r.pass_rate for r in self.results) if self.results else 0.0,
            "pass_at_k": sum(r.pass_at_k for r in self.results) / n,
            "pass_hat_k": sum(r.pass_hat_k for r in self.results) / n,
            "errors": sum(t.trajectory.error is not None for t in trials),
            "graders": {k: statistics.fmean(v) for k, v in sorted(graders.items())},
            "tags": {k: statistics.fmean(v) for k, v in sorted(tags.items())},
            "latency_p50_s": statistics.median(latencies),
            "latency_p95_s": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))],
            "input_tokens": sum(t.trajectory.usage.input_tokens for t in trials),
            "output_tokens": sum(t.trajectory.usage.output_tokens for t in trials),
            "agent_cost_usd": round(agent_cost, 6),
            "judge_cost_usd": round(judge_cost, 6),
        }


async def _grade(graders: list[Grader], case: Case, traj: Trajectory) -> list[Score]:
    scores = []
    for g in graders:
        name = getattr(g, "__name__", type(g).__name__)
        try:
            score = await asyncio.to_thread(g, case, traj)
        except Exception as exc:
            score = Score(name, 0.0, False, f"grader error: {type(exc).__name__}: {exc}")
        if score is not None:
            scores.append(score)
    return scores


async def run_eval(ev: Eval, trials: int | None = None, concurrency: int | None = None, progress: bool = True) -> EvalReport:
    k = trials or ev.trials
    sem = asyncio.Semaphore(concurrency or ev.concurrency)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    async def one(case: Case, trial: int) -> TrialResult:
        async with sem:
            traj = await timed_run(ev.agent, case, RunContext(trial=trial, seed=trial))
            scores = await _grade(ev.graders, case, traj)
            result = TrialResult(trial, traj, scores)
            if progress:
                print(f"  {'PASS' if result.passed else 'FAIL'}  {case.id} [trial {trial + 1}/{k}]", flush=True)
            return result

    tasks = {c.id: [asyncio.create_task(one(c, i)) for i in range(k)] for c in ev.cases}
    results = [CaseResult(c, list(await asyncio.gather(*tasks[c.id]))) for c in ev.cases]
    return EvalReport(ev.name, started, k, results)
