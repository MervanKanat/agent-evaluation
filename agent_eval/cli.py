"""agent-eval run evals/toy_agent_eval.py --trials 3 --baseline evals/baselines/toy_agent.json"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import sys
from pathlib import Path

from .dataset import filter_cases
from .report import compare_to_baseline, format_summary, save_run, write_baseline
from .runner import Eval, run_eval


def load_eval(path: str) -> Eval:
    spec = importlib.util.spec_from_file_location(Path(path).stem.replace(".", "_"), path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).resolve().parent.parent))  # repo root, so examples/ imports work
    spec.loader.exec_module(module)
    if hasattr(module, "build_eval"):
        return module.build_eval()
    if hasattr(module, "EVAL"):
        return module.EVAL
    raise SystemExit(f"{path} must define EVAL or build_eval()")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agent-eval")
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run an eval file")
    run.add_argument("eval_file")
    run.add_argument("--trials", type=int, help="runs per case (enables pass@k / pass^k)")
    run.add_argument("--concurrency", type=int)
    run.add_argument("--tags", nargs="*", help="only cases with any of these tags")
    run.add_argument("--cases", nargs="*", help="only these case ids")
    run.add_argument("--out", default="runs", help="where run artifacts go")
    run.add_argument("--baseline", help="baseline JSON to check for regressions")
    run.add_argument("--update-baseline", action="store_true", help="write this run as the new baseline")
    run.add_argument("--tolerance", type=float, default=0.0, help="allowed drop in overall pass rate")
    run.add_argument("--min-pass-rate", type=float, help="fail if pass rate is below this (0..1)")
    run.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args(argv)

    ev = load_eval(args.eval_file)
    ev.cases = filter_cases(ev.cases, args.tags, args.cases)
    report = asyncio.run(run_eval(ev, args.trials, args.concurrency, progress=not args.quiet))
    print(format_summary(report))
    print(f"\nartifacts: {save_run(report, args.out)}")

    code = 0
    if args.baseline and args.update_baseline:
        write_baseline(report, args.baseline)
        print(f"baseline written: {args.baseline}")
    elif args.baseline and Path(args.baseline).exists():
        regressions = compare_to_baseline(report, args.baseline, args.tolerance)
        if regressions:
            print("\nREGRESSIONS vs baseline:\n  " + "\n  ".join(regressions))
            code = 1
        else:
            print("\nno regressions vs baseline")
    if args.min_pass_rate is not None and report.summary()["pass_rate"] < args.min_pass_rate:
        print(f"pass rate below {args.min_pass_rate:.0%}")
        code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
