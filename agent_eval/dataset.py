"""Datasets are JSONL or YAML files of cases. One case per line / list item:

{"id": "weather-ist", "input": "Weather in Istanbul?", "expected": {"tools": ["get_weather"], "contains": ["18"]}, "tags": ["weather"]}
"""
from __future__ import annotations

import json
from pathlib import Path

from .core import Case


def load_cases(path: str | Path) -> list[Case]:
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    elif path.suffix in {".yaml", ".yml"}:
        import yaml

        rows = yaml.safe_load(path.read_text()) or []
    elif path.suffix == ".json":
        rows = json.loads(path.read_text())
    else:
        raise ValueError(f"unsupported dataset format: {path.suffix}")

    cases, seen = [], set()
    for row in rows:
        case = Case(
            id=str(row["id"]),
            input=row["input"],
            expected=row.get("expected", {}),
            tags=row.get("tags", []),
            metadata=row.get("metadata", {}),
        )
        if case.id in seen:
            raise ValueError(f"duplicate case id: {case.id}")
        seen.add(case.id)
        cases.append(case)
    return cases


def filter_cases(cases: list[Case], tags: list[str] | None = None, ids: list[str] | None = None) -> list[Case]:
    if tags:
        cases = [c for c in cases if set(tags) & set(c.tags)]
    if ids:
        cases = [c for c in cases if c.id in ids]
    return cases
