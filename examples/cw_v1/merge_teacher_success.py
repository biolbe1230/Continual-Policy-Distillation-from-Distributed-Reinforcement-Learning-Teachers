from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import tyro


@dataclass(frozen=True)
class Args:
    output_path: Path
    input_paths: list[Path]


def _extract_task_results(payload: dict) -> dict[str, dict]:
    results = payload.get("results", payload)
    if not isinstance(results, dict):
        return {}
    task_results = {}
    for task_name, value in results.items():
        if not isinstance(value, dict) or "mean_success" not in value:
            continue
        task_results[task_name] = value
    return task_results


def main() -> None:
    args = tyro.cli(Args)
    merged = {}
    sources = []
    for input_path in args.input_paths:
        if not input_path.exists():
            continue
        with open(input_path, "r") as f:
            payload = json.load(f)
        task_results = _extract_task_results(payload)
        merged.update(task_results)
        sources.append(str(input_path))

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(
            {
                "sources": sources,
                "tasks": list(merged),
                "results": merged,
                **merged,
            },
            f,
            indent=4,
        )
    print(f"[CW-v1 Teacher Success Merge] wrote {args.output_path}")


if __name__ == "__main__":
    main()
