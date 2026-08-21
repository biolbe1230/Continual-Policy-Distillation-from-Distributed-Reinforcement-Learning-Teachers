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


def _compact_task_result(task_name: str, value: dict) -> dict:
    metadata = value.get("teacher_metadata")
    if not isinstance(metadata, dict):
        metadata = value.get("export_metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    modes = value.get("modes")
    compact = {
        "task": value.get("task", task_name),
        "mean_success": value.get("mean_success"),
        "mean_final_success": value.get("mean_final_success"),
        "mean_return": value.get("mean_return"),
        "num_episodes": value.get("num_episodes"),
        "primary_mode": value.get("primary_mode"),
        "deterministic": value.get("deterministic"),
        "checkpoint_kind": value.get("checkpoint_kind"),
        "teacher_path": value.get("teacher_path") or value.get("teacher_weights"),
        "per_task_success": value.get("per_task_success"),
        "modes": modes if isinstance(modes, dict) else None,
        "teacher_info": {
            key: metadata[key]
            for key in (
                "task",
                "task_index",
                "algorithm",
                "source",
                "export_kind",
                "randomization",
                "checkpoint_kind",
                "best_model_mode",
                "teacher_root",
                "training_best_success",
                "export_eval_success",
            )
            if key in metadata
        },
    }
    return {key: val for key, val in compact.items() if val is not None}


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
        merged.update(
            {
                task_name: _compact_task_result(task_name, result)
                for task_name, result in task_results.items()
            }
        )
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
