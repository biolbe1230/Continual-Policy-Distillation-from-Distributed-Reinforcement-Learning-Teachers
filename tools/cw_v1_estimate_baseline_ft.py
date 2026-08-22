"""Estimate CW forward transfer for an existing baseline run.

The current CW-v1 baseline runs were evaluated at four checkpoints per stage,
but older runs used cumulative optimizer-step names while the newer CPD run
stores epoch-progress names.  This script therefore matches checkpoints by
their ordinal position within each stage (1st with 1st, ..., 4th with 4th).

The reference curve is read from a CPD run's
``baseline_checkpoint_metrics``.  The candidate curve is read from another
run's ``checkpoint_metrics`` and uses ``avg_current`` as the current-task
success rate.  With one task per stage, this is the same current-task value
needed for a rough ContinualWorld-style FT estimate.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any


_CHECKPOINT_NAME = re.compile(r"^(?:base_)?(\d+(?:\.\d+)?)$")


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _stage_number(key: str) -> int | None:
    match = re.fullmatch(r"stage(\d+)", str(key))
    return int(match.group(1)) if match else None


def _checkpoint_stage(checkpoint_id: str) -> int | None:
    prefix = str(checkpoint_id).split(":", maxsplit=1)[0]
    try:
        return int(prefix)
    except ValueError:
        return None


def _checkpoint_order(checkpoint_id: str, metadata: dict[str, Any]) -> float:
    """Return the best available progress value for sorting one stage."""
    for field in ("checkpoint_progress", "checkpoint_update_step"):
        value = metadata.get(field)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)

    name = str(checkpoint_id).split(":", maxsplit=1)[-1]
    match = _CHECKPOINT_NAME.fullmatch(name)
    if match:
        return float(match.group(1))
    return float("inf")


def _sorted_stage_entries(
    values: dict[str, Any],
    stage_number: int,
) -> list[tuple[str, dict[str, Any]]]:
    entries = []
    for checkpoint_id, metadata in values.items():
        if _checkpoint_stage(checkpoint_id) != stage_number:
            continue
        if not isinstance(metadata, dict):
            continue
        entries.append((str(checkpoint_id), metadata))
    return sorted(entries, key=lambda item: _checkpoint_order(*item))


def _interpolate(values: list[float], target_count: int) -> list[float]:
    """Resample a checkpoint curve on ordinal relative-progress positions."""
    if not values or target_count <= 0:
        return []
    if target_count == 1:
        return [float(values[0])]
    if len(values) == target_count:
        return list(values)
    if len(values) == 1:
        return [float(values[0])] * target_count

    source_x = [index / (len(values) - 1) for index in range(len(values))]
    target_x = [index / (target_count - 1) for index in range(target_count)]
    result = []
    for x in target_x:
        right = next(
            (index for index, source_value in enumerate(source_x) if source_value >= x),
            len(source_x) - 1,
        )
        if right == 0:
            result.append(float(values[0]))
            continue
        left = right - 1
        weight = (x - source_x[left]) / (source_x[right] - source_x[left])
        result.append(float(values[left] + weight * (values[right] - values[left])))
    return result


def _finite_mean(values: list[float]) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return sum(finite) / len(finite) if finite else 0.0


def estimate_ft(
    reference_meta: dict[str, Any],
    candidate_meta: dict[str, Any],
) -> dict[str, Any]:
    stage_tasks = reference_meta.get("stage_tasks") or candidate_meta.get("stage_tasks", {})
    if not isinstance(stage_tasks, dict):
        raise ValueError("Missing or invalid stage_tasks metadata.")

    reference_metrics = reference_meta.get("checkpoint_metrics", {})
    candidate_metrics = candidate_meta.get("checkpoint_metrics", {})
    if not isinstance(reference_metrics, dict) or not reference_metrics:
        raise ValueError(
            "Reference metadata has no baseline_checkpoint_metrics. "
            "Use a run containing the independent base checkpoints."
        )
    if not isinstance(candidate_metrics, dict) or not candidate_metrics:
        raise ValueError("Candidate metadata has no checkpoint_metrics.")

    stage_details: dict[str, Any] = {}
    task_raw: dict[str, float] = {}
    task_normalized: dict[str, float] = {}
    stage_candidate_means = []
    stage_reference_means = []

    stage_numbers = sorted(
        number
        for key in stage_tasks
        if (number := _stage_number(str(key))) is not None
    )
    for stage_number in stage_numbers:
        tasks = stage_tasks.get(f"stage{stage_number}", [])
        if not isinstance(tasks, list) or len(tasks) != 1:
            # The current CW10 setup is one task per stage.  Skipping grouped
            # stages avoids silently turning avg_current into a wrong metric.
            continue
        task = str(tasks[0])
        reference_entries = _sorted_stage_entries(reference_metrics, stage_number)
        candidate_entries = _sorted_stage_entries(candidate_metrics, stage_number)
        if not reference_entries or not candidate_entries:
            continue

        reference_values = [
            float(metadata["avg_current"])
            for _, metadata in reference_entries
            if isinstance(metadata.get("avg_current"), (int, float))
        ]
        candidate_values = [
            float(metadata["avg_current"])
            for _, metadata in candidate_entries
            if isinstance(metadata.get("avg_current"), (int, float))
        ]
        if not reference_values or not candidate_values:
            continue

        count = max(len(reference_values), len(candidate_values))
        reference_curve = _interpolate(reference_values, count)
        candidate_curve = _interpolate(candidate_values, count)
        reference_mean = _finite_mean(reference_curve)
        candidate_mean = _finite_mean(candidate_curve)
        raw = candidate_mean - reference_mean
        normalized = raw / (1.0 - reference_mean) if reference_mean < 1.0 else 0.0

        stage_candidate_means.append(candidate_mean)
        stage_reference_means.append(reference_mean)
        task_raw[task] = raw
        task_normalized[task] = normalized
        stage_details[str(stage_number)] = {
            "task": task,
            "reference_checkpoints": [checkpoint_id for checkpoint_id, _ in reference_entries],
            "candidate_checkpoints": [checkpoint_id for checkpoint_id, _ in candidate_entries],
            "reference_success_curve": reference_curve,
            "candidate_success_curve": candidate_curve,
            "reference_mean_success": reference_mean,
            "candidate_mean_success": candidate_mean,
            "forward_transfer_raw": raw,
            "forward_transfer_normalized": normalized,
        }

    if not stage_candidate_means:
        raise ValueError("No matching one-task stages were found between the two metadata files.")

    average_raw = _finite_mean([
        candidate - reference
        for candidate, reference in zip(stage_candidate_means, stage_reference_means)
    ])
    average_reference = _finite_mean(stage_reference_means)
    average_normalized = (
        average_raw / (1.0 - average_reference)
        if average_reference < 1.0
        else 0.0
    )
    return {
        "metric": "approximate_forward_transfer",
        "num_matched_stages": len(stage_candidate_means),
        "average_forward_transfer_raw": average_raw,
        "average_forward_transfer_normalized": average_normalized,
        "forward_transfer_per_task": task_raw,
        "forward_transfer_normalized_per_task": task_normalized,
        "stage_details": stage_details,
        "assumptions": [
            "The reference base curve comes from baseline_checkpoint_metrics.success.",
            "The candidate current-task curve comes from checkpoint_metrics.avg_current.",
            "Checkpoints are matched by ordinal position within each stage.",
            "Only one-task-per-stage entries are included.",
            "This is an approximate FT estimate because old baseline runs do not expose a shared normalized epoch field.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference-meta",
        type=Path,
        default=Path("run_results/cw10_v1_finetune/student_eval_meta.json"),
        help="student_eval_meta.json containing baseline_checkpoint_metrics.",
    )
    parser.add_argument(
        "--candidate-meta",
        type=Path,
        required=True,
        help="student_eval_meta.json for finetune/EWC/KL/another baseline.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path; defaults to <candidate-dir>/approximate_ft.json.",
    )
    args = parser.parse_args()

    reference_meta = _load_json(args.reference_meta)
    candidate_meta = _load_json(args.candidate_meta)
    result = estimate_ft(reference_meta, candidate_meta)
    result["reference_meta"] = str(args.reference_meta)
    result["candidate_meta"] = str(args.candidate_meta)

    output_path = args.output or args.candidate_meta.parent / "approximate_ft.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        json.dump(result, handle, indent=4)
    print(json.dumps(result, indent=2))
    print(f"[Approximate FT] wrote {output_path}")


if __name__ == "__main__":
    main()
