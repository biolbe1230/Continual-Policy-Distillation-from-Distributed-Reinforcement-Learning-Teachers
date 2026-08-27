from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
import csv

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _safe_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return 0.0
    return float(np.mean(np.nan_to_num(values, nan=0.0)))


def _safe_std(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return 0.0
    return float(np.std(np.nan_to_num(values, nan=0.0)))


def _json_dump(path: Path, payload: dict[str, Any]) -> None:
    with open(path, "w") as f:
        json.dump(payload, f, indent=4)


def _load_teacher_success_rates(
    data_dir: Path,
    meta_rates: dict[str, float] | None,
) -> dict[str, float]:
    """Load teacher baselines, preferring the current student-test metadata."""
    rates = {key: float(value) for key, value in (meta_rates or {}).items()}
    teacher_eval_path = data_dir / "teacher_eval_meta.json"
    if not teacher_eval_path.exists():
        teacher_eval_path = data_dir / "cw_v1_teacher_eval.json"
    if not teacher_eval_path.exists():
        return rates
    try:
        with open(teacher_eval_path, "r") as f:
            teacher_eval = json.load(f)
    except (OSError, json.JSONDecodeError):
        return rates
    for task_name, task_result in teacher_eval.items():
        if (
            task_name not in rates
            and isinstance(task_result, dict)
            and "mean_success" in task_result
        ):
            rates[task_name] = float(task_result["mean_success"])
    return rates


def _load_eval_inputs(
    data_dir: Path,
) -> tuple[np.ndarray, dict[int, list[str]], list[str], dict[str, float], dict[str, Any]]:
    data_dir = Path(data_dir)
    results_path = data_dir / "checkpoint_eval_success.npy"
    eval_meta_path = data_dir / "student_eval_meta.json"
    legacy_eval_meta_path = data_dir / "eval_stages_meta.json"
    stage_meta_path = data_dir / "stages_meta.json"
    if eval_meta_path.exists():
        with open(eval_meta_path, "r") as f:
            meta = json.load(f)
    elif legacy_eval_meta_path.exists():
        with open(legacy_eval_meta_path, "r") as f:
            meta = json.load(f)
    elif stage_meta_path.exists():
        with open(stage_meta_path, "r") as f:
            meta = json.load(f)
    else:
        raise FileNotFoundError(
            f"Missing eval metadata: {eval_meta_path}, "
            f"{legacy_eval_meta_path}, or {stage_meta_path}"
        )

    matrix_values = meta.get("checkpoint_eval_success")
    if matrix_values is not None:
        matrix = np.asarray(matrix_values, dtype=np.float32)
    elif results_path.exists():
        matrix = np.load(results_path)
    else:
        raise FileNotFoundError(
            "Missing success matrix in student_eval_meta.json and missing "
            f"legacy matrix file: {results_path}"
        )
    stage_tasks = {
        int(str(key).replace("stage", "")): list(value)
        for key, value in meta.get("stage_tasks", {}).items()
        if str(key).startswith("stage")
    }
    task_names = list(meta.get("tasks", []))
    if not task_names:
        task_names = [
            task
            for stage_number in sorted(stage_tasks)
            for task in stage_tasks[stage_number]
        ]
    teacher_success_rates = _load_teacher_success_rates(
        data_dir,
        meta.get("teacher_success_rates", {}),
    )
    return matrix, stage_tasks, task_names, teacher_success_rates, meta


def _assert_has_student_eval(matrix: np.ndarray, data_dir: Path) -> None:
    if np.any(np.isfinite(matrix)):
        return
    raise ValueError(
        "Student checkpoint evaluation matrix has no finite entries. "
        f"Run student testing first, e.g. tools/cw_v1_test_teacher_and_student.sh "
        f"--run-name {data_dir.name}; current metadata: "
        f"{data_dir / 'student_eval_meta.json'}"
    )


def _compute_curve_forward_transfer(
    eval_meta: dict[str, Any],
    stage_tasks: dict[int, list[str]],
    task_names: list[str],
    reference_eval_meta: dict[str, Any] | None = None,
    include_zero_anchor: bool = False,
) -> dict[str, Any] | None:
    """Compute FT from checkpoint curves on a normalized epoch grid.

    With ``reference_eval_meta`` this compares a continual run to a separate
    finetune run.  Without it, the legacy per-stage ``base_*`` checkpoints in
    the candidate run are used as the independent reference. In both cases,
    the curve score is a trapezoidal AUC divided by its observed progress span.
    With ``include_zero_anchor``, a missing epoch-zero checkpoint is treated
    as a zero-success anchor for compatibility with older finetune runs.
    """

    def progress_from_key(checkpoint_id: str) -> int:
        name = str(checkpoint_id).split(":", maxsplit=1)[-1]
        if name.startswith("base_"):
            name = name[5:]
        try:
            return int(name)
        except ValueError:
            return 0

    def student_curve(
        meta: dict[str, Any],
        stage_number: int,
        task: str,
    ) -> list[tuple[float, float]]:
        meta_tasks = list(meta.get("tasks", []))
        if task not in meta_tasks:
            return []
        task_index = meta_tasks.index(task)
        target = int(meta.get("checkpoint_progress_target", 0) or 0)
        values_by_checkpoint = meta.get("checkpoint_task_success", {})
        checkpoint_metrics = meta.get("checkpoint_metrics", {})
        curve = []
        for checkpoint_id, values in values_by_checkpoint.items():
            if not str(checkpoint_id).startswith(f"{stage_number}:"):
                continue
            values = list(values) if isinstance(values, (list, tuple)) else []
            if task_index >= len(values) or values[task_index] is None:
                continue
            progress = int(
                checkpoint_metrics.get(checkpoint_id, {}).get(
                    "checkpoint_progress",
                    progress_from_key(checkpoint_id),
                )
            )
            if progress >= 0:
                curve.append((float(progress), float(values[task_index])))
        if not curve:
            return []
        resolved_target = target or int(max(progress for progress, _ in curve))
        normalized = [
            (progress / max(1, resolved_target), success)
            for progress, success in curve
        ]
        if include_zero_anchor and not any(progress == 0.0 for progress, _ in normalized):
            normalized.append((0.0, 0.0))
        return sorted(normalized)

    def baseline_curve(
        meta: dict[str, Any],
        stage_number: int,
        task: str,
    ) -> list[tuple[float, float]]:
        target = int(meta.get("checkpoint_progress_target", 0) or 0)
        values_by_checkpoint = meta.get("baseline_checkpoint_task_success", {})
        checkpoint_metrics = meta.get("baseline_checkpoint_metrics", {})
        curve = []
        for checkpoint_id, values in values_by_checkpoint.items():
            if not str(checkpoint_id).startswith(f"{stage_number}:"):
                continue
            value = values.get(task) if isinstance(values, dict) else None
            if value is None:
                continue
            progress = int(
                checkpoint_metrics.get(checkpoint_id, {}).get(
                    "checkpoint_progress",
                    progress_from_key(checkpoint_id),
                )
            )
            if progress >= 0:
                curve.append((float(progress), float(value)))
        if not curve:
            return []
        resolved_target = target or int(max(progress for progress, _ in curve))
        normalized = [
            (progress / max(1, resolved_target), success)
            for progress, success in curve
        ]
        if include_zero_anchor and not any(progress == 0.0 for progress, _ in normalized):
            normalized.append((0.0, 0.0))
        return sorted(normalized)

    def merge_and_auc(
        candidate_curve: list[tuple[float, float]],
        reference_curve: list[tuple[float, float]],
    ) -> tuple[float, float, list[float]] | None:
        if not candidate_curve or not reference_curve:
            return None
        candidate_points = {float(progress): success for progress, success in candidate_curve}
        reference_points = {float(progress): success for progress, success in reference_curve}
        grid = np.asarray(
            sorted(set(candidate_points) | set(reference_points)),
            dtype=np.float32,
        )
        if grid.size == 0:
            return None
        candidate_ordered = sorted(candidate_points.items())
        candidate_x = np.asarray(
            [progress for progress, _ in candidate_ordered], dtype=np.float32
        )
        candidate_y = np.asarray(
            [success for _, success in candidate_ordered], dtype=np.float32
        )
        reference_ordered = sorted(reference_points.items())
        reference_x = np.asarray(
            [progress for progress, _ in reference_ordered], dtype=np.float32
        )
        reference_y = np.asarray(
            [success for _, success in reference_ordered], dtype=np.float32
        )
        candidate_values = np.interp(grid, candidate_x, candidate_y)
        reference_values = np.interp(grid, reference_x, reference_y)
        if grid.size == 1:
            return float(candidate_values[0]), float(reference_values[0]), grid.tolist()
        width = float(grid[-1] - grid[0])
        if width <= 0.0:
            return float(candidate_values[-1]), float(reference_values[-1]), grid.tolist()
        trapezoid = getattr(np, "trapezoid", np.trapz)
        candidate_auc = float(trapezoid(candidate_values, grid) / width)
        reference_auc = float(trapezoid(reference_values, grid) / width)
        return candidate_auc, reference_auc, grid.tolist()

    reference_source = "external_finetune" if reference_eval_meta is not None else "stage_base"
    per_task_raw: dict[str, float] = {}
    per_task_normalized: dict[str, float] = {}
    stage_results: dict[str, Any] = {}
    candidate_aucs = []
    reference_aucs = []
    for stage_number, tasks in sorted(stage_tasks.items()):
        if len(tasks) != 1:
            continue
        task = tasks[0]
        candidate_curve = student_curve(eval_meta, stage_number, task)
        reference_curve = (
            student_curve(reference_eval_meta, stage_number, task)
            if reference_eval_meta is not None
            else baseline_curve(eval_meta, stage_number, task)
        )
        result = merge_and_auc(candidate_curve, reference_curve)
        if result is None:
            continue
        candidate_auc, reference_auc, grid = result
        raw = candidate_auc - reference_auc
        normalized = raw / (1.0 - reference_auc) if reference_auc < 1.0 else 0.0
        per_task_raw[task] = raw
        per_task_normalized[task] = normalized
        candidate_aucs.append(candidate_auc)
        reference_aucs.append(reference_auc)
        stage_results[f"stage{stage_number}"] = {
            "task": task,
            "candidate_auc": candidate_auc,
            "reference_auc": reference_auc,
            "forward_transfer_raw": raw,
            "forward_transfer_normalized": normalized,
            "progress_grid": grid,
            "candidate_num_checkpoints": len(candidate_curve),
            "reference_num_checkpoints": len(reference_curve),
        }

    if not per_task_raw:
        return None
    overall_candidate = float(np.mean(candidate_aucs))
    overall_reference = float(np.mean(reference_aucs))
    overall_raw = overall_candidate - overall_reference
    return {
        "metric": "checkpoint_learning_curve_auc_forward_transfer",
        "reference_source": reference_source,
        "average_raw": overall_raw,
        "average_normalized": (
            overall_raw / (1.0 - overall_reference)
            if overall_reference < 1.0
            else 0.0
        ),
        "raw_per_task": per_task_raw,
        "normalized_per_task": per_task_normalized,
        "stage_results": stage_results,
        "num_tasks": len(per_task_raw),
        "definition": (
            "trapezoidal AUC of success over normalized saved-checkpoint "
            "progress, divided by the observed progress interval"
        ),
    }


def _online_stage_points(
    eval_meta: dict[str, Any],
    stage_number: int,
) -> tuple[str, list[dict[str, Any]]]:
    stage_data = eval_meta.get("stage_curves", {}).get(f"stage{stage_number}", {})
    task = str(stage_data.get("task", ""))
    points = stage_data.get("evaluations", [])
    if not isinstance(points, list):
        points = []
    return task, [point for point in points if isinstance(point, dict)]


def _auc_from_points(points: list[dict[str, Any]], task: str) -> float | None:
    values = []
    for point in points:
        progress = point.get("relative_progress")
        success = point.get("success_per_task", {}).get(task)
        if isinstance(progress, (int, float)) and isinstance(success, (int, float)):
            values.append((float(progress), float(success)))
    if not values:
        return None
    values.sort(key=lambda item: item[0])
    # Keep the last observation if a resumed run wrote the same epoch twice.
    deduplicated: dict[float, float] = {}
    for progress, success in values:
        deduplicated[progress] = success
    ordered_progress = sorted(deduplicated)
    x = np.asarray(ordered_progress, dtype=np.float32)
    y = np.asarray([deduplicated[value] for value in ordered_progress], dtype=np.float32)
    if len(x) == 1:
        return float(y[0])
    trapezoid = getattr(np, "trapezoid", np.trapz)
    return float(trapezoid(y, x))


def compute_online_auc_ft(
    reference_meta: dict[str, Any],
    candidate_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compare online current-task learning AUCs stage by stage.

    The reference and candidate must use the same normalized epoch grid and
    evaluation protocol.  A stage's normalized FT is
    ``(candidate_auc - reference_auc) / (1 - reference_auc)``; the final
    normalized FT is the mean of the available stage values.
    """
    reference_stages = reference_meta.get("stage_curves", {})
    candidate_stages = candidate_meta.get("stage_curves", {})
    if not isinstance(reference_stages, dict) or not isinstance(candidate_stages, dict):
        raise ValueError("Both evaluation files must contain stage_curves.")

    stage_results: dict[str, Any] = {}
    raw_values = []
    normalized_values = []
    for stage_key in sorted(set(reference_stages) & set(candidate_stages)):
        try:
            stage_number = int(str(stage_key).replace("stage", ""))
        except ValueError:
            continue
        reference_task, reference_points = _online_stage_points(reference_meta, stage_number)
        candidate_task, candidate_points = _online_stage_points(candidate_meta, stage_number)
        task = candidate_task or reference_task
        if not task or task != reference_task:
            continue
        reference_auc = _auc_from_points(reference_points, task)
        candidate_auc = _auc_from_points(candidate_points, task)
        if reference_auc is None or candidate_auc is None:
            continue
        raw = candidate_auc - reference_auc
        normalized = raw / (1.0 - reference_auc) if reference_auc < 1.0 else 0.0
        raw_values.append(raw)
        normalized_values.append(normalized)
        stage_results[stage_key] = {
            "task": task,
            "reference_auc": reference_auc,
            "candidate_auc": candidate_auc,
            "forward_transfer_raw": raw,
            "forward_transfer_normalized": normalized,
            "reference_num_evaluations": len(reference_points),
            "candidate_num_evaluations": len(candidate_points),
        }

    if not normalized_values:
        raise ValueError("No stage has both reference and candidate AUC data.")
    return {
        "metric": "online_learning_curve_auc_forward_transfer",
        "num_matched_stages": len(normalized_values),
        "average_forward_transfer_raw": float(np.mean(raw_values)),
        "average_forward_transfer_normalized": float(np.mean(normalized_values)),
        "stage_results": stage_results,
        "reference_eval_frequency": reference_meta.get("eval_frequency"),
        "candidate_eval_frequency": candidate_meta.get("eval_frequency"),
        "reference_eval_num_episodes": reference_meta.get("eval_num_episodes"),
        "candidate_eval_num_episodes": candidate_meta.get("eval_num_episodes"),
        "definition": "trapezoidal AUC over relative epoch progress, averaged over stages",
    }


def write_online_eval_plot(
    data_dir: Path,
    eval_meta: dict[str, Any],
    reference_meta: dict[str, Any] | None = None,
) -> Path:
    """Write current-task online learning curves, optionally with a reference."""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = sorted(
        eval_meta.get("stage_curves", {}),
        key=lambda value: int(str(value).replace("stage", "")),
    )
    if not stages:
        raise ValueError("No stage_curves available for plotting.")
    columns = min(5, max(1, len(stages)))
    rows = int(np.ceil(len(stages) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 3.2 * rows), squeeze=False)
    axes_flat = axes.reshape(-1)

    for axis, stage_key in zip(axes_flat, stages):
        stage_number = int(str(stage_key).replace("stage", ""))
        task, points = _online_stage_points(eval_meta, stage_number)
        x = [point.get("relative_progress", 0.0) for point in points]
        y = [point.get("success_per_task", {}).get(task, np.nan) for point in points]
        axis.plot(x, y, marker="o", label=eval_meta.get("run_name", "candidate"))
        if reference_meta is not None:
            ref_task, ref_points = _online_stage_points(reference_meta, stage_number)
            ref_x = [point.get("relative_progress", 0.0) for point in ref_points]
            ref_y = [point.get("success_per_task", {}).get(ref_task, np.nan) for point in ref_points]
            axis.plot(ref_x, ref_y, linestyle="--", label=reference_meta.get("run_name", "reference"))
        axis.set_title(f"Stage {stage_number}: {task}")
        axis.set_xlabel("relative epoch")
        axis.set_ylabel("success")
        axis.set_ylim(-0.05, 1.05)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    for axis in axes_flat[len(stages):]:
        axis.set_visible(False)
    figure.tight_layout()
    output_dir = Path(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "online_eval_curves.png"
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def compute_cw_metrics(
    success_matrix: np.ndarray,
    stage_tasks: dict[int, list[str]],
    task_names: list[str],
    teacher_success_rates: dict[str, float] | None = None,
    eval_meta: dict[str, Any] | None = None,
    ft_reference_eval_meta: dict[str, Any] | None = None,
    include_zero_anchor: bool = False,
) -> dict[str, Any]:
    """Compute compact Continual-World-style metrics from stage-task success.

    ``success_matrix[i, j]`` is the best checkpoint success on task ``j`` after
    finishing stage ``i + 1``. This mirrors SuperLongCPD's test watcher output.
    """
    matrix = np.asarray(success_matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("success_matrix must be rank-2 [stage, task].")
    if len(task_names) != matrix.shape[1]:
        raise ValueError(
            f"task_names length {len(task_names)} does not match "
            f"matrix width {matrix.shape[1]}."
        )

    last_valid_row = -1
    for row_idx in range(matrix.shape[0] - 1, -1, -1):
        if np.any(np.isfinite(matrix[row_idx])):
            last_valid_row = row_idx
            break
    if last_valid_row < 0:
        raise ValueError("success_matrix has no finite entries.")

    final_row = np.nan_to_num(matrix[last_valid_row], nan=0.0)
    task_to_stage = {
        task: stage_number
        for stage_number, tasks in stage_tasks.items()
        for task in tasks
    }
    learned_scores = []
    final_scores_for_learned = []
    for task_idx, task_name in enumerate(task_names):
        learned_stage = int(task_to_stage.get(task_name, 0))
        if learned_stage <= 0 or learned_stage - 1 >= matrix.shape[0]:
            continue
        learned_score = matrix[learned_stage - 1, task_idx]
        if not np.isfinite(learned_score):
            continue
        learned_scores.append(float(learned_score))
        final_scores_for_learned.append(float(final_row[task_idx]))

    learned_scores_arr = np.asarray(learned_scores, dtype=np.float32)
    final_learned_arr = np.asarray(final_scores_for_learned, dtype=np.float32)
    forgetting_per_task = learned_scores_arr - final_learned_arr

    future_values = []
    for stage_number in range(1, min(matrix.shape[0], max(stage_tasks, default=0)) + 1):
        future_tasks = [
            task
            for later_stage in range(stage_number + 1, max(stage_tasks, default=0) + 1)
            for task in stage_tasks.get(later_stage, [])
        ]
        future_indices = [task_names.index(task) for task in future_tasks if task in task_names]
        if future_indices:
            future_values.append(_safe_mean(matrix[stage_number - 1, future_indices]))

    teacher_normalized = {}
    retention_ratios = {}
    if teacher_success_rates:
        for task_idx, task_name in enumerate(task_names):
            teacher_score = float(teacher_success_rates.get(task_name, 0.0))
            if teacher_score > 1e-6:
                teacher_normalized[task_name] = float(final_row[task_idx]) / teacher_score
                learned_stage = int(task_to_stage.get(task_name, 0))
                if 1 <= learned_stage <= matrix.shape[0]:
                    learned_value = matrix[learned_stage - 1, task_idx]
                    if np.isfinite(learned_value):
                        retention_ratios[task_name] = float(learned_value) / teacher_score

    curve_ft = _compute_curve_forward_transfer(
        eval_meta or {},
        stage_tasks,
        task_names,
        reference_eval_meta=ft_reference_eval_meta,
        include_zero_anchor=include_zero_anchor,
    )
    if curve_ft is None:
        forward_transfer_raw = _safe_mean(np.asarray(future_values, dtype=np.float32))
        forward_transfer_normalized = None
        forward_transfer_note = (
            "Fallback stage-granularity proxy; independent single-task "
            "learning curves were not found in student_eval_meta.json."
        )
    else:
        forward_transfer_raw = curve_ft["average_raw"]
        forward_transfer_normalized = curve_ft["average_normalized"]
        forward_transfer_note = (
            "ContinualWorld-style FT from trapezoidal AUCs over equal "
            "normalized checkpoint progress using "
            f"{curve_ft['reference_source']} as the reference."
        )

    return {
        "num_stages": int(matrix.shape[0]),
        "num_tasks": int(matrix.shape[1]),
        "tasks": list(task_names),
        "task_instance_to_env_name": dict(
            (eval_meta or {}).get("task_instance_to_env_name", {})
        ),
        "final_average_success": _safe_mean(final_row),
        "final_success_per_task": {
            task_name: float(final_row[task_idx])
            for task_idx, task_name in enumerate(task_names)
        },
        "average_success_after_learning": _safe_mean(learned_scores_arr),
        "average_forgetting": _safe_mean(forgetting_per_task),
        "average_backward_transfer": -_safe_mean(forgetting_per_task),
        "average_forward_transfer_raw": forward_transfer_raw,
        "average_forward_transfer_normalized": forward_transfer_normalized,
        "forward_transfer_per_task": (
            curve_ft["raw_per_task"] if curve_ft is not None else {}
        ),
        "forward_transfer_normalized_per_task": (
            curve_ft["normalized_per_task"] if curve_ft is not None else {}
        ),
        "forward_transfer_curve": curve_ft,
        "forward_transfer_note": forward_transfer_note,
        "average_retention_ratio": (
            _safe_mean(np.asarray(list(retention_ratios.values()), dtype=np.float32))
            if retention_ratios
            else None
        ),
        "retention_ratio_per_task": retention_ratios,
        "teacher_normalized_final_average_success": (
            _safe_mean(np.asarray(list(teacher_normalized.values()), dtype=np.float32))
            if teacher_normalized
            else None
        ),
        "teacher_normalized_final_success_per_task": teacher_normalized,
    }


def write_cw_metrics_from_run(
    data_dir: Path,
    ft_reference_eval_path: Path | None = None,
    include_zero_anchor: bool = False,
) -> Path:
    data_dir = Path(data_dir)
    matrix, stage_tasks, task_names, teacher_success_rates, eval_meta = _load_eval_inputs(data_dir)
    _assert_has_student_eval(matrix, data_dir)
    reference_meta = None
    if ft_reference_eval_path is not None:
        reference_path = Path(ft_reference_eval_path).expanduser().absolute()
        if not reference_path.exists():
            raise FileNotFoundError(
                f"Missing external FT reference evaluation: {reference_path}"
            )
        with open(reference_path, "r") as f:
            reference_meta = json.load(f)
    metrics = compute_cw_metrics(
        matrix,
        stage_tasks=stage_tasks,
        task_names=task_names,
        teacher_success_rates=teacher_success_rates,
        eval_meta=eval_meta,
        ft_reference_eval_meta=reference_meta,
        include_zero_anchor=include_zero_anchor,
    )
    if ft_reference_eval_path is not None:
        metrics["ft_reference_eval_path"] = str(
            Path(ft_reference_eval_path).expanduser().absolute()
        )
    _write_heatmap_plot(data_dir, matrix, task_names)
    output_path = data_dir / "summary.json"
    _json_dump(output_path, metrics)
    return output_path


def _last_valid_row(matrix: np.ndarray) -> int:
    for row_idx in range(matrix.shape[0] - 1, -1, -1):
        if np.any(np.isfinite(matrix[row_idx])):
            return row_idx
    raise ValueError("success_matrix has no finite entries.")


def _stage_average(matrix: np.ndarray, row_idx: int, indices: list[int]) -> float:
    if not indices:
        return 0.0
    return _safe_mean(matrix[row_idx, indices])


def compute_continualworld_metrics(
    success_matrix: np.ndarray,
    stage_tasks: dict[int, list[str]],
    task_names: list[str],
    teacher_success_rates: dict[str, float] | None = None,
) -> dict[str, Any]:
    matrix = np.asarray(success_matrix, dtype=np.float32)
    final_idx = _last_valid_row(matrix)
    final_row = np.nan_to_num(matrix[final_idx], nan=0.0)
    task_to_stage = _task_to_stage(stage_tasks)

    learned_values = []
    forgetting_values = []
    forward_values = []
    current_values = []
    normalized_teacher_values = []
    retention_values = []
    for task_idx, task_name in enumerate(task_names):
        learned_stage = int(task_to_stage.get(task_name, 0))
        learned_success = None
        if learned_stage <= 0 or learned_stage - 1 >= matrix.shape[0]:
            continue
        learned_value = matrix[learned_stage - 1, task_idx]
        if np.isfinite(learned_value):
            learned_success = float(learned_value)
            learned_values.append(float(learned_value))
            forgetting_values.append(float(learned_value - final_row[task_idx]))
        if learned_stage > 1:
            previous_value = matrix[learned_stage - 2, task_idx]
            if np.isfinite(previous_value):
                forward_values.append(float(previous_value))
        teacher_score = float((teacher_success_rates or {}).get(task_name, 0.0))
        if teacher_score > 1e-6:
            normalized_teacher_values.append(float(final_row[task_idx]) / teacher_score)
            if learned_success is not None:
                retention_values.append(float(learned_success) / teacher_score)

    for stage_number, tasks in sorted(stage_tasks.items()):
        row_idx = stage_number - 1
        if row_idx < 0 or row_idx >= matrix.shape[0]:
            continue
        indices = [task_names.index(task) for task in tasks if task in task_names]
        if indices:
            current_values.append(_stage_average(matrix, row_idx, indices))

    return {
        "metric_source": "checkpoint_eval_success.npy",
        "benchmark_format": "continualworld.results_processing-compatible columns",
        "forward_transfer_note": (
            "Raw stage-granularity proxy: success on a task immediately before "
            "the stage where that task is trained. ContinualWorld's normalized "
            "single-task-baseline FT needs separate single-task learning curves."
        ),
        "performance": _safe_mean(final_row),
        "forgetting": _safe_mean(np.asarray(forgetting_values, dtype=np.float32)),
        "backward_transfer": -_safe_mean(np.asarray(forgetting_values, dtype=np.float32)),
        "forward_transfer_raw": _safe_mean(np.asarray(forward_values, dtype=np.float32)),
        "forward_transfer": _safe_mean(np.asarray(forward_values, dtype=np.float32)),
        "normalized_forward_transfer": None,
        "retention_ratio": (
            _safe_mean(np.asarray(retention_values, dtype=np.float32))
            if retention_values
            else None
        ),
        "current_task_success": _safe_mean(np.asarray(current_values, dtype=np.float32)),
        "success_after_learning": _safe_mean(np.asarray(learned_values, dtype=np.float32)),
        "teacher_normalized_performance": (
            _safe_mean(np.asarray(normalized_teacher_values, dtype=np.float32))
            if normalized_teacher_values
            else None
        ),
        "final_success_per_task": {
            task_name: float(final_row[task_idx])
            for task_idx, task_name in enumerate(task_names)
        },
        "success_after_learning_per_task": {
            str(row["task"]): row["success_after_learning"]
            for row in _task_metrics_rows(
                matrix,
                stage_tasks=stage_tasks,
                task_names=task_names,
                teacher_success_rates=teacher_success_rates,
            )
        },
        "forgetting_per_task": {
            str(row["task"]): row["forgetting"]
            for row in _task_metrics_rows(
                matrix,
                stage_tasks=stage_tasks,
                task_names=task_names,
                teacher_success_rates=teacher_success_rates,
            )
        },
        "retention_ratio_per_task": {
            str(row["task"]): row["retention_ratio"]
            for row in _task_metrics_rows(
                matrix,
                stage_tasks=stage_tasks,
                task_names=task_names,
                teacher_success_rates=teacher_success_rates,
            )
        },
    }


def _write_continualworld_csv(
    data_dir: Path,
    matrix: np.ndarray,
    stage_tasks: dict[int, list[str]],
    task_names: list[str],
    filename: str = "continualworld_eval.csv",
    delimiter: str = ",",
) -> Path:
    output_path = data_dir / filename
    columns = [
        "x",
        "steps_per_task",
        "train/active_env",
        "cl_method",
        "experiment_id",
    ]
    task_columns = [
        f"test/stochastic/{task_idx}/{task_name}/success"
        for task_idx, task_name in enumerate(task_names)
    ]
    columns.extend(task_columns)
    columns.append("test/stochastic/average_success")

    rows = []
    for stage_number in range(1, matrix.shape[0] + 1):
        row = matrix[stage_number - 1]
        active_tasks = stage_tasks.get(stage_number, [])
        active_indices = [task_names.index(task) for task in active_tasks if task in task_names]
        active_env = active_indices[0] if active_indices else stage_number - 1
        item = {
            "x": stage_number,
            "steps_per_task": 1,
            "train/active_env": active_env,
            "cl_method": data_dir.name,
            "experiment_id": data_dir.name,
            "test/stochastic/average_success": _safe_mean(row),
        }
        for task_idx, task_name in enumerate(task_names):
            value = row[task_idx]
            item[f"test/stochastic/{task_idx}/{task_name}/success"] = (
                "" if not np.isfinite(value) else float(value)
            )
        rows.append(item)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _task_to_stage(stage_tasks: dict[int, list[str]]) -> dict[str, int]:
    return {
        task: stage_number
        for stage_number, tasks in stage_tasks.items()
        for task in tasks
    }


def _task_indices(task_names: list[str], tasks: list[str]) -> list[int]:
    return [task_names.index(task) for task in tasks if task in task_names]


def _stage_metrics_rows(
    matrix: np.ndarray,
    stage_tasks: dict[int, list[str]],
    task_names: list[str],
    teacher_success_rates: dict[str, float] | None,
) -> list[dict[str, float | int | str]]:
    max_stage = min(matrix.shape[0], max(stage_tasks, default=0))
    task_stage = _task_to_stage(stage_tasks)
    rows: list[dict[str, float | int | str]] = []
    for stage_number in range(1, max_stage + 1):
        row = matrix[stage_number - 1]
        current_tasks = list(stage_tasks.get(stage_number, []))
        previous_tasks = [
            task
            for index in range(1, stage_number)
            for task in stage_tasks.get(index, [])
        ]
        trained_tasks = previous_tasks + current_tasks
        future_tasks = [
            task
            for index in range(stage_number + 1, max_stage + 1)
            for task in stage_tasks.get(index, [])
        ]
        current_indices = _task_indices(task_names, current_tasks)
        previous_indices = _task_indices(task_names, previous_tasks)
        trained_indices = _task_indices(task_names, trained_tasks)
        future_indices = _task_indices(task_names, future_tasks)

        current_ratios = []
        for task in current_tasks:
            teacher_score = float((teacher_success_rates or {}).get(task, 0.0))
            if task in task_names and teacher_score > 1e-6:
                current_ratios.append(float(row[task_names.index(task)]) / teacher_score)

        bwt_values = []
        forgetting_values = []
        for task in previous_tasks:
            if task not in task_names:
                continue
            task_idx = task_names.index(task)
            learned_stage = task_stage.get(task, 0)
            if learned_stage <= 0 or learned_stage - 1 >= matrix.shape[0]:
                continue
            learned_value = matrix[learned_stage - 1, task_idx]
            current_value = row[task_idx]
            if np.isfinite(learned_value) and np.isfinite(current_value):
                bwt_values.append(float(current_value - learned_value))
                forgetting_values.append(float(learned_value - current_value))

        rows.append(
            {
                "stage": stage_number,
                "current_tasks": ";".join(current_tasks),
                "trained_task_score": (
                    _safe_mean(row[trained_indices])
                    if trained_indices
                    else _safe_mean(row)
                ),
                "avg_current": (
                    _safe_mean(row[current_indices]) if current_indices else 0.0
                ),
                "avg_previous": (
                    _safe_mean(row[previous_indices]) if previous_indices else 0.0
                ),
                "avg_future": _safe_mean(row[future_indices]) if future_indices else 0.0,
                "avg_ratio": _safe_mean(np.asarray(current_ratios, dtype=np.float32)),
                "retention_ratio": _safe_mean(
                    np.asarray(current_ratios, dtype=np.float32)
                ),
                "forgetting": _safe_mean(np.asarray(forgetting_values, dtype=np.float32)),
                "backward_transfer": _safe_mean(np.asarray(bwt_values, dtype=np.float32)),
                "forward_transfer_raw": (
                    _safe_mean(row[future_indices]) if future_indices else 0.0
                ),
                "total_score": _safe_mean(row),
                "num_finite_tasks": int(np.isfinite(row).sum()),
            }
        )
    return rows


def _task_metrics_rows(
    matrix: np.ndarray,
    stage_tasks: dict[int, list[str]],
    task_names: list[str],
    teacher_success_rates: dict[str, float] | None,
) -> list[dict[str, float | int | str | None]]:
    final_idx = _last_valid_row(matrix)
    final_row = np.nan_to_num(matrix[final_idx], nan=0.0)
    task_stage = _task_to_stage(stage_tasks)
    rows: list[dict[str, float | int | str | None]] = []
    for task_idx, task_name in enumerate(task_names):
        learned_stage = int(task_stage.get(task_name, 0))
        learned_success: float | None = None
        if 1 <= learned_stage <= matrix.shape[0]:
            value = matrix[learned_stage - 1, task_idx]
            if np.isfinite(value):
                learned_success = float(value)
        before_learning_success = 0.0
        if learned_stage > 1 and learned_stage - 2 < matrix.shape[0]:
            value = matrix[learned_stage - 2, task_idx]
            if np.isfinite(value):
                before_learning_success = float(value)
        final_success = float(final_row[task_idx])
        forgetting = (
            float(learned_success - final_success)
            if learned_success is not None
            else None
        )
        teacher_success = float((teacher_success_rates or {}).get(task_name, 0.0))
        retention_ratio = (
            learned_success / teacher_success
            if learned_success is not None and teacher_success > 1e-6
            else None
        )
        rows.append(
            {
                "task_index": task_idx,
                "task": task_name,
                "learned_stage": learned_stage,
                "success_before_learning": before_learning_success,
                "success_after_learning": learned_success,
                "final_success": final_success,
                "forgetting": forgetting,
                "backward_transfer": (
                    None if forgetting is None else float(-forgetting)
                ),
                "forward_transfer_raw": before_learning_success,
                "teacher_success": teacher_success,
                "retention_ratio": retention_ratio,
                "teacher_normalized_final_success": (
                    final_success / teacher_success
                    if teacher_success > 1e-6
                    else None
                ),
            }
        )
    return rows


def _write_rows_csv(
    output_path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> Path:
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def _write_matrix_csv(data_dir: Path, matrix: np.ndarray, task_names: list[str]) -> Path:
    output_path = data_dir / "checkpoint_best_success_matrix.csv"
    rows = []
    for row_idx in range(matrix.shape[0]):
        row = {"stage": row_idx + 1}
        for task_idx, task_name in enumerate(task_names):
            value = matrix[row_idx, task_idx]
            row[task_name] = "" if not np.isfinite(value) else float(value)
        rows.append(row)
    return _write_rows_csv(output_path, rows, ["stage", *task_names])


def _write_heatmap_plot(data_dir: Path, matrix: np.ndarray, task_names: list[str]) -> Path:
    output_path = data_dir / "checkpoint_best_success_heatmap.png"
    fig_width = max(10.0, min(26.0, 0.65 * len(task_names) + 4.0))
    fig_height = max(6.0, min(20.0, 0.45 * matrix.shape[0] + 3.0))
    masked = np.ma.masked_invalid(matrix)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    image = ax.imshow(masked, vmin=0.0, vmax=1.0, cmap="Blues", aspect="auto")
    ax.set_xlabel("Task")
    ax.set_ylabel("Stage")
    ax.set_title("Best Checkpoint Success by Stage and Task")
    ax.set_xticks(np.arange(len(task_names)))
    ax.set_xticklabels(
        task_names,
        rotation=45,
        ha="right",
        fontsize=8,
    )
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.set_yticklabels([str(index + 1) for index in range(matrix.shape[0])], fontsize=8)
    if matrix.size <= 400:
        for row_idx in range(matrix.shape[0]):
            for col_idx in range(matrix.shape[1]):
                value = matrix[row_idx, col_idx]
                if np.isfinite(value):
                    ax.text(
                        col_idx,
                        row_idx,
                        str(int(round(float(value) * 100))),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="#111111",
                    )
    fig.colorbar(image, ax=ax, shrink=0.8, label="success")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def _write_superlongcpd_outputs(
    data_dir: Path,
    matrix: np.ndarray,
    stage_tasks: dict[int, list[str]],
    task_names: list[str],
    teacher_success_rates: dict[str, float] | None,
) -> dict[str, Path]:
    stage_rows = _stage_metrics_rows(
        matrix,
        stage_tasks=stage_tasks,
        task_names=task_names,
        teacher_success_rates=teacher_success_rates,
    )
    task_rows = _task_metrics_rows(
        matrix,
        stage_tasks=stage_tasks,
        task_names=task_names,
        teacher_success_rates=teacher_success_rates,
    )
    final_idx = _last_valid_row(matrix)
    final_row = np.nan_to_num(matrix[final_idx], nan=0.0)
    summary = {
        "run_name": data_dir.name,
        "num_stages": int(matrix.shape[0]),
        "num_tasks": int(matrix.shape[1]),
        "last_evaluated_stage": int(final_idx + 1),
        "final_total_score": _safe_mean(final_row),
        "final_success_std": _safe_std(final_row),
        "average_current_task_score": _safe_mean(
            np.asarray([row["avg_current"] for row in stage_rows], dtype=np.float32)
        ),
        "average_retention_ratio": _safe_mean(
            np.asarray([row["retention_ratio"] for row in stage_rows], dtype=np.float32)
        ),
        "average_forward_transfer_raw": _safe_mean(
            np.asarray(
                [row["forward_transfer_raw"] for row in stage_rows],
                dtype=np.float32,
            )
        ),
        "average_backward_transfer": _safe_mean(
            np.asarray([row["backward_transfer"] for row in stage_rows], dtype=np.float32)
        ),
        "final_success_per_task": {
            task_name: float(final_row[task_idx])
            for task_idx, task_name in enumerate(task_names)
        },
    }
    summary_path = data_dir / "superlongcpd_eval_summary.json"
    stage_path = data_dir / "checkpoint_best_stage_metrics.csv"
    task_path = data_dir / "checkpoint_best_task_metrics.csv"
    matrix_path = _write_matrix_csv(data_dir, matrix, task_names)
    heatmap_path = _write_heatmap_plot(data_dir, matrix, task_names)
    _json_dump(summary_path, summary)
    _write_rows_csv(stage_path, stage_rows)
    _write_rows_csv(task_path, task_rows)

    stage_plot_path = data_dir / "superlongcpd_stage_metrics.png"
    x_values = [int(row["stage"]) for row in stage_rows]
    _save_line_plot(
        stage_plot_path,
        x_values,
        {
            "total_score": [float(row["total_score"]) for row in stage_rows],
            "avg_current": [float(row["avg_current"]) for row in stage_rows],
            "avg_previous": [float(row["avg_previous"]) for row in stage_rows],
        },
        "Success",
        "SuperLongCPD Stage Metrics",
    )
    final_bar_path = data_dir / "superlongcpd_final_success_per_task.png"
    _save_bar_plot(
        final_bar_path,
        labels=task_names,
        values=[float(final_row[idx]) for idx in range(len(task_names))],
        ylabel="Final Success",
        title="Final Success Per Task",
    )
    return {
        "superlongcpd_summary": summary_path,
        "superlongcpd_stage_csv": stage_path,
        "superlongcpd_task_csv": task_path,
        "superlongcpd_matrix_csv": matrix_path,
        "superlongcpd_heatmap": heatmap_path,
        "superlongcpd_stage_plot": stage_plot_path,
        "superlongcpd_final_task_plot": final_bar_path,
    }


def _write_continualworld_task_csv(
    data_dir: Path,
    matrix: np.ndarray,
    stage_tasks: dict[int, list[str]],
    task_names: list[str],
    teacher_success_rates: dict[str, float] | None,
) -> Path:
    rows = _task_metrics_rows(
        matrix,
        stage_tasks=stage_tasks,
        task_names=task_names,
        teacher_success_rates=teacher_success_rates,
    )
    return _write_rows_csv(data_dir / "continualworld_task_metrics.csv", rows)


def _write_continualworld_summary_table(
    data_dir: Path,
    metrics: dict[str, Any],
) -> Path:
    output_path = data_dir / "continualworld_summary_table.csv"
    rows = [
        {
            "cl_method": data_dir.name,
            "performance": metrics["performance"],
            "forgetting": metrics["forgetting"],
            "backward_transfer": metrics["backward_transfer"],
            "forward_transfer": metrics["forward_transfer"],
            "forward_transfer_raw": metrics["forward_transfer_raw"],
            "normalized_forward_transfer": metrics["normalized_forward_transfer"],
            "retention_ratio": metrics["retention_ratio"],
            "current_task_success": metrics["current_task_success"],
            "success_after_learning": metrics["success_after_learning"],
            "teacher_normalized_performance": metrics[
                "teacher_normalized_performance"
            ],
        }
    ]
    return _write_rows_csv(output_path, rows)


def _save_line_plot(
    output_path: Path,
    x_values: list[int],
    series: dict[str, list[float]],
    ylabel: str,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, values in series.items():
        ax.plot(x_values, values, marker="o", linewidth=1.8, label=label)
    ax.set_xlabel("Stage")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title)
    if len(series) > 1:
        ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _save_bar_plot(
    output_path: Path,
    labels: list[str],
    values: list[float],
    ylabel: str,
    title: str,
) -> None:
    width = max(9.0, min(24.0, 0.65 * len(labels) + 4.0))
    fig, ax = plt.subplots(figsize=(width, 5))
    x_values = np.arange(len(labels))
    ax.bar(x_values, values, color="#4C78A8")
    ax.set_xticks(x_values)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def _write_continualworld_plots(
    data_dir: Path,
    matrix: np.ndarray,
    stage_tasks: dict[int, list[str]],
    task_names: list[str],
) -> list[Path]:
    x_values = list(range(1, matrix.shape[0] + 1))
    average_success = [_safe_mean(matrix[row_idx]) for row_idx in range(matrix.shape[0])]
    current_success = []
    future_success = []
    for stage_number in x_values:
        row_idx = stage_number - 1
        current_indices = [
            task_names.index(task)
            for task in stage_tasks.get(stage_number, [])
            if task in task_names
        ]
        future_tasks = [
            task
            for later_stage in range(stage_number + 1, max(stage_tasks, default=0) + 1)
            for task in stage_tasks.get(later_stage, [])
        ]
        future_indices = [
            task_names.index(task)
            for task in future_tasks
            if task in task_names
        ]
        current_success.append(_stage_average(matrix, row_idx, current_indices))
        future_success.append(_stage_average(matrix, row_idx, future_indices))

    outputs = []
    average_path = data_dir / "continualworld_average_performance.png"
    _save_line_plot(
        average_path,
        x_values,
        {"average_success": average_success},
        "Average Success",
        "ContinualWorld-style Average Performance",
    )
    outputs.append(average_path)

    current_path = data_dir / "continualworld_current_success.png"
    _save_line_plot(
        current_path,
        x_values,
        {"current_task_success": current_success},
        "Current Task Success",
        "ContinualWorld-style Current Task Success",
    )
    outputs.append(current_path)

    forward_path = data_dir / "continualworld_forward_transfer.png"
    _save_line_plot(
        forward_path,
        x_values,
        {"future_task_success": future_success},
        "Future Task Success",
        "ContinualWorld-style Forward Transfer Proxy",
    )
    outputs.append(forward_path)

    individual_path = data_dir / "continualworld_individual_success.png"
    individual_series = {
        task_name: [
            0.0 if not np.isfinite(matrix[row_idx, task_idx]) else float(matrix[row_idx, task_idx])
            for row_idx in range(matrix.shape[0])
        ]
        for task_idx, task_name in enumerate(task_names)
    }
    _save_line_plot(
        individual_path,
        x_values,
        individual_series,
        "Task Success",
        "ContinualWorld-style Individual Task Success",
    )
    outputs.append(individual_path)

    task_rows = _task_metrics_rows(matrix, stage_tasks, task_names, teacher_success_rates=None)
    forgetting_path = data_dir / "continualworld_forgetting_per_task.png"
    _save_bar_plot(
        forgetting_path,
        labels=[str(row["task"]) for row in task_rows],
        values=[
            0.0 if row["forgetting"] is None else float(row["forgetting"])
            for row in task_rows
        ],
        ylabel="Forgetting",
        title="ContinualWorld-style Forgetting Per Task",
    )
    outputs.append(forgetting_path)
    return outputs


def write_continualworld_outputs_from_run(
    data_dir: Path,
    matrix: np.ndarray | None = None,
    stage_tasks: dict[int, list[str]] | None = None,
    task_names: list[str] | None = None,
    teacher_success_rates: dict[str, float] | None = None,
) -> dict[str, Path]:
    data_dir = Path(data_dir)
    if matrix is None or stage_tasks is None or task_names is None:
        matrix, stage_tasks, task_names, teacher_success_rates, _ = _load_eval_inputs(
            data_dir
        )
    teacher_success_rates = _load_teacher_success_rates(data_dir, teacher_success_rates)
    _assert_has_student_eval(matrix, data_dir)

    metrics = compute_continualworld_metrics(
        matrix,
        stage_tasks=stage_tasks,
        task_names=task_names,
        teacher_success_rates=teacher_success_rates,
    )
    metrics_path = data_dir / "continualworld_metrics.json"
    _json_dump(metrics_path, metrics)

    csv_path = _write_continualworld_csv(
        data_dir,
        matrix=matrix,
        stage_tasks=stage_tasks,
        task_names=task_names,
    )
    progress_path = _write_continualworld_csv(
        data_dir,
        matrix=matrix,
        stage_tasks=stage_tasks,
        task_names=task_names,
        filename="continualworld_progress.tsv",
        delimiter="\t",
    )
    task_csv_path = _write_continualworld_task_csv(
        data_dir,
        matrix=matrix,
        stage_tasks=stage_tasks,
        task_names=task_names,
        teacher_success_rates=teacher_success_rates,
    )
    summary_table_path = _write_continualworld_summary_table(data_dir, metrics)
    plot_paths = _write_continualworld_plots(
        data_dir,
        matrix=matrix,
        stage_tasks=stage_tasks,
        task_names=task_names,
    )
    return {
        "metrics": metrics_path,
        "csv": csv_path,
        "progress_tsv": progress_path,
        "summary_table": summary_table_path,
        "task_metrics": task_csv_path,
        **{f"plot_{index}": path for index, path in enumerate(plot_paths, start=1)},
    }


def write_all_cw_v1_outputs_from_run(
    data_dir: Path,
    matrix: np.ndarray | None = None,
    stage_tasks: dict[int, list[str]] | None = None,
    task_names: list[str] | None = None,
    teacher_success_rates: dict[str, float] | None = None,
) -> dict[str, Path]:
    data_dir = Path(data_dir)
    eval_meta = None
    if matrix is None or stage_tasks is None or task_names is None:
        matrix, stage_tasks, task_names, teacher_success_rates, eval_meta = _load_eval_inputs(
            data_dir
        )
    teacher_success_rates = _load_teacher_success_rates(data_dir, teacher_success_rates)
    _assert_has_student_eval(matrix, data_dir)

    cw_metrics = compute_cw_metrics(
        matrix,
        stage_tasks=stage_tasks,
        task_names=task_names,
        teacher_success_rates=teacher_success_rates,
        eval_meta=eval_meta,
    )
    cw_metrics_path = data_dir / "cw_metrics.json"
    _json_dump(cw_metrics_path, cw_metrics)

    outputs = {"cw_metrics": cw_metrics_path}
    outputs.update(
        _write_superlongcpd_outputs(
            data_dir,
            matrix=matrix,
            stage_tasks=stage_tasks,
            task_names=task_names,
            teacher_success_rates=teacher_success_rates,
        )
    )
    outputs.update(
        {
            f"continualworld_{key}": value
            for key, value in write_continualworld_outputs_from_run(
                data_dir,
                matrix=matrix,
                stage_tasks=stage_tasks,
                task_names=task_names,
                teacher_success_rates=teacher_success_rates,
            ).items()
        }
    )
    manifest_path = data_dir / "cw_v1_metrics_manifest.json"
    _json_dump(
        manifest_path,
        {
            "run_name": data_dir.name,
            "outputs": {key: str(value) for key, value in sorted(outputs.items())},
        },
    )
    outputs["manifest"] = manifest_path
    return outputs
