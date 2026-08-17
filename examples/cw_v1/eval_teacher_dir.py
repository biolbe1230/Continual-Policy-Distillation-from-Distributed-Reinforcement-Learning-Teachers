from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SUPERLONGCPD_DIR = Path(
    os.environ.get("SUPERLONGCPD_DIR", "/export/pgs/heqijun/SuperLongCPD")
)
if str(SUPERLONGCPD_DIR) not in sys.path:
    sys.path.insert(0, str(SUPERLONGCPD_DIR))

import tyro
from gymnasium.vector.vector_env import AutoresetMode
from orbax.checkpoint import PyTreeCheckpointer

from examples.cw_v1.train_ppo_teachers_cw10 import (
    DEFAULT_BASELINE_TYPE,
    DEFAULT_GSDE_NOISE_STD,
    _teacher_config,
)
from metaworld_algorithms.cw_v1.tasks import CW10_V1
from metaworld_algorithms.envs.metaworld import MetaworldConfig
from metaworld_algorithms.rl.algorithms import get_algorithm_for_config


@dataclass(frozen=True)
class Args:
    teacher_dir: Path = Path("./run_results/cw_v1_gsde_ppo_teachers")
    output_path: Path | None = None
    csv_output_path: Path | None = None
    tasks: str = ""
    seed: int = 42
    num_episodes: int = 20
    observation_dim: int = 12
    reward_func_version: str = "v1"
    eval_num_envs: int = 4
    eval_task_variant_strategy: str = "cycle"
    teacher_algorithm: Literal["auto", "ppo", "gsde_ppo"] = "auto"
    baseline_type: Literal["mlp", "linear"] = DEFAULT_BASELINE_TYPE
    gsde_noise_std: float = DEFAULT_GSDE_NOISE_STD
    fail_on_metadata_task_mismatch: bool = True


def _discover_tasks(teacher_dir: Path, tasks_arg: str) -> list[str]:
    if tasks_arg.strip():
        return [task.strip() for task in tasks_arg.split(",") if task.strip()]

    dirs = [path.name for path in teacher_dir.iterdir() if path.is_dir()]
    cw_order = [task for task in CW10_V1 if task in dirs]
    extra = sorted(task for task in dirs if task not in set(CW10_V1))
    return cw_order + extra


def _metadata_path(teacher_dir: Path, task_name: str) -> Path:
    return teacher_dir / f"{task_name}.cw_v1_teacher_export.json"


def _load_export_metadata(teacher_dir: Path, task_name: str) -> dict:
    path = _metadata_path(teacher_dir, task_name)
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def _write_csv(output_path: Path, results: dict[str, dict]) -> None:
    fieldnames = [
        "task",
        "teacher_path",
        "mean_success",
        "mean_return",
        "source",
        "export_kind",
        "training_best_success",
        "export_eval_success",
    ]
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for task_name, result in results.items():
            metadata = result.get("export_metadata", {})
            writer.writerow(
                {
                    "task": task_name,
                    "teacher_path": result["teacher_path"],
                    "mean_success": result["mean_success"],
                    "mean_return": result["mean_return"],
                    "source": metadata.get("source"),
                    "export_kind": metadata.get("export_kind"),
                    "training_best_success": metadata.get("training_best_success"),
                    "export_eval_success": metadata.get("export_eval_success"),
                }
            )


def _teacher_config_for_task(args: Args, metadata: dict):
    algorithm = metadata.get("algorithm")
    if args.teacher_algorithm != "auto":
        algorithm = args.teacher_algorithm
    if algorithm is None:
        algorithm = "ppo"
    return _teacher_config(
        algorithm=algorithm,
        learning_rate=float(metadata.get("learning_rate", 3e-4)),
        entropy_coefficient=float(metadata.get("entropy_coefficient", 0.005)),
        baseline_type=metadata.get("baseline_type", args.baseline_type),
        gsde_noise_std=float(metadata.get("gsde_noise_std", args.gsde_noise_std)),
    )


def main() -> None:
    args = tyro.cli(Args)
    teacher_dir = args.teacher_dir
    if not teacher_dir.exists():
        raise FileNotFoundError(f"teacher_dir does not exist: {teacher_dir}")

    task_names = _discover_tasks(teacher_dir, args.tasks)
    if not task_names:
        raise ValueError(f"No teacher task directories found under {teacher_dir}")

    checkpointer = PyTreeCheckpointer()
    results: dict[str, dict] = {}

    print(
        f"[CW-v1 TeacherDir Eval] teacher_dir={teacher_dir}, "
        f"tasks={len(task_names)}, episodes={args.num_episodes}"
    )
    for task_idx, task_name in enumerate(task_names):
        params_path = teacher_dir / task_name
        if not params_path.exists() or not params_path.is_dir():
            raise FileNotFoundError(
                f"Missing teacher checkpoint directory for {task_name}: {params_path}"
            )

        metadata = _load_export_metadata(teacher_dir, task_name)
        metadata_task = metadata.get("task")
        if metadata_task is not None and metadata_task != task_name:
            message = (
                f"Teacher metadata task mismatch for {params_path}: "
                f"folder task={task_name}, metadata task={metadata_task}"
            )
            if args.fail_on_metadata_task_mismatch:
                raise ValueError(message)
            print(f"[CW-v1 TeacherDir Eval] WARNING: {message}")

        teacher_config = _teacher_config_for_task(args, metadata)
        algorithm_cls = get_algorithm_for_config(teacher_config)
        print(
            f"[CW-v1 TeacherDir Eval] {task_idx + 1}/{len(task_names)} "
            f"task={task_name}, checkpoint={params_path}"
        )
        env_config = MetaworldConfig(
            env_id="MT1",
            env_name=task_name,
            reward_func_version=args.reward_func_version,
            observation_dim=args.observation_dim,
            task_variant_seed=None,
            task_variant_strategy=args.eval_task_variant_strategy,
            num_envs=args.eval_num_envs,
            vector_strategy="sync",
            max_episode_steps=200,
            terminate_on_success=True,
            use_one_hot=False,
        )
        teacher = algorithm_cls.initialize(
            teacher_config,
            env_config,
            seed=args.seed + task_idx,
        )
        params = checkpointer.restore(params_path.absolute())
        teacher = teacher.replace(policy=teacher.policy.replace(params=params))

        env = env_config.spawn(seed=args.seed + 10_000 + task_idx)
        if env.autoreset_mode != AutoresetMode.SAME_STEP:
            env.autoreset_mode = AutoresetMode.SAME_STEP
        try:
            mean_success, mean_return, per_task = env_config.evaluate(
                env,
                teacher,
                num_episodes=args.num_episodes,
            )
        finally:
            env.close()

        results[task_name] = {
            "task": task_name,
            "teacher_path": str(params_path),
            "mean_success": float(mean_success),
            "mean_return": float(mean_return),
            "per_task_success": {
                key: float(value)
                for key, value in per_task.items()
            },
            "export_metadata": metadata,
        }
        print(
            f"\033[92m[CW-v1 TeacherDir Eval] {task_name}: "
            f"success={float(mean_success):.4f}, "
            f"return={float(mean_return):.2f}\033[0m"
        )

    output_path = args.output_path or (teacher_dir / "teacher_dir_eval.json")
    csv_output_path = args.csv_output_path or output_path.with_suffix(".csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)
    _write_csv(csv_output_path, results)
    print(f"[CW-v1 TeacherDir Eval] wrote JSON: {output_path}")
    print(f"[CW-v1 TeacherDir Eval] wrote CSV:  {csv_output_path}")


if __name__ == "__main__":
    main()
