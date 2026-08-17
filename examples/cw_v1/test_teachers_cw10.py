from __future__ import annotations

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

from metaworld_algorithms.cw_v1.tasks import CW10_V1
from metaworld_algorithms.envs.metaworld import MetaworldConfig
from metaworld_algorithms.rl.algorithms import get_algorithm_for_config
from examples.cw_v1.train_ppo_teachers_cw10 import (
    DEFAULT_BASELINE_TYPE,
    DEFAULT_GSDE_NOISE_STD,
    _metadata_path,
    _teacher_config,
)


@dataclass(frozen=True)
class Args:
    seed: int = 42
    teacher_dir: Path = Path("./run_results/cw_v1_gsde_ppo_teachers")
    output_path: Path = Path("./run_results/cw_v1_teacher_eval.json")
    num_episodes: int = 20
    observation_dim: int = 12
    reward_func_version: str = "v1"
    eval_num_envs: int = 4
    eval_task_variant_strategy: str = "cycle"
    teacher_algorithm: Literal["auto", "ppo", "gsde_ppo"] = "auto"
    baseline_type: Literal["mlp", "linear"] = DEFAULT_BASELINE_TYPE
    gsde_noise_std: float = DEFAULT_GSDE_NOISE_STD


def _load_metadata(teacher_dir: Path, task_name: str) -> dict:
    path = _metadata_path(teacher_dir, task_name)
    if not path.exists():
        return {}
    with open(path, "r") as f:
        return json.load(f)


def _teacher_config_for_task(args: Args, task_name: str):
    metadata = _load_metadata(args.teacher_dir, task_name)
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
    checkpointer = PyTreeCheckpointer()
    results = {}

    for task_idx, task_name in enumerate(CW10_V1):
        print(f"[CW-v1 Teacher Test] {task_idx + 1}/{len(CW10_V1)} {task_name}")
        teacher_config = _teacher_config_for_task(args, task_name)
        algorithm_cls = get_algorithm_for_config(teacher_config)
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
        params_path = args.teacher_dir / task_name
        params = checkpointer.restore(params_path)
        teacher = teacher.replace(policy=teacher.policy.replace(params=params))
        print(f"[CW-v1 Teacher Test] loaded teacher from {params_path}")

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
            "mean_success": float(mean_success),
            "mean_return": float(mean_return),
            "per_task_success": {
                key: float(value)
                for key, value in per_task.items()
            },
        }
        print(
            f"\033[92m[CW-v1 Teacher Test] {task_name}: "
            f"success={float(mean_success):.4f}, return={float(mean_return):.2f}\033[0m"
        )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"[CW-v1 Teacher Test] wrote {args.output_path}")


if __name__ == "__main__":
    main()
