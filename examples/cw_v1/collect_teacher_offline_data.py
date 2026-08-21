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

import jax
import numpy as np
import tyro
from gymnasium.vector.vector_env import AutoresetMode
from orbax.checkpoint import PyTreeCheckpointer

from examples.cw_v1.eval_teacher_dir import (
    _load_export_metadata,
    _teacher_config_for_task,
)
from examples.cw_v1.train_ppo_teachers_cw10 import (
    DEFAULT_BASELINE_TYPE,
    DEFAULT_GSDE_NOISE_STD,
)
from metaworld_algorithms.cw_v1.tasks import CW10_V1
from metaworld_algorithms.envs.metaworld import MetaworldConfig
from metaworld_algorithms.rl.algorithms import get_algorithm_for_config


@dataclass(frozen=True)
class Args:
    teacher_dir: Path = Path("./run_results/cw_v1_gsde_ppo_teachers")
    output_dir: Path = Path("./run_results/cw_v1_offline_data")
    tasks: str = ""
    seed: int = 42
    num_steps: int = 200 * 200
    max_episode_steps: int = 200
    max_episode_attempts: int = 0
    max_collect_devices: int = 4
    collect_workers_per_device: int = 16
    observation_dim: int = 12
    reward_func_version: str = "v1"
    collect_task_variant_strategy: str = "random"
    teacher_algorithm: Literal["auto", "ppo", "gsde_ppo"] = "auto"
    baseline_type: Literal["mlp", "linear"] = DEFAULT_BASELINE_TYPE
    gsde_noise_std: float = DEFAULT_GSDE_NOISE_STD
    skip_existing: bool = True


def _parse_tasks(tasks: str) -> list[str]:
    if tasks.strip():
        return [task.strip() for task in tasks.split(",") if task.strip()]
    return list(CW10_V1)


def _task_index(task_name: str) -> int:
    return CW10_V1.index(task_name) if task_name in CW10_V1 else 0


def _make_env_config(args: Args, task_name: str, num_envs: int) -> MetaworldConfig:
    return MetaworldConfig(
        env_id="MT1",
        env_name=task_name,
        reward_func_version=args.reward_func_version,
        observation_dim=args.observation_dim,
        task_variant_seed=None,
        task_variant_strategy=args.collect_task_variant_strategy,
        num_envs=num_envs,
        vector_strategy="sync",
        max_episode_steps=args.max_episode_steps,
        terminate_on_success=False,
        use_one_hot=False,
    )


def _rollout_arrays_to_episode_dataset(
    stacked: dict[str, np.ndarray],
    *,
    episode_length: int,
    target_num_episodes: int,
) -> dict[str, np.ndarray]:
    observations = stacked["observations"]
    num_steps, num_envs = observations.shape[:2]
    complete_chunks = num_steps // episode_length
    if complete_chunks <= 0:
        raise ValueError(
            f"Collected {num_steps} steps, fewer than one episode of {episode_length}."
        )
    episode_count = min(complete_chunks * num_envs, target_num_episodes)
    final_data = {}
    for key, value in stacked.items():
        array = np.asarray(value)
        if array.ndim == 1:
            array = array[:, None]
        trimmed = array[: complete_chunks * episode_length]
        episodes = trimmed.reshape(
            complete_chunks,
            episode_length,
            num_envs,
            *trimmed.shape[2:],
        )
        episodes = np.swapaxes(episodes, 1, 2)
        episodes = episodes.reshape(
            complete_chunks * num_envs,
            episode_length,
            *trimmed.shape[2:],
        )
        final_data[key] = np.asarray(episodes[:episode_count])
    return final_data


def _vector_success(info: dict, num_envs: int) -> np.ndarray:
    """Extract per-environment success flags from Gymnasium vector info."""
    success = np.zeros((num_envs,), dtype=np.bool_)
    if not isinstance(info, dict):
        return success

    for info_dict in (info, info.get("final_info")):
        if not isinstance(info_dict, dict) or "success" not in info_dict:
            continue
        values = np.asarray(info_dict["success"], dtype=np.bool_)
        if values.ndim == 0:
            values = np.full((num_envs,), bool(values), dtype=np.bool_)
        success |= values.reshape(-1)[:num_envs]
    return success


def _chunk_to_episode_dataset(
    chunk: dict[str, list[np.ndarray]],
    success_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Convert one time-major vector rollout into [episode, step, ...]."""
    arrays = {}
    for key, values in chunk.items():
        array = np.asarray(values)
        array = np.swapaxes(array, 0, 1)
        arrays[key] = array[success_mask]
    return arrays


def _collect_task(args: Args, task_name: str) -> dict:
    task_idx = _task_index(task_name)
    teacher_path = args.teacher_dir.expanduser().resolve() / task_name
    if not teacher_path.exists():
        raise FileNotFoundError(f"Missing teacher checkpoint for {task_name}: {teacher_path}")

    num_devices = max(1, min(jax.local_device_count(), int(args.max_collect_devices)))
    num_envs = num_devices * max(1, int(args.collect_workers_per_device))
    target_episodes = max(1, int(np.ceil(args.num_steps / args.max_episode_steps)))
    max_attempt_episodes = int(args.max_episode_attempts)
    if max_attempt_episodes <= 0:
        max_attempt_episodes = target_episodes + 200
    max_attempt_episodes = max(target_episodes, max_attempt_episodes)
    episodes_per_batch = max(1, int(np.ceil(max_attempt_episodes / num_envs)))

    metadata = _load_export_metadata(args.teacher_dir, task_name)
    teacher_config = _teacher_config_for_task(args, metadata)
    env_config = _make_env_config(args, task_name, num_envs)
    algorithm_cls = get_algorithm_for_config(teacher_config)
    teacher = algorithm_cls.initialize(
        teacher_config,
        env_config,
        seed=args.seed + task_idx,
    )
    params = PyTreeCheckpointer().restore(teacher_path.absolute())
    teacher = teacher.replace(policy=teacher.policy.replace(params=params))

    env = env_config.spawn(seed=args.seed + task_idx)
    if env.autoreset_mode != AutoresetMode.SAME_STEP:
        env.autoreset_mode = AutoresetMode.SAME_STEP

    data_keys = (
        "observations",
        "action_means",
        "action_stds",
        "rewards",
        "dones",
        "timesteps",
        "task_id",
    )
    successful_chunks: list[dict[str, np.ndarray]] = []
    successful_episodes = 0
    attempted_episodes = 0
    vector_attempted_episodes = 0
    obs, _ = env.reset()
    obs = np.asarray(obs, dtype=np.float32)
    current = teacher
    try:
        for _ in range(episodes_per_batch):
            chunk: dict[str, list[np.ndarray]] = {
                key: [] for key in data_keys
            }
            success_mask = np.zeros((num_envs,), dtype=np.bool_)
            timestep = np.zeros((num_envs,), dtype=np.int32)
            for _ in range(args.max_episode_steps):
                key, action_key = jax.random.split(current.key)
                action_dist = current.policy.apply_fn(current.policy.params, obs)
                action = jax.device_get(action_dist.sample(seed=action_key))
                action_mean, action_std = jax.device_get(
                    (action_dist.mode(), action_dist.stddev())
                )
                current = current.replace(key=key)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = np.logical_or(terminated, truncated)
                success_mask |= _vector_success(info, num_envs)

                chunk["observations"].append(obs.astype(np.float32))
                chunk["action_means"].append(np.asarray(action_mean, dtype=np.float32))
                chunk["action_stds"].append(np.asarray(action_std, dtype=np.float32))
                chunk["rewards"].append(np.asarray(reward, dtype=np.float32))
                chunk["dones"].append(np.asarray(done, dtype=np.bool_))
                chunk["timesteps"].append(timestep.copy())
                chunk["task_id"].append(np.full((num_envs,), task_idx, dtype=np.int32))

                obs = np.asarray(next_obs, dtype=np.float32)
                timestep = np.where(done, 0, timestep + 1)
            valid_count = min(num_envs, max_attempt_episodes - attempted_episodes)
            success_mask &= np.arange(num_envs) < valid_count
            successful_chunk = _chunk_to_episode_dataset(chunk, success_mask)
            successful_chunks.append(successful_chunk)
            successful_episodes += int(success_mask.sum())
            attempted_episodes += valid_count
            vector_attempted_episodes += num_envs
            print(
                f"[CW-v1 JAX Offline] {task_name}: "
                f"successful={successful_episodes}, "
                f"attempted={attempted_episodes}"
            )
            if successful_episodes >= target_episodes or attempted_episodes >= max_attempt_episodes:
                break
    finally:
        env.close()

    saved_episodes = min(successful_episodes, target_episodes)
    dataset = {
        key: np.concatenate([chunk[key] for chunk in successful_chunks], axis=0)[
            :saved_episodes
        ]
        for key in data_keys
    }
    output_path = args.output_dir.expanduser().resolve() / f"{task_name}.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **dataset)
    summary = {
        "task": task_name,
        "source": "metaworld_algorithms",
        "teacher_path": str(teacher_path),
        "output_path": str(output_path),
        "num_steps": int(args.num_steps),
        "target_num_episodes": int(target_episodes),
        "max_episode_attempts": int(max_attempt_episodes),
        "successful_episodes_collected": int(successful_episodes),
        "successful_episodes": int(saved_episodes),
        "attempted_episodes": int(attempted_episodes),
        "collection_env_steps": int(
            vector_attempted_episodes * args.max_episode_steps
        ),
        "all_saved_episodes_successful": True,
        "num_envs": int(num_envs),
        "observation_shape": list(dataset["observations"].shape),
        "action_shape": list(dataset["action_means"].shape),
        "teacher_metadata": metadata,
    }
    with open(output_path.with_suffix(".json"), "w") as f:
        json.dump(summary, f, indent=4)
    print(
        f"[CW-v1 JAX Offline] {task_name}: "
        f"obs={dataset['observations'].shape}, actions={dataset['action_means'].shape}, "
        f"wrote={output_path}"
    )
    return summary


def main() -> None:
    args = tyro.cli(Args)
    tasks = _parse_tasks(args.tasks)
    summaries = {}
    for task_name in tasks:
        output_path = args.output_dir.expanduser().resolve() / f"{task_name}.npz"
        if args.skip_existing and output_path.exists():
            metadata_path = output_path.with_suffix(".json")
            existing_metadata = {}
            if metadata_path.exists():
                try:
                    with open(metadata_path, "r") as f:
                        existing_metadata = json.load(f)
                except (OSError, json.JSONDecodeError):
                    existing_metadata = {}
            if (
                existing_metadata.get("all_saved_episodes_successful") is True
                and int(existing_metadata.get("successful_episodes", 0)) >= int(
                    np.ceil(args.num_steps / args.max_episode_steps)
                )
            ):
                print(f"[CW-v1 JAX Offline] skip existing {task_name}: {output_path}")
                summaries[task_name] = existing_metadata
                continue
            print(
                f"[CW-v1 JAX Offline] existing {task_name} is not marked "
                "success-only; recollecting"
            )
        summaries[task_name] = _collect_task(args, task_name)

    manifest_path = args.output_dir.expanduser().resolve() / "cw_v1_jax_offline_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(
            {
                "summaries": {
                    task: {
                        "num_episodes": int(summary.get("successful_episodes", 0)),
                        "num_env_steps": int(summary.get("collection_env_steps", 0)),
                    }
                    for task, summary in summaries.items()
                }
            },
            f,
            indent=4,
        )
    print(f"[CW-v1 JAX Offline] wrote manifest {manifest_path}")


if __name__ == "__main__":
    main()
