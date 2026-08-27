from __future__ import annotations

import json
import os
import pathlib
import time
from collections.abc import Mapping
from dataclasses import dataclass

import jax
import numpy as np
from jaxtyping import Array

from metaworld_algorithms.rl.algorithms import get_algorithm_for_config
from metaworld_algorithms.train_student import Worker, WorkerStatus


@dataclass
class OfflineDataRunMixin:
    """Load pre-collected CW-v1 distillation data instead of restoring teachers."""

    teacher_source: str = "continual_world_sac"
    offline_data_dir: pathlib.Path | None = None
    offline_data_required: bool = True
    teacher_success_path: pathlib.Path | None = None
    offline_drop_extra_one_hot: bool = True

    def _uses_external_offline_data(self) -> bool:
        return str(self.teacher_source).lower() in {
            "continual_world_sac",
            "offline",
            "npz",
        }

    def _get_offline_data_dir(self) -> pathlib.Path:
        if self.offline_data_dir is None:
            return self._get_data_dir() / "cw_v1_offline_data"
        return pathlib.Path(self.offline_data_dir).expanduser().absolute()

    def _get_offline_data_file(self, task_name: str) -> pathlib.Path:
        source_task_name = self._resolve_env_task_name(task_name)
        offline_dir = self._get_offline_data_dir()
        candidates = [
            offline_dir / source_task_name / "offline_data.npz",
            offline_dir / source_task_name / f"{source_task_name}.npz",
            offline_dir / f"{source_task_name}.npz",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return candidates[0]

    def _init_workers(self, sample_env: list[str]) -> list[Worker]:
        if not self._uses_external_offline_data():
            return super()._init_workers(sample_env)  # type: ignore[misc]

        workers = []
        for worker_id, task_name in enumerate(sample_env):
            teacher_config = self._get_teacher_config(task_name)
            algorithm_cls = get_algorithm_for_config(teacher_config)
            worker_env = self._make_single_task_env_config(
                task_name,
                terminate_on_success=True,
            )
            worker_algorithm = algorithm_cls.initialize(
                teacher_config,
                worker_env,
                seed=self.seed + worker_id,
            )
            workers.append(
                Worker(
                    worker_id=worker_id,
                    algorithm=worker_algorithm,
                    task_id=task_name,
                    env_config=self.env,
                    status=WorkerStatus.IDLE,
                )
            )
        print(
            "[CW-v1 Offline] initialized lightweight worker shells; "
            "distillation data will be read from npz files."
        )
        return workers

    def _load_offline_task_dataset(
        self,
        task_name: str,
        worker_id: int,
    ) -> dict[str, Array]:
        path = self._get_offline_data_file(task_name)
        if not path.exists():
            if self.offline_data_required:
                raise FileNotFoundError(
                    f"Missing offline distillation data for {task_name}: {path}"
                )
            return None  # type: ignore[return-value]
        with np.load(path) as data:
            dataset = {key: np.asarray(data[key]) for key in data.files}

        if "observations" not in dataset or "action_means" not in dataset:
            raise KeyError(
                f"Offline dataset {path} must contain observations and action_means."
            )
        if "action_stds" not in dataset:
            dataset["action_stds"] = np.ones_like(dataset["action_means"], dtype=np.float32)

        observations = np.asarray(dataset["observations"], dtype=np.float32)
        expected_obs_dim = int(self.env.observation_space.shape[-1])
        actual_obs_dim = int(observations.shape[-1])
        if (
            self.offline_drop_extra_one_hot
            and actual_obs_dim == expected_obs_dim + 1
        ):
            observations = observations[..., :expected_obs_dim]
            actual_obs_dim = expected_obs_dim
        if actual_obs_dim != expected_obs_dim:
            raise ValueError(
                f"Offline observations for {task_name} have dim {actual_obs_dim}, "
                f"expected {expected_obs_dim}. File: {path}"
            )
        dataset["observations"] = observations.astype(np.float32)

        sample_prefix = dataset["observations"].shape[:-1]
        action_shape = np.asarray(dataset["action_means"]).shape
        if action_shape[: len(sample_prefix)] != sample_prefix:
            raise ValueError(
                f"Offline action_means shape {action_shape} is incompatible with "
                f"observations shape {dataset['observations'].shape} for {task_name}."
            )

        defaults = {
            "rewards": np.zeros(sample_prefix, dtype=np.float32),
            "dones": np.zeros(sample_prefix, dtype=np.bool_),
            "timesteps": np.broadcast_to(
                np.arange(sample_prefix[-1], dtype=np.int32),
                sample_prefix,
            ).copy() if len(sample_prefix) >= 2 else np.arange(sample_prefix[0], dtype=np.int32),
        }
        for key, value in defaults.items():
            if key not in dataset:
                dataset[key] = value
        dataset["task_id"] = np.full(sample_prefix, int(worker_id), dtype=np.int32)
        dataset["replay_task_id"] = np.full(
            (int(dataset["observations"].shape[0]),),
            int(worker_id),
            dtype=np.int32,
        )
        return {
            key: np.asarray(value)
            for key, value in dataset.items()
        }

    def _collect_workers_data(
        self,
        workers: list[Worker],
        env_names: list[str],
    ) -> tuple[dict[str, Array], dict[str, dict[str, Array]]]:
        if not self._uses_external_offline_data():
            return super()._collect_workers_data(workers, env_names)  # type: ignore[misc]

        del env_names
        accumulated_dataset = None
        replay_buffer = {}
        for worker in workers:
            task_name = worker.task_id
            dataset = self._load_offline_task_dataset(task_name, worker.worker_id)
            print(
                f"[CW-v1 Offline] loaded {task_name}: "
                f"observations={dataset['observations'].shape}, "
                f"actions={dataset['action_means'].shape}"
            )
            if accumulated_dataset is None:
                accumulated_dataset = dataset
            else:
                accumulated_dataset = {
                    key: np.concatenate([accumulated_dataset[key], dataset[key]], axis=0)
                    for key in accumulated_dataset
                    if key in dataset
                }
            if self.use_replay:
                replay_buffer[task_name] = self._build_replay_dataset(
                    dataset,
                    replay_ratio=self.replay_ratio,
                    seed=self.seed + worker.worker_id,
                )
        if accumulated_dataset is None:
            raise RuntimeError("No CW-v1 offline datasets were loaded.")
        return accumulated_dataset, replay_buffer

    @staticmethod
    def _teacher_success_rates_from_payload(
        payload: Mapping,
        task_names: list[str],
        task_instance_to_env_name: Mapping[str, str] | None = None,
    ) -> dict[str, float]:
        results = payload.get("results", payload)
        task_instance_to_env_name = task_instance_to_env_name or {}
        rates = {}
        for task_name in task_names:
            source_task_name = str(task_instance_to_env_name.get(task_name, task_name))
            item = (
                results.get(source_task_name)
                if isinstance(results, Mapping)
                else None
            )
            if isinstance(item, Mapping):
                if "mean_success" in item:
                    rates[task_name] = float(item["mean_success"])
            elif item is not None:
                rates[task_name] = float(item)
        return rates

    def _external_teacher_success_path(self) -> pathlib.Path:
        if self.teacher_success_path is not None:
            return pathlib.Path(self.teacher_success_path).expanduser().absolute()
        path = self._get_data_dir() / "teacher_eval_meta.json"
        if path.exists():
            return path
        return self._get_data_dir() / "cw_v1_teacher_eval.json"

    def _evaluate_or_load_teacher_success_rates(
        self,
        task_names: list[str],
        num_episodes: int,
        stage_tasks: dict[int, list[str]],
        eval_meta_path: pathlib.Path,
    ) -> tuple[dict[str, float], dict]:
        if not self._uses_external_offline_data():
            return super()._evaluate_or_load_teacher_success_rates(  # type: ignore[misc]
                task_names,
                num_episodes,
                stage_tasks,
                eval_meta_path,
            )

        eval_meta = {}
        if eval_meta_path.exists():
            try:
                with open(eval_meta_path, "r") as f:
                    eval_meta = json.load(f)
            except json.JSONDecodeError:
                eval_meta = {}
        cached_rates = eval_meta.get("teacher_success_rates", {})
        if (
            eval_meta.get("tasks") == task_names
            and all(task in cached_rates for task in task_names)
        ):
            print(f"[CW-v1 Offline] reused teacher success from {eval_meta_path}")
            return {task: float(cached_rates[task]) for task in task_names}, eval_meta

        source_path = self._external_teacher_success_path()
        if not source_path.exists():
            raise FileNotFoundError(
                "Missing ContinualWorld SAC teacher success file. Run "
                "test_cw_v1_sac_teachers.py first or let the bash wrapper do it. "
                f"Expected: {source_path}"
            )
        with open(source_path, "r") as f:
            payload = json.load(f)
        teacher_success_rates = self._teacher_success_rates_from_payload(
            payload,
            task_names,
            self.task_instance_to_env_name,
        )
        missing = [task for task in task_names if task not in teacher_success_rates]
        if missing:
            raise KeyError(
                f"Teacher success file {source_path} is missing tasks: {missing}"
            )

        eval_meta.update(
            {
                "tasks": task_names,
                "stage_tasks": {
                    f"stage{stage}": tasks
                    for stage, tasks in sorted(stage_tasks.items())
                },
                "teacher_num_episodes": int(num_episodes),
                "teacher_success_rates": teacher_success_rates,
                "teacher_success_source": str(source_path),
                "teacher_evaluated_at": time.strftime(
                    "%Y-%m-%d %H:%M:%S",
                    time.localtime(),
                ),
            }
        )
        eval_meta_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = eval_meta_path.with_suffix(".tmp")
        with open(tmp_path, "w") as f:
            json.dump(eval_meta, f, indent=4)
        os.replace(tmp_path, eval_meta_path)
        if hasattr(jax, "clear_caches"):
            jax.clear_caches()
        return teacher_success_rates, eval_meta
