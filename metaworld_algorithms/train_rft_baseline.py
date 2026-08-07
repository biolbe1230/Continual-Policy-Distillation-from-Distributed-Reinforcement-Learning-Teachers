"""
Online reinforcement fine-tuning baseline for the 40x1 long CPD stream.

This runner keeps the same 40-stage task order and checkpoint/evaluation file
layout as ``train_student.py``, but trains the central policy online with PPO
instead of offline policy distillation.
"""

from __future__ import annotations

import json
import pathlib
import time
from dataclasses import dataclass
from typing import Optional

import jax
import numpy as np
import wandb

from metaworld_algorithms.config.rl import AlgorithmConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import (
    Algorithm,
    RFTPPO,
    RFTPPOStageTrainingConfig,
    get_algorithm_for_config,
)
from metaworld_algorithms.train_student import Run as StudentRun
from metaworld_algorithms.train_student import TRAIN_ENV_LIST_40
from metaworld_algorithms.types import Rollout


@dataclass
class Run(StudentRun):
    # Online PPO fine-tuning config. rft_total_steps counts environment
    # transitions per stage across all vector envs.
    rft_total_steps: int = 1_000_000
    rft_rollout_steps: int = 10_000
    rft_log_frequency: int = 10_000

    # In this online baseline, save_frequency means "environment steps within
    # the current stage", not CPD update steps or epochs.
    save_frequency: int = 250_000

    # Number of vector envs for the current MT1 task.
    train_num_envs: int = 25
    train_vector_strategy: str = "async"

    # ER interface kept aligned with train_central_model_v3.py. It is disabled
    # by default because PPO is on-policy; enabling replay needs an additional
    # off-policy correction or auxiliary supervised objective.
    use_replay: bool = False
    replay_ratio: float = 0.05
    replay_threshold: float = 0.5
    replay_buffer_capacity_episodes: Optional[int] = None
    replay_buffer_replacement: str = "balanced_reservoir"

    def __post_init__(self) -> None:
        super().__post_init__()
        algorithm_cls = get_algorithm_for_config(self.central_algorithm_config)
        if algorithm_cls is not RFTPPO:
            raise TypeError(
                "train_rft_baseline.Run requires central_algorithm_config="
                "RFTPPOConfig."
            )
        if self.rft_total_steps <= 0:
            raise ValueError("rft_total_steps must be positive.")
        if self.rft_rollout_steps <= 0:
            raise ValueError("rft_rollout_steps must be positive.")
        if not 0.0 <= self.replay_threshold < 1.0:
            raise ValueError("replay_threshold must be in [0, 1).")
        replacement = str(self.replay_buffer_replacement).lower()
        if replacement in {"random", "sequence"}:
            print(
                "[RFT Replay] Mapping legacy replacement "
                f"'{replacement}' to 'balanced_reservoir'."
            )
            replacement = "balanced_reservoir"
        if replacement != "balanced_reservoir":
            raise ValueError(
                "replay_buffer_replacement must be 'balanced_reservoir'."
            )
        object.__setattr__(self, "replay_buffer_replacement", replacement)
        self._stage_replay_rollouts: list[Rollout] = []
        self._replay_sample_counter = 0

    def _get_replay_buffer_dir(self) -> pathlib.Path:
        return self._get_data_dir() / "replay_buffer_rft"

    def _get_replay_buffer_file(self) -> pathlib.Path:
        return self._get_replay_buffer_dir() / "buffer.npz"

    def _write_replay_meta(self) -> None:
        replay_dir = self._get_replay_buffer_dir()
        replay_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "enabled": bool(self.use_replay),
            "replay_ratio": float(self.replay_ratio),
            "replay_threshold": float(self.replay_threshold),
            "replay_buffer_capacity_episodes": self.replay_buffer_capacity_episodes,
            "replay_buffer_replacement": self.replay_buffer_replacement,
            "note": "Interface reserved; replay is not used by the on-policy PPO baseline.",
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        with open(replay_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=4)

    @staticmethod
    def _rollout_sample_count(rollout: Rollout) -> int:
        return int(rollout.observations.shape[0] * rollout.observations.shape[1])

    @staticmethod
    def _flatten_rollout_arrays(
        rollout: Rollout,
        *,
        task_id: int,
        is_replay: bool,
    ) -> dict[str, np.ndarray]:
        arrays = {}
        for field in Rollout._fields:
            value = getattr(rollout, field)
            if value is None or field in {"rnn_states", "valids"}:
                continue
            array = np.asarray(jax.device_get(value))
            arrays[field] = array.reshape((-1, *array.shape[2:]))
        sample_count = int(arrays["observations"].shape[0])
        arrays["task_id"] = np.full((sample_count,), int(task_id), dtype=np.int32)
        arrays["is_replay"] = np.full(
            (sample_count,),
            1.0 if is_replay else 0.0,
            dtype=np.float32,
        )
        return arrays

    @staticmethod
    def _rollout_from_flat_arrays(arrays: dict[str, np.ndarray]) -> Rollout:
        kwargs = {}
        for field in Rollout._fields:
            if field == "rnn_states":
                kwargs[field] = None
            elif field == "valids":
                replay = np.asarray(
                    arrays.get("is_replay", np.zeros((arrays["observations"].shape[0],))),
                    dtype=np.float32,
                )
                kwargs[field] = replay.reshape((-1, 1, 1))
            elif field in arrays:
                kwargs[field] = np.asarray(arrays[field])[:, None, ...]
            else:
                kwargs[field] = None
        return Rollout(**kwargs)

    @staticmethod
    def _concat_flat_rollout_arrays(
        datasets: list[dict[str, np.ndarray]],
    ) -> dict[str, np.ndarray]:
        common_keys = set(datasets[0].keys())
        for dataset in datasets[1:]:
            common_keys &= set(dataset.keys())
        return {
            key: np.concatenate([dataset[key] for dataset in datasets], axis=0)
            for key in sorted(common_keys)
        }

    @staticmethod
    def _balanced_reservoir_indices(
        task_ids: np.ndarray,
        capacity: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        task_ids = np.asarray(task_ids, dtype=np.int32).reshape((-1,))
        total = int(task_ids.shape[0])
        capacity = min(max(0, int(capacity)), total)
        if capacity <= 0:
            return np.asarray([], dtype=np.int64)
        unique_tasks = np.unique(task_ids)
        if capacity < len(unique_tasks):
            selected_tasks = rng.choice(unique_tasks, size=capacity, replace=False)
            selected = [
                int(rng.choice(np.flatnonzero(task_ids == task_id)))
                for task_id in selected_tasks
            ]
            return np.sort(np.asarray(selected, dtype=np.int64))
        shuffled_tasks = np.array(unique_tasks, copy=True)
        rng.shuffle(shuffled_tasks)
        base_quota = capacity // len(shuffled_tasks)
        remainder = capacity % len(shuffled_tasks)
        selected: list[int] = []
        selected_mask = np.zeros((total,), dtype=bool)
        for idx, task_id in enumerate(shuffled_tasks):
            quota = int(base_quota + (idx < remainder))
            candidates = np.flatnonzero(task_ids == task_id)
            quota = min(quota, int(candidates.shape[0]))
            if quota <= 0:
                continue
            chosen = rng.choice(candidates, size=quota, replace=False)
            selected.extend(int(index) for index in chosen)
            selected_mask[chosen] = True
        leftover = capacity - len(selected)
        if leftover > 0:
            remaining = np.flatnonzero(~selected_mask)
            if remaining.size:
                extra = rng.choice(
                    remaining,
                    size=min(leftover, int(remaining.size)),
                    replace=False,
                )
                selected.extend(int(index) for index in extra)
        return np.sort(np.asarray(selected, dtype=np.int64))

    def _replay_capacity_samples(self, current_samples: int) -> int:
        if self.replay_buffer_capacity_episodes is not None:
            return max(1, int(self.replay_buffer_capacity_episodes))
        if self.replay_threshold <= 0.0:
            return 0
        return int(
            np.floor(
                current_samples
                * self.replay_threshold
                / max(1e-8, 1.0 - self.replay_threshold)
            )
        )

    def _load_replay_arrays(self) -> dict[str, np.ndarray] | None:
        replay_file = self._get_replay_buffer_file()
        if not replay_file.exists():
            return None
        with np.load(replay_file) as data:
            loaded = {key: np.asarray(data[key]) for key in data.files}
        if "observations" not in loaded or loaded["observations"].shape[0] == 0:
            return None
        return loaded

    def _merge_replay_rollout(self, current_rollout: Rollout) -> tuple[Rollout, dict]:
        if not self.use_replay or self.replay_threshold <= 0.0:
            return current_rollout, {
                "data/replay_samples": 0.0,
                "data/replay_fraction": 0.0,
            }
        replay_arrays = self._load_replay_arrays()
        if replay_arrays is None:
            return current_rollout, {
                "data/replay_samples": 0.0,
                "data/replay_fraction": 0.0,
            }
        current_arrays = self._flatten_rollout_arrays(
            current_rollout,
            task_id=-1,
            is_replay=False,
        )
        current_samples = int(current_arrays["observations"].shape[0])
        replay_budget = self._replay_capacity_samples(current_samples)
        replay_total = int(replay_arrays["observations"].shape[0])
        replay_samples = min(replay_total, replay_budget)
        if replay_samples <= 0:
            return current_rollout, {
                "data/replay_samples": 0.0,
                "data/replay_fraction": 0.0,
            }
        self._replay_sample_counter += 1
        rng = np.random.default_rng(
            self.seed + 1009 * self._replay_sample_counter
        )
        indices = np.sort(
            rng.choice(replay_total, size=replay_samples, replace=False)
        )
        sampled_replay = {
            key: value[indices]
            for key, value in replay_arrays.items()
            if key != "task_id" or value.shape[0] == replay_total
        }
        sampled_replay["is_replay"] = np.ones((replay_samples,), dtype=np.float32)
        merged_arrays = self._concat_flat_rollout_arrays(
            [current_arrays, sampled_replay]
        )
        replay_fraction = replay_samples / max(1, current_samples + replay_samples)
        return self._rollout_from_flat_arrays(merged_arrays), {
            "data/replay_samples": float(replay_samples),
            "data/replay_fraction": float(replay_fraction),
        }

    def _save_stage_replay_rollouts(self, stage_number: int) -> None:
        if not self.use_replay or not self._stage_replay_rollouts:
            self._stage_replay_rollouts = []
            return
        update_start = time.time()
        replay_dir = self._get_replay_buffer_dir()
        replay_dir.mkdir(parents=True, exist_ok=True)
        new_arrays = [
            self._flatten_rollout_arrays(
                rollout,
                task_id=stage_number - 1,
                is_replay=True,
            )
            for rollout in self._stage_replay_rollouts
        ]
        stage_arrays = self._concat_flat_rollout_arrays(new_arrays)
        stage_samples = int(stage_arrays["observations"].shape[0])
        sample_count = max(1, int(np.floor(stage_samples * float(self.replay_ratio))))
        rng = np.random.default_rng(self.seed + stage_number)
        new_indices = np.sort(
            rng.choice(stage_samples, size=min(sample_count, stage_samples), replace=False)
        )
        stage_arrays = {key: value[new_indices] for key, value in stage_arrays.items()}
        old_arrays = self._load_replay_arrays()
        datasets = [stage_arrays] if old_arrays is None else [old_arrays, stage_arrays]
        merged = self._concat_flat_rollout_arrays(datasets)
        capacity = self._replay_capacity_samples(stage_samples)
        if capacity > 0 and merged["observations"].shape[0] > capacity:
            task_ids = np.asarray(merged.get("task_id"), dtype=np.int32)
            keep = self._balanced_reservoir_indices(task_ids, capacity, rng)
            merged = {key: value[keep] for key, value in merged.items()}
        np.savez_compressed(self._get_replay_buffer_file(), **merged)
        counts = {}
        for task_id, count in zip(*np.unique(merged["task_id"], return_counts=True)):
            counts[str(int(task_id))] = int(count)
        meta = {
            "enabled": True,
            "stored_samples": int(merged["observations"].shape[0]),
            "capacity_samples": int(capacity),
            "replay_ratio": float(self.replay_ratio),
            "replay_threshold": float(self.replay_threshold),
            "replacement": self.replay_buffer_replacement,
            "task_sample_counts": counts,
            "buffer_update_seconds": float(time.time() - update_start),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        with open(replay_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=4)
        if self._wandb_enabled:
            wandb.log(
                {
                    "time/replay_buffer_update_seconds": meta["buffer_update_seconds"],
                    "data/replay_buffer_samples": meta["stored_samples"],
                    "data/replay_buffer_tasks": len(counts),
                },
                step=stage_number * int(self.rft_total_steps),
            )
        self._stage_replay_rollouts = []

    def _stage_training_config(self) -> RFTPPOStageTrainingConfig:
        return RFTPPOStageTrainingConfig(
            total_steps=int(self.rft_total_steps),
            rollout_steps=int(self.rft_rollout_steps),
            log_frequency=int(self.rft_log_frequency),
            save_frequency=int(self.save_frequency),
        )

    def _infer_rft_resume_stage(self, stages: list[list[str]]) -> int:
        if self.resume_stage is not None:
            if self.resume_stage < 1 or self.resume_stage > len(stages) + 1:
                raise ValueError(
                    f"resume_stage must be in [1, {len(stages) + 1}], "
                    f"got {self.resume_stage}."
                )
            return int(self.resume_stage)
        if not self.resume:
            return 1
        completed = 0
        for stage_number in range(1, len(stages) + 1):
            if self._latest_stage_checkpoint(stage_number) is not None:
                completed = stage_number
            else:
                break
        return completed + 1

    def start(self) -> None:
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError(
                "No accelerator found, aborting. Devices: %s" % jax.devices()
            )

        self._get_data_dir().mkdir(parents=True, exist_ok=True)
        self._write_replay_meta()
        self.central_model = self._init_central_model()

        task_names = list(TRAIN_ENV_LIST_40)
        stages = [[task_name] for task_name in task_names]
        stage_meta_path = self._get_stage_meta_path()
        if self.resume and stage_meta_path.exists():
            with open(stage_meta_path, "r") as f:
                stages_meta = json.load(f)
        else:
            stages_meta = {
                "tasks": task_names,
                "stage_tasks": {
                    f"stage{idx + 1}": stage
                    for idx, stage in enumerate(stages)
                },
                "algorithm": "RFTPPO",
                "rft_total_steps": int(self.rft_total_steps),
                "rft_rollout_steps": int(self.rft_rollout_steps),
                "train_num_envs": int(self.train_num_envs),
                "train_vector_strategy": self.train_vector_strategy,
                "num_experts": {},
                "num_experts_to_add": [],
                "replay": {
                    "enabled": bool(self.use_replay),
                    "replay_ratio": float(self.replay_ratio),
                    "replay_threshold": float(self.replay_threshold),
                    "replacement": self.replay_buffer_replacement,
                },
            }
            with open(stage_meta_path, "w") as f:
                json.dump(stages_meta, f, indent=4)

        start_stage = self._infer_rft_resume_stage(stages)
        if start_stage > len(stages):
            print("[RFT PPO] All stages already have checkpoints. Nothing to train.")
            return
        if start_stage > 1:
            previous_ckpt = self._latest_stage_checkpoint(start_stage - 1)
            if previous_ckpt is None:
                raise FileNotFoundError(
                    f"Cannot resume stage {start_stage}: missing previous checkpoint."
                )
            self._load_params(previous_ckpt.relative_to(self._get_data_dir()))

        train_config = self._stage_training_config()
        for stage_idx, current_tasks in enumerate(
            stages[start_stage - 1:],
            start=start_stage - 1,
        ):
            stage_number = stage_idx + 1
            task_name = current_tasks[0]
            print(f"\n\n========== RFT Stage {stage_number} / {len(stages)} ==========")
            print(f"Task: {task_name}")

            env_config = MetaworldConfig(
                env_id="MT1",
                env_name=task_name,
                terminate_on_success=False,
                use_one_hot=False,
            )
            envs = env_config.spawn(
                seed=self.seed + stage_number,
                num_envs=int(self.train_num_envs),
                vector_strategy=self.train_vector_strategy,
            )

            def save_stage_checkpoint(model: Algorithm, stage_env_steps: int) -> None:
                self.central_model = model
                self._save_stage_checkpoint(stage_number, int(stage_env_steps))

            start_time = time.time()
            try:
                self.central_model, logs = self.central_model.train_stage(
                    train_config,
                    envs,
                    env_config,
                    seed=self.seed,
                    stage_number=stage_number,
                    track=self._wandb_enabled,
                    checkpoint_fn=save_stage_checkpoint,
                    replay_merge_fn=(
                        self._merge_replay_rollout if self.use_replay else None
                    ),
                    rollout_observer_fn=(
                        self._stage_replay_rollouts.append if self.use_replay else None
                    ),
                )
            finally:
                envs.close()
            self._save_stage_replay_rollouts(stage_number)
            stage_seconds = time.time() - start_time
            print(
                f"[RFT PPO] Stage {stage_number} finished in "
                f"{stage_seconds:.2f}s with logs={logs}"
            )

            stages_meta.setdefault("num_experts", {})[
                f"stage{stage_number}"
            ] = int(getattr(self.central_model, "num_experts", 1))
            stages_meta["last_completed_stage"] = int(stage_number)
            stages_meta["updated_at"] = time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(),
            )
            with open(stage_meta_path, "w") as f:
                json.dump(stages_meta, f, indent=4)
            if self._wandb_enabled:
                wandb.log(
                    {
                        "rft/completed_stage": stage_number,
                        "time/stage_seconds": stage_seconds,
                        **{str(key): value for key, value in logs.items()},
                    },
                    step=stage_number * int(self.rft_total_steps),
                )

        print("[RFT PPO] Training finished. Use the inherited test watcher to evaluate checkpoints.")
