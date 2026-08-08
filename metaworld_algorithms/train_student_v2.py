"""
CPD student training v2.

This variant keeps the original CPD distillation pipeline intact, but changes
the ER policy to a fixed-capacity episode buffer and drives distillation by
epochs over the merged dataset instead of a fixed number of update steps.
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
from jaxtyping import Array

from metaworld_algorithms.train_student import Run as RunV1


@dataclass
class Run(RunV1):
    # Epoch-based distillation. The CPD update loop will traverse every sample
    # once per epoch using shuffled, ordered mini-batches. The final partial
    # mini-batch is still used for an update with zero-weight padding.
    distill_num_epochs: int = 4

    # In v2 epoch mode, save_frequency means "save once every N epochs".
    # The original step-based meaning is kept for non-v2 CPD runs.
    save_frequency: int = 1

    # ER ratio used when adding the current stage into persistent replay.
    # For 200 current episodes and replay_ratio=0.05, each stage contributes
    # 10 complete episodes to replay before capacity replacement is applied.
    replay_ratio: float = 0.05

    # Maximum replay fraction in the merged training dataset. With 0.5, the
    # replay budget is at most the current-stage sample count, so current data
    # stays at least 50% of the training data whenever enough current data exists.
    replay_threshold: float = 0.5

    # Optional hard capacity in complete episodes. If None, capacity is inferred
    # from replay_threshold and the current stage size. With replay_threshold=0.5,
    # the buffer stores at most one current-stage worth of data, i.e. num_steps.
    replay_buffer_capacity_episodes: Optional[int] = None

    # Replacement policy after the fixed-capacity buffer is full:
    # "balanced_reservoir" gives every stored task an equal episode budget, then
    # samples each task uniformly. "dpp" is a global diversity baseline.
    # "balanced_k_center" keeps the same task budget but uses trajectory coreset
    # selection inside each task.
    replay_buffer_replacement: str = "balanced_reservoir"

    # Epoch-mode v3 runs can perform many more updates per stage than the
    # original step-based setup. Resetting the aux schedule keeps router
    # balance/specialization pressure active for every new task.
    reset_aux_loss_each_stage: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.distill_num_epochs <= 0:
            raise ValueError("distill_num_epochs must be positive.")
        if not 0.0 <= self.replay_threshold < 1.0:
            raise ValueError("replay_threshold must be in [0, 1).")
        replacement = str(self.replay_buffer_replacement).lower()
        if replacement in {"random", "sequence"}:
            print(
                "[Replay v2] replay_buffer_replacement is now task-balanced; "
                f"mapping legacy value '{replacement}' to 'balanced_reservoir'."
            )
            replacement = "balanced_reservoir"
        valid_replacements = {"balanced_reservoir", "dpp", "balanced_k_center"}
        if replacement not in valid_replacements:
            raise ValueError(
                "replay_buffer_replacement must be one of "
                f"{sorted(valid_replacements)}."
            )
        object.__setattr__(self, "replay_buffer_replacement", replacement)
        self._resolved_replay_capacity_episodes = self.replay_buffer_capacity_episodes

    def _get_replay_buffer_dir(self) -> pathlib.Path:
        return self._get_data_dir() / "replay_buffer_v2"

    def _get_replay_buffer_file(self) -> pathlib.Path:
        return self._get_replay_buffer_dir() / "buffer.npz"

    def _get_replay_buffer_meta_file(self) -> pathlib.Path:
        return self._get_replay_buffer_dir() / "meta.json"

    @staticmethod
    def _episode_count(dataset: dict[str, Array]) -> int:
        observations = dataset["observations"]
        return int(observations.shape[0])

    @staticmethod
    def _episode_task_ids(
        dataset: dict[str, Array],
        fallback_task_id: int | None = None,
    ) -> np.ndarray:
        observations = np.asarray(jax.device_get(dataset["observations"]))
        episode_count = int(observations.shape[0])
        for key in ("replay_task_id", "task_id", "task_ids"):
            if key not in dataset:
                continue
            task_ids = np.asarray(jax.device_get(dataset[key]))
            if task_ids.shape[0] != episode_count:
                continue
            if task_ids.ndim == 1:
                return task_ids.astype(np.int32)
            return task_ids.reshape((episode_count, -1))[:, 0].astype(np.int32)
        if fallback_task_id is None:
            raise KeyError(
                "Replay episodes need task_id/task_ids or replay_task_id for "
                "task-balanced reservoir replacement."
            )
        return np.full((episode_count,), int(fallback_task_id), dtype=np.int32)

    def _with_episode_task_ids(
        self,
        dataset: dict[str, Array],
        fallback_task_id: int | None = None,
    ) -> dict[str, Array]:
        dataset = dict(dataset)
        dataset["replay_task_id"] = self._episode_task_ids(
            dataset,
            fallback_task_id=fallback_task_id,
        )
        return dataset

    def _capacity_from_current_dataset(self, current_dataset: dict[str, Array]) -> int:
        if self.replay_buffer_capacity_episodes is not None:
            return max(1, int(self.replay_buffer_capacity_episodes))
        if self.replay_threshold <= 0.0:
            return 0

        observations = np.asarray(jax.device_get(current_dataset["observations"]))
        current_samples = self._dataset_sample_count(current_dataset)
        if observations.ndim >= 3:
            episode_len = max(1, int(observations.shape[1]))
            replay_samples = int(
                np.floor(
                    current_samples
                    * self.replay_threshold
                    / max(1e-8, 1.0 - self.replay_threshold)
                )
            )
            return max(1, replay_samples // episode_len)
        return max(
            1,
            int(
                np.floor(
                    current_samples
                    * self.replay_threshold
                    / max(1e-8, 1.0 - self.replay_threshold)
                )
            ),
        )

    def _normalize_replay_dataset(
        self,
        dataset: dict[str, Array],
    ) -> dict[str, Array]:
        normalized = {
            key: np.asarray(jax.device_get(value))
            for key, value in dataset.items()
            if key != "is_replay"
        }
        normalized = self._with_episode_task_ids(normalized)
        return self._ensure_router_replay_fields(
            normalized,
            num_experts=int(getattr(self.central_model, "num_experts", 1)),
            available_default=False,
        )

    def _load_replay_buffer_dataset(self) -> dict[str, Array] | None:
        replay_file = self._get_replay_buffer_file()
        if not replay_file.exists():
            return None
        with np.load(replay_file) as data:
            loaded = {key: np.asarray(data[key]) for key in data.files}
        return self._normalize_replay_dataset(loaded)

    def _sample_replay_for_training(
        self,
        replay_dataset: dict[str, Array],
        replay_budget: int,
    ) -> tuple[dict[str, Array], int]:
        total_size = self._dataset_sample_count(replay_dataset)
        if total_size <= replay_budget:
            return replay_dataset, total_size

        rng = np.random.default_rng(
            self.seed + int(self.central_model.stats.get("step", 0))
        )
        observations = replay_dataset["observations"]
        if observations.ndim >= 3:
            episode_len = max(1, int(observations.shape[1]))
            total_episodes = int(observations.shape[0])
            sample_episodes = min(
                total_episodes,
                max(1, replay_budget // episode_len),
            )
            indices = np.sort(
                rng.choice(total_episodes, size=sample_episodes, replace=False)
            )
            sampled = {key: value[indices] for key, value in replay_dataset.items()}
            return sampled, sample_episodes * episode_len

        sample_size = min(total_size, replay_budget)
        indices = np.sort(rng.choice(total_size, size=sample_size, replace=False))
        sampled = {key: value[indices] for key, value in replay_dataset.items()}
        return sampled, sample_size

    def _merge_replay_before_update(
        self,
        current_dataset: dict[str, Array],
        previous_tasks: list[str],
        previous_task_success: dict[str, float] | None = None,
    ) -> dict[str, Array]:
        del previous_tasks, previous_task_success

        capacity = self._capacity_from_current_dataset(current_dataset)
        self._resolved_replay_capacity_episodes = capacity

        current_dataset = self._mark_replay_dataset(current_dataset, False)
        current_dataset = self._ensure_router_replay_fields(
            current_dataset,
            num_experts=int(getattr(self.central_model, "num_experts", 1)),
            available_default=False,
        )
        current_size = self._dataset_sample_count(current_dataset)
        replay_budget = int(
            np.floor(
                current_size
                * self.replay_threshold
                / max(1e-8, 1.0 - self.replay_threshold)
            )
        )

        replay_dataset = (
            self._load_replay_buffer_dataset()
            if self.use_replay and replay_budget > 0
            else None
        )
        replay_size = 0
        if replay_dataset is not None:
            replay_dataset, replay_size = self._sample_replay_for_training(
                replay_dataset,
                replay_budget,
            )
            replay_dataset = self._mark_replay_dataset(replay_dataset, True)
            replay_dataset = self._ensure_router_replay_fields(
                replay_dataset,
                num_experts=int(getattr(self.central_model, "num_experts", 1)),
                available_default=True,
            )

        if replay_dataset is None or replay_size <= 0:
            merged = current_dataset
        else:
            merged = {
                key: np.concatenate([current_dataset[key], replay_dataset[key]], axis=0)
                for key in current_dataset
            }

        flattened = self._flatten_dataset_to_steps(merged)
        total_size = self._dataset_sample_count(flattened)
        num_update_devices = min(jax.local_device_count(), 4)
        if num_update_devices > 1:
            per_device_batch_size = int(
                np.ceil(self.distill_batch_size / num_update_devices)
            )
            effective_batch_size = per_device_batch_size * num_update_devices
        else:
            effective_batch_size = self.distill_batch_size
        updates_per_epoch = int(np.ceil(total_size / max(1, effective_batch_size)))

        stats = dict(self.central_model.stats)
        stats["distill_epoch_ordered_batches"] = True
        stats["distill_batch_size_is_global"] = True
        stats["distill_num_epochs"] = int(self.distill_num_epochs)
        stats["distill_updates_per_epoch"] = int(updates_per_epoch)
        self.central_model = self.central_model.replace(stats=stats)

        replay_fraction = replay_size / max(1, current_size + replay_size)
        print(
            f"[Replay v2] current={current_size}, replay={replay_size}, "
            f"threshold={self.replay_threshold:.3f}, replay_fraction={replay_fraction:.3f}, "
            f"capacity_episodes={capacity}, merged={total_size}, "
            f"epochs={self.distill_num_epochs}, updates_per_epoch={updates_per_epoch}"
        )
        return flattened

    @staticmethod
    def _balanced_reservoir_indices(
        task_ids: np.ndarray,
        capacity: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        task_ids = np.asarray(task_ids, dtype=np.int32).reshape((-1,))
        total_episodes = int(task_ids.shape[0])
        capacity = min(max(0, int(capacity)), total_episodes)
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
        base_quota = capacity // len(unique_tasks)
        remainder = capacity % len(unique_tasks)
        quotas = {
            int(task_id): int(base_quota + (idx < remainder))
            for idx, task_id in enumerate(shuffled_tasks)
        }

        selected: list[int] = []
        selected_mask = np.zeros((total_episodes,), dtype=bool)
        for task_id in shuffled_tasks:
            candidate_indices = np.flatnonzero(task_ids == task_id)
            quota = min(int(quotas[int(task_id)]), int(candidate_indices.shape[0]))
            if quota <= 0:
                continue
            chosen = rng.choice(candidate_indices, size=quota, replace=False)
            selected.extend(int(index) for index in chosen)
            selected_mask[chosen] = True

        leftover = capacity - len(selected)
        if leftover > 0:
            remaining_indices = np.flatnonzero(~selected_mask)
            if remaining_indices.size > 0:
                extra = rng.choice(
                    remaining_indices,
                    size=min(leftover, int(remaining_indices.size)),
                    replace=False,
                )
                selected.extend(int(index) for index in extra)

        return np.sort(np.asarray(selected[:capacity], dtype=np.int64))

    @staticmethod
    def _trajectory_features(dataset: dict[str, Array]) -> np.ndarray:
        observations = np.asarray(
            jax.device_get(dataset["observations"]),
            dtype=np.float32,
        )
        if observations.ndim < 3:
            observations = observations.reshape((observations.shape[0], 1, -1))
        else:
            observations = observations.reshape(
                (observations.shape[0], observations.shape[1], -1)
            )

        actions = None
        for key in ("action_means", "actions"):
            if key in dataset:
                actions = np.asarray(jax.device_get(dataset[key]), dtype=np.float32)
                break
        if actions is None:
            actions = np.zeros((*observations.shape[:2], 0), dtype=np.float32)
        elif actions.ndim < 3:
            actions = actions.reshape((actions.shape[0], 1, -1))
        else:
            actions = actions.reshape((actions.shape[0], actions.shape[1], -1))
        if actions.shape[:2] != observations.shape[:2]:
            actions = np.zeros((*observations.shape[:2], 0), dtype=np.float32)

        segment_count = min(4, int(observations.shape[1]))
        obs_segments = np.array_split(observations, segment_count, axis=1)
        action_segments = np.array_split(actions, segment_count, axis=1)
        parts = []
        for obs_segment, action_segment in zip(obs_segments, action_segments):
            parts.append(np.mean(obs_segment, axis=1))
            if action_segment.shape[-1] > 0:
                parts.append(np.mean(action_segment, axis=1))

        features = np.concatenate(parts, axis=1) if parts else observations[:, 0]
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        mean = np.mean(features, axis=0, keepdims=True)
        std = np.std(features, axis=0, keepdims=True)
        features = (features - mean) / np.where(std < 1e-6, 1.0, std)
        norm = np.linalg.norm(features, axis=1, keepdims=True)
        return (features / np.maximum(norm, 1e-8)).astype(np.float32)

    @staticmethod
    def _greedy_k_center_indices(features: np.ndarray, k: int) -> np.ndarray:
        total = int(features.shape[0])
        k = min(max(0, int(k)), total)
        if k <= 0:
            return np.asarray([], dtype=np.int64)
        if k >= total:
            return np.arange(total, dtype=np.int64)

        centroid = np.mean(features, axis=0, keepdims=True)
        first = int(np.argmin(np.sum(np.square(features - centroid), axis=1)))
        selected = [first]
        min_distances = np.sum(np.square(features - features[first]), axis=1)
        min_distances[first] = -np.inf

        while len(selected) < k:
            next_index = int(np.argmax(min_distances))
            selected.append(next_index)
            candidate_distances = np.sum(
                np.square(features - features[next_index]),
                axis=1,
            )
            min_distances = np.minimum(min_distances, candidate_distances)
            min_distances[selected] = -np.inf
        return np.asarray(selected, dtype=np.int64)

    @staticmethod
    def _greedy_dpp_indices(features: np.ndarray, k: int) -> np.ndarray:
        total = int(features.shape[0])
        k = min(max(0, int(k)), total)
        if k <= 0:
            return np.asarray([], dtype=np.int64)
        if k >= total:
            return np.arange(total, dtype=np.int64)

        kernel = np.matmul(features, features.T).astype(np.float64)
        kernel += np.eye(total, dtype=np.float64) * 1e-6
        cis = np.zeros((k, total), dtype=np.float64)
        di2 = np.maximum(np.diag(kernel).copy(), 1e-12)
        selected: list[int] = []
        selected_mask = np.zeros((total,), dtype=bool)

        for item in range(k):
            scores = np.where(selected_mask, -np.inf, di2)
            selected_item = int(np.argmax(scores))
            if not np.isfinite(scores[selected_item]):
                break
            selected.append(selected_item)
            selected_mask[selected_item] = True
            if item == k - 1:
                break
            denom = np.sqrt(max(di2[selected_item], 1e-12))
            remaining = np.flatnonzero(~selected_mask)
            if remaining.size == 0:
                break
            projection = np.matmul(cis[:item, selected_item], cis[:item, remaining])
            cis[item, remaining] = (
                kernel[selected_item, remaining] - projection
            ) / denom
            di2[remaining] = np.maximum(
                di2[remaining] - np.square(cis[item, remaining]),
                1e-12,
            )
            di2[selected_item] = -np.inf

        return np.asarray(selected, dtype=np.int64)

    def _select_stage_replay_indices(
        self,
        dataset: dict[str, Array],
        replay_size: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        total = int(np.asarray(jax.device_get(dataset["observations"])).shape[0])
        replay_size = min(max(0, int(replay_size)), total)
        if replay_size <= 0:
            return np.asarray([], dtype=np.int64)
        if replay_size >= total:
            return np.arange(total, dtype=np.int64)

        replacement = str(self.replay_buffer_replacement).lower()
        if replacement == "dpp":
            indices = self._greedy_dpp_indices(
                self._trajectory_features(dataset),
                replay_size,
            )
        elif replacement == "balanced_k_center":
            indices = self._greedy_k_center_indices(
                self._trajectory_features(dataset),
                replay_size,
            )
        else:
            indices = rng.choice(total, size=replay_size, replace=False)
        return np.sort(np.asarray(indices, dtype=np.int64))

    def _build_replay_dataset(
        self,
        dataset: dict[str, Array],
        replay_ratio: float,
        seed: int,
    ) -> dict[str, Array]:
        if not 0.0 < replay_ratio <= 1.0:
            raise ValueError("replay_ratio must be in (0, 1]")

        observations = dataset["observations"]
        total_size = int(observations.shape[0])
        replay_size = max(1, int(np.ceil(total_size * replay_ratio)))
        rng = np.random.default_rng(seed)
        indices = self._select_stage_replay_indices(dataset, replay_size, rng)
        return {
            key: value[indices]
            for key, value in dataset.items()
            if key != "is_replay"
        }

    def _balanced_diversity_indices(
        self,
        dataset: dict[str, Array],
        task_ids: np.ndarray,
        capacity: int,
        method: str,
        rng: np.random.Generator,
    ) -> np.ndarray:
        task_ids = np.asarray(task_ids, dtype=np.int32).reshape((-1,))
        total = int(task_ids.shape[0])
        capacity = min(max(0, int(capacity)), total)
        if capacity <= 0:
            return np.asarray([], dtype=np.int64)

        features = self._trajectory_features(dataset)
        unique_tasks = np.unique(task_ids)
        if capacity < len(unique_tasks):
            selected_tasks = rng.choice(unique_tasks, size=capacity, replace=False)
            selected = []
            for task_id in selected_tasks:
                candidates = np.flatnonzero(task_ids == task_id)
                local = (
                    self._greedy_dpp_indices(features[candidates], 1)
                    if method == "dpp"
                    else self._greedy_k_center_indices(features[candidates], 1)
                )
                selected.append(int(candidates[int(local[0])]))
            return np.sort(np.asarray(selected, dtype=np.int64))

        shuffled_tasks = np.array(unique_tasks, copy=True)
        rng.shuffle(shuffled_tasks)
        base_quota = capacity // len(shuffled_tasks)
        remainder = capacity % len(shuffled_tasks)
        selected: list[int] = []
        selected_mask = np.zeros((total,), dtype=bool)

        for idx, task_id in enumerate(shuffled_tasks):
            candidates = np.flatnonzero(task_ids == task_id)
            quota = min(
                int(base_quota + (idx < remainder)),
                int(candidates.shape[0]),
            )
            if quota <= 0:
                continue
            local_features = features[candidates]
            local = (
                self._greedy_dpp_indices(local_features, quota)
                if method == "dpp"
                else self._greedy_k_center_indices(local_features, quota)
            )
            chosen = candidates[local]
            selected.extend(int(index) for index in chosen)
            selected_mask[chosen] = True

        leftover = capacity - len(selected)
        if leftover > 0:
            remaining = np.flatnonzero(~selected_mask)
            if remaining.size:
                local = (
                    self._greedy_dpp_indices(features[remaining], leftover)
                    if method == "dpp"
                    else self._greedy_k_center_indices(features[remaining], leftover)
                )
                selected.extend(int(index) for index in remaining[local])

        return np.sort(np.asarray(selected[:capacity], dtype=np.int64))

    def _fixed_capacity_replay_indices(
        self,
        merged: dict[str, Array],
        capacity: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        replacement = str(self.replay_buffer_replacement).lower()
        if replacement == "dpp":
            return np.sort(
                self._greedy_dpp_indices(
                    self._trajectory_features(merged),
                    capacity,
                )
            )

        task_ids = self._episode_task_ids(merged)
        if replacement == "balanced_k_center":
            return self._balanced_diversity_indices(
                merged,
                task_ids,
                capacity,
                method="k_center",
                rng=rng,
            )
        return self._balanced_reservoir_indices(task_ids, capacity, rng)

    @staticmethod
    def _task_episode_counts(task_ids: np.ndarray) -> dict[str, int]:
        unique, counts = np.unique(
            np.asarray(task_ids, dtype=np.int32).reshape((-1,)),
            return_counts=True,
        )
        return {
            str(int(task_id)): int(count)
            for task_id, count in zip(unique, counts)
        }

    def _save_replay_buffer(
        self,
        replay_buffer: dict[str, dict[str, Array]],
    ) -> None:
        buffer_update_start = time.time()
        replay_dir = self._get_replay_buffer_dir()
        replay_dir.mkdir(parents=True, exist_ok=True)
        capacity = int(self._resolved_replay_capacity_episodes or 0)
        if capacity <= 0 or not replay_buffer:
            print("[Replay v2] Replay disabled or empty; nothing saved.")
            return

        new_datasets = []
        for fallback_task_id, dataset in enumerate(replay_buffer.values()):
            if self._episode_count(dataset) <= 0:
                continue
            dataset = self._with_episode_task_ids(
                dataset,
                fallback_task_id=fallback_task_id,
            )
            new_datasets.append(self._normalize_replay_dataset(dataset))
        if not new_datasets:
            print("[Replay v2] No new replay episodes to save.")
            return

        old_dataset = self._load_replay_buffer_dataset()
        datasets = []
        if old_dataset is not None and self._episode_count(old_dataset) > 0:
            datasets.append(old_dataset)
        datasets.extend(new_datasets)

        common_keys = set(datasets[0].keys())
        for dataset in datasets[1:]:
            common_keys &= set(dataset.keys())
        merged = {
            key: np.concatenate([dataset[key] for dataset in datasets], axis=0)
            for key in sorted(common_keys)
        }

        total_episodes = self._episode_count(merged)
        if total_episodes > capacity:
            rng = np.random.default_rng(
                self.seed + int(self.central_model.stats.get("step", 0))
            )
            keep_indices = self._fixed_capacity_replay_indices(
                merged,
                capacity,
                rng,
            )
            merged = {key: value[keep_indices] for key, value in merged.items()}

        np.savez_compressed(
            self._get_replay_buffer_file(),
            **{key: np.asarray(value) for key, value in merged.items()},
        )
        stored_task_ids = self._episode_task_ids(merged)
        buffer_update_seconds = time.time() - buffer_update_start
        meta = {
            "capacity_episodes": int(capacity),
            "stored_episodes": int(self._episode_count(merged)),
            "stored_episode_capacity_samples": (
                int(self._episode_count(merged))
                * int(np.asarray(merged["observations"]).shape[1])
                if np.asarray(merged["observations"]).ndim >= 3
                else int(self._episode_count(merged))
            ),
            "replacement": self.replay_buffer_replacement,
            "replay_ratio": float(self.replay_ratio),
            "replay_threshold": float(self.replay_threshold),
            "task_episode_counts": self._task_episode_counts(stored_task_ids),
            "buffer_update_seconds": float(buffer_update_seconds),
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        }
        with open(self._get_replay_buffer_meta_file(), "w") as f:
            json.dump(meta, f, indent=4)
        print(
            f"[Replay v2] Saved {meta['stored_episodes']}/{capacity} replay "
            f"episodes to {self._get_replay_buffer_file()} "
            f"with {len(meta['task_episode_counts'])} task(s), "
            f"buffer_update={buffer_update_seconds:.2f}s"
        )
        if self._wandb_enabled:
            total_replay_merge_seconds = (
                float(getattr(self, "_last_replay_merge_seconds", 0.0))
                + buffer_update_seconds
            )
            wandb.log(
                {
                    "time/replay_merge_seconds": total_replay_merge_seconds,
                    "time/replay_buffer_update_seconds": buffer_update_seconds,
                    "data/replay_buffer_episodes": meta["stored_episodes"],
                    "data/replay_buffer_tasks": len(meta["task_episode_counts"]),
                },
                step=self.central_model.stats["step"],
            )

    def _infer_resume_stage(self, num_stages: int) -> int:
        if self.resume_stage is not None:
            return super()._infer_resume_stage(num_stages)
        completed = 0
        for stage_number in range(1, num_stages + 1):
            if self._stage_checkpoint_paths(stage_number):
                completed = stage_number
            else:
                break
        return completed + 1
