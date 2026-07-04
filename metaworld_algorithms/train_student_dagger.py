"""Training orchestration for continual DAgger-style policy distillation."""

from collections import defaultdict
from dataclasses import dataclass
import json
import pathlib
import random
import shutil
import time
from typing import Any

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
from orbax.checkpoint import PyTreeCheckpointer
import wandb

from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import (
    Algorithm,
    CPDDAgger,
    CPDDAggerConfig,
    TE,
    TEConfig,
    get_algorithm_for_config,
)
from metaworld_algorithms.train_student import TRAIN_ENV_LIST


@jax.jit
def _teacher_moments(
    policy: TrainState,
    observations: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    distribution = policy.apply_fn(policy.params, observations)
    return distribution.mode(), distribution.stddev()


@jax.jit
def _sample_teacher(
    policy: TrainState,
    observations: jax.Array,
    key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    key, action_key = jax.random.split(key)
    distribution = policy.apply_fn(policy.params, observations)
    return (
        jnp.clip(distribution.sample(seed=action_key), -1.0, 1.0),
        distribution.mode(),
        distribution.stddev(),
        key,
    )


class FixedTaskReplayBuffer:
    """Fixed-capacity FIFO replay with balanced task sampling."""

    def __init__(self, capacity_per_task: int, seed: int):
        if capacity_per_task <= 0:
            raise ValueError("capacity_per_task must be positive")
        self.capacity_per_task = capacity_per_task
        self._storage: dict[str, dict[str, np.ndarray]] = {}
        self._rng = np.random.default_rng(seed)

    def add(self, task_name: str, dataset: dict[str, Any]) -> None:
        incoming = {
            key: np.asarray(value)
            for key, value in dataset.items()
            if key in ("observations", "teacher_means", "teacher_stds")
        }
        if not incoming or len(incoming["observations"]) == 0:
            return
        if task_name in self._storage:
            incoming = {
                key: np.concatenate([self._storage[task_name][key], value], axis=0)
                for key, value in incoming.items()
            }
        self._storage[task_name] = {
            key: value[-self.capacity_per_task:]
            for key, value in incoming.items()
        }

    def sample(
        self,
        total_samples: int,
        task_names: list[str],
    ) -> dict[str, jax.Array] | None:
        available = [
            task_name
            for task_name in task_names
            if task_name in self._storage
            and len(self._storage[task_name]["observations"]) > 0
        ]
        if total_samples <= 0 or not available:
            return None

        task_choices = self._rng.integers(len(available), size=total_samples)
        sampled = defaultdict(list)
        for task_index, task_name in enumerate(available):
            count = int(np.count_nonzero(task_choices == task_index))
            if count == 0:
                continue
            task_data = self._storage[task_name]
            indices = self._rng.integers(
                len(task_data["observations"]),
                size=count,
            )
            for key, value in task_data.items():
                sampled[key].append(value[indices])
        return {
            key: jnp.asarray(np.concatenate(values, axis=0), dtype=jnp.float32)
            for key, values in sampled.items()
        }

    def sizes(self) -> dict[str, int]:
        return {
            task_name: len(dataset["observations"])
            for task_name, dataset in self._storage.items()
        }


@dataclass
class Run:
    run_name: str
    seed: int
    data_dir: pathlib.Path
    teacher_dir: pathlib.Path
    te_dir: pathlib.Path
    env: EnvConfig
    algorithm_config: CPDDAggerConfig
    teacher_configs: dict[str, Any]
    task_embedding_config: TEConfig

    rounds_per_stage: int = 6
    on_policy_steps_per_task_per_stage: int = 60_000
    rollout_envs_per_task: int = 10
    bootstrap_teacher_steps_per_task: int = 5_000
    on_policy_fraction: float = 0.7
    replay_capacity_per_task: int = 10_000
    batch_size: int = 512
    evaluation_episodes: int = 10
    final_evaluation_episodes: int = 20
    load_task_embedder: bool = False

    def __post_init__(self) -> None:
        if len(TRAIN_ENV_LIST) != 45:
            raise ValueError("CPDDAgger currently expects the 45-task curriculum")
        if not 0.0 < self.on_policy_fraction <= 1.0:
            raise ValueError("on_policy_fraction must be in (0, 1]")
        if self.rounds_per_stage <= 0:
            raise ValueError("rounds_per_stage must be positive")
        if self.on_policy_steps_per_task_per_stage <= 0:
            raise ValueError("on_policy_steps_per_task_per_stage must be positive")
        if self.rollout_envs_per_task <= 0:
            raise ValueError("rollout_envs_per_task must be positive")
        if self.bootstrap_teacher_steps_per_task <= 0:
            raise ValueError("bootstrap_teacher_steps_per_task must be positive")
        if not isinstance(self.env, MetaworldConfig):
            raise TypeError("CPDDAgger Run currently requires MetaworldConfig")
        if self.algorithm_config.task_conditioning == "one_hot":
            if self.algorithm_config.task_context_dim != len(TRAIN_ENV_LIST):
                raise ValueError("one_hot task_context_dim must be 45")
        elif self.algorithm_config.task_conditioning == "te":
            embedding_dim = self.task_embedding_config.policy_config.embedding_dim
            if self.algorithm_config.task_context_dim != embedding_dim:
                raise ValueError(
                    "TE task_context_dim must equal TaskEmbedder embedding_dim"
                )
            if self.bootstrap_teacher_steps_per_task <= 0:
                raise ValueError("TE requires bootstrap teacher trajectories")
        elif self.algorithm_config.task_context_dim != 0:
            raise ValueError("Unconditioned baseline requires task_context_dim=0")

        get_algorithm_for_config(self.algorithm_config)
        for config in self.teacher_configs.values():
            get_algorithm_for_config(config)
        self._timestamp = str(int(time.time()))
        self._wandb_enabled = False

    def _run_dir(self) -> pathlib.Path:
        return self.data_dir.absolute() / self.run_name

    def _teacher_config(self, task_name: str):
        return self.teacher_configs.get(
            task_name,
            self.teacher_configs["DEFAULT"],
        )

    def enable_wandb(self, project: str, entity: str, **kwargs) -> None:
        self._wandb_enabled = True
        wandb.init(
            dir=str(self._run_dir()),
            project=project,
            entity=entity,
            name=f"{self.run_name}_{self.seed}_{self._timestamp}",
            config=self,
            **kwargs,
        )

    def _initialize_teachers(self) -> dict[str, Algorithm]:
        checkpointer = PyTreeCheckpointer()
        teachers = {}
        for task_id, task_name in enumerate(TRAIN_ENV_LIST):
            config = self._teacher_config(task_name)
            teacher_cls = get_algorithm_for_config(config)
            teacher_env_config = MetaworldConfig(
                env_id="MT1",
                env_name=task_name,
                terminate_on_success=False,
                use_one_hot=False,
            )
            teacher = teacher_cls.initialize(
                config,
                teacher_env_config,
                seed=self.seed + task_id,
            )
            params = checkpointer.restore(self.teacher_dir.absolute() / task_name)
            teachers[task_name] = teacher.replace(
                policy=teacher.policy.replace(params=params)
            )
        return teachers

    def _initialize_task_embedder(self) -> TE | None:
        if self.algorithm_config.task_conditioning != "te":
            return None
        embedder = TE(
            self.task_embedding_config,
            self.task_embedding_config.policy_config,
            seed=self.seed,
        )
        if not self.load_task_embedder:
            raise ValueError(
                "task_conditioning='te' requires load_task_embedder=True"
            )
        checkpoint_path = self.te_dir.absolute() / "task_embed"
        params = PyTreeCheckpointer().restore(checkpoint_path)
        embedder.params = params
        embedder.opt_state = embedder.tx.init(params)
        return embedder

    @staticmethod
    def _empty_rollout_lists() -> defaultdict[str, list]:
        return defaultdict(list)

    def _spawn_task_env(self, task_name: str, seed: int):
        return gym.make_vec(
            "Meta-World/MT1",
            env_name=task_name,
            num_envs=self.rollout_envs_per_task,
            seed=seed,
            use_one_hot=False,
            terminate_on_success=False,
            max_episode_steps=self.env.max_episode_steps,
            vectorization_mode="async",
            reward_function_version=self.env.reward_func_version,
            num_goals=self.env.num_goals,
            reward_normalization_method=self.env.reward_normalization_method,
            normalize_observations=self.env.normalize_observations,
        )

    def _collect_teacher_rollout(
        self,
        task_name: str,
        teacher: Algorithm,
        num_steps: int,
    ) -> tuple[dict[str, jax.Array], Algorithm, list[float]]:
        env = self._spawn_task_env(
            task_name,
            seed=self.seed + TRAIN_ENV_LIST.index(task_name),
        )
        obs, _ = env.reset()
        num_envs = self.rollout_envs_per_task
        per_env_data = [self._empty_rollout_lists() for _ in range(num_envs)]
        episode_success = np.zeros(num_envs, dtype=bool)
        completed_successes: list[float] = []
        key = teacher.key
        collected = 0
        while collected < num_steps:
            action, teacher_mean, teacher_std, key = _sample_teacher(
                teacher.policy,
                jnp.asarray(obs, dtype=jnp.float32),
                key,
            )
            action, teacher_mean, teacher_std = jax.device_get(
                (action, teacher_mean, teacher_std)
            )
            next_obs, reward, terminated, truncated, info = env.step(
                np.asarray(action)
            )
            done = np.logical_or(terminated, truncated)
            successes = np.asarray(
                info.get("success", np.zeros(num_envs)),
                dtype=bool,
            ).reshape(-1)
            episode_success |= successes
            take = min(num_envs, num_steps - collected)
            for env_index in range(take):
                data = per_env_data[env_index]
                data["raw_observations"].append(np.asarray(obs[env_index]))
                data["teacher_means"].append(np.asarray(teacher_mean[env_index]))
                data["teacher_stds"].append(np.asarray(teacher_std[env_index]))
                data["rewards"].append(float(reward[env_index]))
                data["dones"].append(bool(done[env_index]))
            for env_index in np.flatnonzero(done):
                completed_successes.append(float(episode_success[env_index]))
                episode_success[env_index] = False
            obs = next_obs
            collected += take
        env.close()
        if not completed_successes:
            completed_successes.extend(episode_success.astype(float).tolist())
        combined = {
            field: jnp.asarray(np.concatenate([
                np.stack(data[field])
                for data in per_env_data
                if data[field]
            ], axis=0))
            for field in (
                "raw_observations",
                "teacher_means",
                "teacher_stds",
                "rewards",
                "dones",
            )
        }
        return combined, teacher.replace(key=key), completed_successes

    def _collect_student_rollout(
        self,
        task_name: str,
        student: CPDDAgger,
        teacher: Algorithm,
        task_context: jax.Array,
        num_steps: int,
        round_index: int,
    ) -> tuple[dict[str, jax.Array], CPDDAgger]:
        env = self._spawn_task_env(
            task_name,
            seed=(
                self.seed + 10_000 + 100 * round_index
                + TRAIN_ENV_LIST.index(task_name)
            ),
        )
        obs, _ = env.reset()
        data = self._empty_rollout_lists()
        current_student = student
        collected = 0
        while collected < num_steps:
            teacher_mean, teacher_std = _teacher_moments(
                teacher.policy,
                jnp.asarray(obs, dtype=jnp.float32),
            )
            conditioned_obs = self._condition_observations(
                jnp.asarray(obs),
                task_context,
            )
            current_student, action = current_student.sample_action(conditioned_obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = np.logical_or(terminated, truncated)
            teacher_mean, teacher_std = jax.device_get(
                (teacher_mean, teacher_std)
            )
            take = min(self.rollout_envs_per_task, num_steps - collected)
            data["observations"].append(np.asarray(conditioned_obs[:take]))
            data["teacher_means"].append(np.asarray(teacher_mean[:take]))
            data["teacher_stds"].append(np.asarray(teacher_std[:take]))
            data["rewards"].append(np.asarray(reward[:take]))
            data["dones"].append(np.asarray(done[:take]))
            obs = next_obs
            collected += take
        env.close()
        return {
            key: jnp.asarray(np.concatenate(values, axis=0))
            for key, values in data.items()
        }, current_student

    def _task_context_from_teacher_rollout(
        self,
        task_name: str,
        rollout: dict[str, jax.Array],
        task_embedder: TE | None,
    ) -> jax.Array:
        mode = self.algorithm_config.task_conditioning
        if mode == "none":
            return jnp.zeros((0,), dtype=jnp.float32)
        if mode == "one_hot":
            return jax.nn.one_hot(
                TRAIN_ENV_LIST.index(task_name),
                len(TRAIN_ENV_LIST),
                dtype=jnp.float32,
            )
        assert task_embedder is not None
        trajectories = self._split_trajectories(rollout)
        embeddings = []
        for trajectory in trajectories[:10]:
            te_trajectory = {
                "observations": trajectory["raw_observations"][:, None, :],
                "action_means": trajectory["teacher_means"][:, None, :],
                "rewards": trajectory["rewards"],
                "task_id": TRAIN_ENV_LIST.index(task_name),
            }
            embeddings.append(task_embedder.get_embedding(te_trajectory))
        if not embeddings:
            raise ValueError(f"No complete trajectory available for TE task {task_name}")
        context = jnp.mean(jnp.stack(embeddings), axis=0)
        return context / (jnp.linalg.norm(context) + 1e-8)

    @staticmethod
    def _split_trajectories(
        rollout: dict[str, jax.Array],
    ) -> list[dict[str, jax.Array]]:
        dones = np.asarray(rollout["dones"]).reshape(-1).astype(bool)
        ends = (np.flatnonzero(dones) + 1).tolist()
        if not ends or ends[-1] != len(dones):
            ends.append(len(dones))
        trajectories = []
        start = 0
        for end in ends:
            if end > start:
                trajectories.append({
                    key: value[start:end]
                    for key, value in rollout.items()
                })
            start = end
        return trajectories

    @staticmethod
    def _condition_observations(
        observations: jax.Array,
        task_context: jax.Array,
    ) -> jax.Array:
        observations = jnp.asarray(observations, dtype=jnp.float32)
        if task_context.shape[0] == 0:
            return observations
        contexts = jnp.broadcast_to(
            task_context[None, :],
            (observations.shape[0], task_context.shape[0]),
        )
        return jnp.concatenate([observations, contexts], axis=-1)

    def _condition_teacher_dataset(
        self,
        rollout: dict[str, jax.Array],
        task_context: jax.Array,
    ) -> dict[str, jax.Array]:
        return {
            "observations": self._condition_observations(
                rollout["raw_observations"],
                task_context,
            ),
            "teacher_means": rollout["teacher_means"],
            "teacher_stds": rollout["teacher_stds"],
        }

    @staticmethod
    def _merge_datasets(
        on_policy: dict[str, jax.Array],
        replay: dict[str, jax.Array] | None,
    ) -> dict[str, jax.Array]:
        if replay is None:
            return {
                key: on_policy[key]
                for key in ("observations", "teacher_means", "teacher_stds")
            }
        return {
            key: jnp.concatenate([on_policy[key], replay[key]], axis=0)
            for key in ("observations", "teacher_means", "teacher_stds")
        }

    @staticmethod
    def _concatenate_task_data(
        datasets: list[dict[str, jax.Array]],
    ) -> dict[str, jax.Array]:
        return {
            key: jnp.concatenate([dataset[key] for dataset in datasets], axis=0)
            for key in datasets[0]
        }

    def _evaluate(
        self,
        student: CPDDAgger,
        tasks: list[str],
        task_contexts: dict[str, jax.Array],
        seed: int,
        episodes: int,
    ) -> tuple[CPDDAgger, float, dict[str, float]]:
        contexts = jnp.stack([task_contexts[task] for task in tasks])
        student = student.set_eval_task_contexts(contexts)
        env_config = MetaworldConfig(
            env_id="custom-mt-envs",
            terminate_on_success=False,
            use_one_hot=False,
            envs_list=tasks,
        )
        env = env_config.spawn(seed=seed)
        mean_success, _, per_task = env_config.evaluate(
            env,
            student,
            num_episodes=episodes,
        )
        env.close()
        return student, float(mean_success), per_task

    def _save_student(self, student: CPDDAgger, name: str) -> None:
        path = self._run_dir() / name
        if path.exists():
            shutil.rmtree(path)
        PyTreeCheckpointer().save(path.absolute(), student.policy.params)

    def _load_student(self, student: CPDDAgger, name: str) -> CPDDAgger:
        params = PyTreeCheckpointer().restore((self._run_dir() / name).absolute())
        return student.replace(policy=student.policy.replace(params=params))

    def start(self) -> None:
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError(f"No accelerator found. Devices: {jax.devices()}")
        random.seed(self.seed)
        np.random.seed(self.seed)
        self._run_dir().mkdir(parents=True, exist_ok=True)

        student = CPDDAgger.initialize(
            self.algorithm_config,
            self.env,
            seed=self.seed,
        )
        teachers = self._initialize_teachers()
        task_embedder = self._initialize_task_embedder()
        replay = FixedTaskReplayBuffer(
            self.replay_capacity_per_task,
            seed=self.seed,
        )
        task_contexts: dict[str, jax.Array] = {}
        stages = [
            TRAIN_ENV_LIST[start:start + 5]
            for start in range(0, len(TRAIN_ENV_LIST), 5)
        ]
        metadata = {
            "stage_tasks": {
                f"stage{index + 1}": tasks
                for index, tasks in enumerate(stages)
            },
            "task_conditioning": self.algorithm_config.task_conditioning,
            "loss_type": self.algorithm_config.loss_type,
            "on_policy_steps_per_task_per_stage": (
                self.on_policy_steps_per_task_per_stage
            ),
            "rollout_envs_per_task": self.rollout_envs_per_task,
        }

        seen_tasks: list[str] = []
        baseline_success: dict[str, float] = {}
        environment_steps = 0
        teacher_environment_steps = 0
        on_policy_environment_steps = 0
        for stage_index, current_tasks in enumerate(stages):
            print(
                f"\n========== CPDDAgger Stage {stage_index + 1}/{len(stages)} "
                f"{current_tasks} =========="
            )
            for task_name in current_tasks:
                (
                    bootstrap,
                    teachers[task_name],
                    teacher_episode_successes,
                ) = self._collect_teacher_rollout(
                    task_name,
                    teachers[task_name],
                    self.bootstrap_teacher_steps_per_task,
                )
                bootstrap_steps = len(bootstrap["raw_observations"])
                environment_steps += bootstrap_steps
                teacher_environment_steps += bootstrap_steps
                baseline_success[task_name] = float(
                    np.mean(teacher_episode_successes)
                )
                context = self._task_context_from_teacher_rollout(
                    task_name,
                    bootstrap,
                    task_embedder,
                )
                task_contexts[task_name] = context
                replay.add(
                    task_name,
                    self._condition_teacher_dataset(bootstrap, context),
                )
                seen_tasks.append(task_name)

            best_score = -np.inf
            for round_index in range(self.rounds_per_stage):
                steps_this_round = (
                    self.on_policy_steps_per_task_per_stage
                    // self.rounds_per_stage
                )
                if (
                    round_index
                    < self.on_policy_steps_per_task_per_stage
                    % self.rounds_per_stage
                ):
                    steps_this_round += 1
                on_policy_datasets = []
                per_task_on_policy = {}
                for task_name in current_tasks:
                    dataset, student = self._collect_student_rollout(
                        task_name,
                        student,
                        teachers[task_name],
                        task_contexts[task_name],
                        steps_this_round,
                        round_index=stage_index * self.rounds_per_stage + round_index,
                    )
                    per_task_on_policy[task_name] = dataset
                    on_policy_datasets.append({
                        key: dataset[key]
                        for key in ("observations", "teacher_means", "teacher_stds")
                    })
                on_policy = self._concatenate_task_data(on_policy_datasets)
                collected_steps = len(on_policy["observations"])
                environment_steps += collected_steps
                on_policy_environment_steps += collected_steps
                replay_samples = int(
                    len(on_policy["observations"])
                    * (1.0 - self.on_policy_fraction)
                    / self.on_policy_fraction
                )
                replay_batch = replay.sample(replay_samples, seen_tasks)
                training_data = self._merge_datasets(on_policy, replay_batch)
                student, logs = student.distill_update(
                    training_data,
                    batch_size=self.batch_size,
                    wandb_enabled=self._wandb_enabled,
                )
                for task_name, dataset in per_task_on_policy.items():
                    replay.add(task_name, dataset)

                student, current_success, _ = self._evaluate(
                    student,
                    current_tasks,
                    task_contexts,
                    seed=self.seed + 20_000 + stage_index * 100 + round_index,
                    episodes=self.evaluation_episodes,
                )
                previous_tasks = seen_tasks[:-len(current_tasks)]
                previous_success = 0.0
                if previous_tasks:
                    student, previous_success, _ = self._evaluate(
                        student,
                        previous_tasks,
                        task_contexts,
                        seed=self.seed + 30_000 + stage_index * 100 + round_index,
                        episodes=self.evaluation_episodes,
                    )
                avg_baseline = float(np.mean([
                    baseline_success[task_name]
                    for task_name in current_tasks
                ]))
                avg_ratio = (
                    current_success / avg_baseline
                    if avg_baseline > 0.0
                    else 0.0
                )
                total_score = (
                    current_success + stage_index * previous_success
                ) / (stage_index + 1)
                print(
                    f"Round {round_index + 1}: current={current_success:.3f}, "
                    f"teacher={avg_baseline:.3f}, ratio={avg_ratio:.3f}, "
                    f"previous={previous_success:.3f}, "
                    f"score={total_score:.3f}, env_steps={environment_steps}, "
                    f"loss={logs['losses/total']:.6f}"
                )
                if total_score > best_score:
                    best_score = total_score
                    self._save_student(
                        student,
                        f"stage_{stage_index + 1}_best_ckpt",
                    )
                if self._wandb_enabled:
                    wandb.log({
                        **logs,
                        "score/avg_current": current_success,
                        "score/avg_ratio": avg_ratio,
                        "score/total_score": total_score,
                        "score/avg_previous": previous_success,
                        "data/stage": stage_index + 1,
                        "data/round": round_index + 1,
                        "data/environment_steps": environment_steps,
                        "data/on_policy_environment_steps": (
                            on_policy_environment_steps
                        ),
                        "data/teacher_environment_steps": (
                            teacher_environment_steps
                        ),
                        "data/on_policy_samples": collected_steps,
                        "data/replay_samples": replay_samples,
                        "optimization/gradient_steps": student.stats[
                            "gradient_steps"
                        ],
                    }, step=environment_steps)

            student = self._load_student(
                student,
                f"stage_{stage_index + 1}_best_ckpt",
            )
            metadata["completed_stages"] = stage_index + 1
            metadata["replay_sizes"] = replay.sizes()
            metadata["teacher_success_rates"] = baseline_success
            metadata["environment_steps"] = environment_steps
            metadata["on_policy_environment_steps"] = on_policy_environment_steps
            metadata["teacher_environment_steps"] = teacher_environment_steps
            metadata["task_contexts"] = {
                task: np.asarray(context).tolist()
                for task, context in task_contexts.items()
            }
            with open(self._run_dir() / "stages_meta.json", "w") as file:
                json.dump(metadata, file, indent=2)

        student, final_success, final_per_task = self._evaluate(
            student,
            list(TRAIN_ENV_LIST),
            task_contexts,
            seed=self.seed + 40_000,
            episodes=self.final_evaluation_episodes,
        )
        print(f"Final 45-task success: {final_success:.4f}")
        if self._wandb_enabled:
            wandb.log({
                "final/mean_success": final_success,
                **{
                    f"final/{task_name}": success
                    for task_name, success in final_per_task.items()
                },
            }, step=environment_steps)
            wandb.finish()
