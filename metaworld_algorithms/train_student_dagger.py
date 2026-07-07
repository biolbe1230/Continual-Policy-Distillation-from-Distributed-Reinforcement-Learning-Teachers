"""Nine-stage orchestration for continual DAgger policy distillation."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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
from orbax.checkpoint import PyTreeCheckpointer
import wandb

from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import (
    Algorithm,
    CPDDAgger,
    CPDDAggerConfig,
    get_algorithm_for_config,
)
from metaworld_algorithms.rl.algorithms.cpd_dagger import (
    CPDDAggerTrainingConfig,
    DAggerStageContext,
)
from metaworld_algorithms.train_student import TRAIN_ENV_LIST


class TaskReplayBuffer:
    """Persistent, fixed-capacity replay with task-balanced sampling.

    A task stops changing after its stage has finished, so its stored samples
    remain available with probability one in all later stages. Sampling first
    chooses a task uniformly and then a transition uniformly within that task.
    """

    _FIELDS = (
        "observations",
        "teacher_means",
        "teacher_stds",
        "task_ids",
    )

    def __init__(self, capacity_per_task: int, seed: int):
        if capacity_per_task <= 0:
            raise ValueError("capacity_per_task must be positive")
        self.capacity_per_task = capacity_per_task
        self._storage: dict[str, dict[str, np.ndarray]] = {}
        self._rng = np.random.default_rng(seed)

    def add(self, task_name: str, dataset: dict[str, Any]) -> None:
        incoming = {
            field: np.asarray(dataset[field])
            for field in self._FIELDS
        }
        lengths = {len(value) for value in incoming.values()}
        if len(lengths) != 1:
            raise ValueError(
                f"Replay fields have different lengths for {task_name}: "
                f"{lengths}"
            )
        if not lengths or next(iter(lengths)) == 0:
            return
        if task_name in self._storage:
            incoming = {
                field: np.concatenate(
                    [self._storage[task_name][field], value],
                    axis=0,
                )
                for field, value in incoming.items()
            }
        self._storage[task_name] = {
            field: value[-self.capacity_per_task:]
            for field, value in incoming.items()
        }

    def sample(
        self,
        total_samples: int,
        task_names: list[str],
    ) -> dict[str, np.ndarray] | None:
        available = [
            task_name
            for task_name in task_names
            if task_name in self._storage
            and len(self._storage[task_name]["observations"]) > 0
        ]
        if total_samples <= 0 or not available:
            return None

        task_choices = self._rng.integers(
            len(available),
            size=total_samples,
        )
        sampled: dict[str, list[np.ndarray]] = defaultdict(list)
        for task_index, task_name in enumerate(available):
            count = int(np.count_nonzero(task_choices == task_index))
            if count == 0:
                continue
            task_data = self._storage[task_name]
            indices = self._rng.integers(
                len(task_data["observations"]),
                size=count,
            )
            for field in self._FIELDS:
                sampled[field].append(task_data[field][indices])
        return {
            field: np.concatenate(values, axis=0)
            for field, values in sampled.items()
        }

    def sizes(self) -> dict[str, int]:
        return {
            task: len(dataset["observations"])
            for task, dataset in self._storage.items()
        }

    def total_size(self) -> int:
        return sum(self.sizes().values())


class StageEnvironmentPool:
    """One parallel MT1 vector environment for each task in a stage.

    Keeping observations keyed by task makes the state-to-teacher mapping
    explicit. The student sees one concatenated batch, while each slice is
    labeled only by the teacher with the same task key.
    """

    def __init__(
        self,
        task_names: list[str],
        num_envs_per_task: int,
        env_config: MetaworldConfig,
        seed: int,
    ):
        if num_envs_per_task <= 0:
            raise ValueError("num_envs_per_task must be positive")
        self.task_names = list(task_names)
        self.num_envs_per_task = num_envs_per_task
        self._executor = ThreadPoolExecutor(max_workers=len(task_names))
        self._envs = {
            task_name: gym.make_vec(
                "Meta-World/MT1",
                env_name=task_name,
                num_envs=num_envs_per_task,
                seed=seed + TRAIN_ENV_LIST.index(task_name),
                use_one_hot=False,
                terminate_on_success=False,
                max_episode_steps=env_config.max_episode_steps,
                vectorization_mode="async",
                reward_function_version=env_config.reward_func_version,
                num_goals=env_config.num_goals,
                reward_normalization_method=(
                    env_config.reward_normalization_method
                ),
                normalize_observations=env_config.normalize_observations,
            )
            for task_name in task_names
        }

    def reset(self) -> dict[str, np.ndarray]:
        futures = {
            task_name: self._executor.submit(env.reset)
            for task_name, env in self._envs.items()
        }
        return {
            task_name: np.asarray(future.result()[0])
            for task_name, future in futures.items()
        }

    def step(
        self,
        actions: dict[str, np.ndarray],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, dict],
    ]:
        next_observations = {}
        rewards = {}
        dones = {}
        infos = {}
        futures = {
            task_name: self._executor.submit(
                self._envs[task_name].step,
                actions[task_name],
            )
            for task_name in self.task_names
        }
        for task_name, future in futures.items():
            (
                next_observation,
                reward,
                terminated,
                truncated,
                info,
            ) = future.result()
            next_observations[task_name] = np.asarray(next_observation)
            rewards[task_name] = np.asarray(reward)
            dones[task_name] = np.logical_or(terminated, truncated)
            infos[task_name] = info
        return next_observations, rewards, dones, infos

    def close(self) -> None:
        for env in self._envs.values():
            env.close()
        self._executor.shutdown()


@dataclass
class Run:
    run_name: str
    seed: int
    data_dir: pathlib.Path
    teacher_dir: pathlib.Path
    env: EnvConfig
    algorithm_config: CPDDAggerConfig
    training_config: CPDDAggerTrainingConfig
    teacher_configs: dict[str, Any]

    rollout_envs_per_task: int = 4
    replay_capacity_per_task: int = 20_000
    experts_per_stage: int = 2
    teacher_evaluation_episodes: int = 20
    evaluation_episodes: int = 10
    final_evaluation_episodes: int = 20

    def __post_init__(self) -> None:
        if len(TRAIN_ENV_LIST) != 45:
            raise ValueError("The DAgger curriculum must contain 45 tasks")
        if not isinstance(self.env, MetaworldConfig):
            raise TypeError("CPDDAgger requires MetaworldConfig")
        if self.algorithm_config.use_task_one_hot:
            if self.algorithm_config.task_one_hot_dim != len(TRAIN_ENV_LIST):
                raise ValueError("task_one_hot_dim must be 45")
        if self.training_config.total_steps % 5 != 0:
            raise ValueError("total_steps must be divisible by five tasks")
        get_algorithm_for_config(self.algorithm_config)
        for teacher_config in self.teacher_configs.values():
            get_algorithm_for_config(teacher_config)
        self._timestamp = str(int(time.time()))
        self._wandb_enabled = False
        self._evaluation_counter = 0
        self._evaluation_cache = {}

    def _run_dir(self) -> pathlib.Path:
        return self.data_dir.absolute() / self.run_name

    def enable_wandb(self, project: str, entity: str, **kwargs) -> None:
        self._wandb_enabled = True
        self._run_dir().mkdir(parents=True, exist_ok=True)
        wandb.init(
            dir=str(self._run_dir()),
            project=project,
            entity=entity,
            name=f"{self.run_name}_{self.seed}_{self._timestamp}",
            config=self,
            **kwargs,
        )

    def _teacher_config(self, task_name: str):
        return self.teacher_configs.get(
            task_name,
            self.teacher_configs["DEFAULT"],
        )

    def _initialize_teachers(self) -> dict[str, Algorithm]:
        checkpointer = PyTreeCheckpointer()
        teachers = {}
        for task_id, task_name in enumerate(TRAIN_ENV_LIST):
            config = self._teacher_config(task_name)
            teacher_class = get_algorithm_for_config(config)
            teacher_env_config = MetaworldConfig(
                env_id="MT1",
                env_name=task_name,
                terminate_on_success=False,
                use_one_hot=False,
            )
            teacher = teacher_class.initialize(
                config,
                teacher_env_config,
                seed=self.seed + task_id,
            )
            parameters = checkpointer.restore(
                self.teacher_dir.absolute() / task_name
            )
            teachers[task_name] = teacher.replace(
                policy=teacher.policy.replace(params=parameters)
            )
        return teachers

    def _evaluate_teachers(
        self,
        teachers: dict[str, Algorithm],
    ) -> dict[str, float]:
        baselines = {}
        print("\n========== Evaluating teacher baselines ==========")
        for task_id, task_name in enumerate(TRAIN_ENV_LIST):
            env_config = MetaworldConfig(
                env_id="MT1",
                env_name=task_name,
                terminate_on_success=True,
                use_one_hot=False,
            )
            env = env_config.spawn(seed=self.seed + 1_000 + task_id)
            mean_success, _, _ = env_config.evaluate(
                env,
                teachers[task_name],
                num_episodes=self.teacher_evaluation_episodes,
            )
            env.close()
            baselines[task_name] = float(mean_success)
            print(f"{task_name}: {mean_success:.3f}")
        if self._wandb_enabled:
            wandb.config.update(
                {"teacher_baselines": baselines},
                allow_val_change=True,
            )
        return baselines

    def _evaluate_student(
        self,
        student: CPDDAgger,
        task_names: list[str],
        episodes: int | None = None,
    ) -> tuple[CPDDAgger, float, dict[str, float]]:
        if episodes is None:
            episodes = self.evaluation_episodes
        cache_key = (
            student.stats.get("gradient_steps", 0),
            tuple(task_names),
            episodes,
        )
        cached = self._evaluation_cache.get(cache_key)
        if cached is not None:
            score, per_task = cached
            task_ids = [
                TRAIN_ENV_LIST.index(task_name)
                for task_name in task_names
            ]
            return student.set_eval_task_ids(jnp.asarray(task_ids)), score, per_task

        task_ids = [
            TRAIN_ENV_LIST.index(task_name)
            for task_name in task_names
        ]
        student = student.set_eval_task_ids(jnp.asarray(task_ids))
        env_config = MetaworldConfig(
            env_id="custom-mt-envs",
            terminate_on_success=True,
            use_one_hot=False,
            envs_list=list(task_names),
        )
        env = env_config.spawn(
            seed=self.seed + 20_000 + self._evaluation_counter
        )
        self._evaluation_counter += 1
        mean_success, _, per_task = env_config.evaluate(
            env,
            student,
            num_episodes=episodes,
        )
        env.close()
        result = (
            float(mean_success),
            {
                task_name: float(success)
                for task_name, success in per_task.items()
            },
        )
        self._evaluation_cache[cache_key] = result
        return student, result[0], result[1]

    def _checkpoint_path(self, stage_index: int) -> pathlib.Path:
        return self._run_dir() / f"stage_{stage_index + 1}_best_ckpt"

    def _save_stage_checkpoint(
        self,
        student: CPDDAgger,
        stage_index: int,
        score: float,
    ) -> None:
        path = self._checkpoint_path(stage_index)
        if path.exists():
            shutil.rmtree(path)
        PyTreeCheckpointer().save(path.absolute(), student.policy.params)
        with open(
            self._run_dir() / f"stage_{stage_index + 1}_best_score.json",
            "w",
        ) as file:
            json.dump({"score": score}, file)

    def _load_stage_checkpoint(
        self,
        student: CPDDAgger,
        stage_index: int,
    ) -> CPDDAgger:
        parameters = PyTreeCheckpointer().restore(
            self._checkpoint_path(stage_index).absolute()
        )
        return student.replace_policy_params(
            parameters,
            reset_optimizer=True,
        )

    def _write_metadata(
        self,
        completed_stages: int,
        stages: list[list[str]],
        student: CPDDAgger,
        replay: TaskReplayBuffer,
        baselines: dict[str, float],
        experts_added: list[int],
    ) -> None:
        metadata = {
            "completed_stages": completed_stages,
            "stage_tasks": {
                f"stage{index + 1}": tasks
                for index, tasks in enumerate(stages)
            },
            "teacher_success_rates": baselines,
            "replay_sizes": replay.sizes(),
            "experts_added": experts_added,
            "num_experts": student.num_experts,
            "environment_steps": student.stats.get(
                "environment_steps",
                0,
            ),
            "gradient_steps": student.stats.get("gradient_steps", 0),
            "use_task_one_hot": self.algorithm_config.use_task_one_hot,
        }
        with open(self._run_dir() / "stages_meta.json", "w") as file:
            json.dump(metadata, file, indent=2)

    def start(self) -> None:
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError(f"No accelerator found: {jax.devices()}")
        random.seed(self.seed)
        np.random.seed(self.seed)
        self._run_dir().mkdir(parents=True, exist_ok=True)

        student = CPDDAgger.initialize(
            self.algorithm_config,
            self.env,
            seed=self.seed,
        )
        teachers = self._initialize_teachers()
        teacher_baselines = self._evaluate_teachers(teachers)
        replay = TaskReplayBuffer(
            self.replay_capacity_per_task,
            seed=self.seed,
        )
        stages = [
            TRAIN_ENV_LIST[start:start + 5]
            for start in range(0, len(TRAIN_ENV_LIST), 5)
        ]
        seen_tasks: list[str] = []
        experts_added: list[int] = []
        step_offset = 0

        for stage_index, current_tasks in enumerate(stages):
            print(
                f"\n========== CPDDAgger Stage "
                f"{stage_index + 1}/{len(stages)}: {current_tasks} =========="
            )
            seen_tasks.extend(current_tasks)
            if stage_index > 0 and self.experts_per_stage > 0:
                old_count = student.num_experts
                student = student.expand_experts(self.experts_per_stage)
                experts_added.append(self.experts_per_stage)
                print(
                    f"Expanded experts: {old_count} -> {student.num_experts}; "
                    "warm-up trains new experts and their router columns only."
                )
            else:
                student = student.set_trainable_parameters("all")
                experts_added.append(0)

            self._evaluation_cache.clear()
            pool = StageEnvironmentPool(
                current_tasks,
                self.rollout_envs_per_task,
                self.env,
                seed=self.seed + 100_000 * stage_index,
            )
            context = DAggerStageContext(
                task_names=list(current_tasks),
                seen_tasks=list(seen_tasks),
                teachers=teachers,
                teacher_baselines=teacher_baselines,
                replay_buffer=replay,
                stage_index=stage_index,
                total_stages=len(stages),
                step_offset=step_offset,
                evaluation_fn=self._evaluate_student,
                checkpoint_fn=lambda model, score, index=stage_index: (
                    self._save_stage_checkpoint(model, index, score)
                ),
            )
            try:
                student = student.train(
                    self.training_config,
                    pool,
                    self.env,
                    seed=self.seed + stage_index,
                    track=self._wandb_enabled,
                    stage_context=context,
                )
            finally:
                pool.close()

            student = self._load_stage_checkpoint(student, stage_index)
            step_offset += self.training_config.total_steps
            stats = dict(student.stats)
            stats["environment_steps"] = step_offset
            student = student.replace(stats=stats)
            self._write_metadata(
                stage_index + 1,
                stages,
                student,
                replay,
                teacher_baselines,
                experts_added,
            )

        self._evaluation_cache.clear()
        student, final_score, final_per_task = self._evaluate_student(
            student,
            list(TRAIN_ENV_LIST),
            episodes=self.final_evaluation_episodes,
        )
        print(f"Final 45-task success: {final_score:.4f}")
        final_path = self._run_dir() / "final_ckpt"
        if final_path.exists():
            shutil.rmtree(final_path)
        PyTreeCheckpointer().save(final_path.absolute(), student.policy.params)
        if self._wandb_enabled:
            wandb.log(
                {
                    "evaluation/final_score": final_score,
                    "charts/stage": len(stages),
                    "charts/total_steps": step_offset,
                    **{
                        f"evaluation/final/{task}": score
                        for task, score in final_per_task.items()
                    },
                },
                # The last stage evaluation already used ``step_offset``.
                step=step_offset + 1,
            )
            wandb.finish()
