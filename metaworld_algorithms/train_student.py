"""
This script is used for testing distillation.
If you save workers' params, then you can use this to directly distill a central model.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import re
import json
import enum
import importlib
import contextlib
import matplotlib.pyplot as plt
import seaborn as sns
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import wandb
import shutil
import time
import random
import pathlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from orbax.checkpoint import PyTreeCheckpointer
from jaxtyping import Array
from dataclasses import dataclass, fields, is_dataclass
from typing import List, Optional, Tuple, Self
from queue import PriorityQueue
from collections import defaultdict

from metaworld.policies import ENV_POLICY_MAP
from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.envs import MetaworldConfig
from gymnasium.vector.vector_env import AutoresetMode
from metaworld_algorithms.config.rl import AlgorithmConfig, OffPolicyTrainingConfig
from metaworld_algorithms.types import CheckpointMetadata, GymVectorEnv, METAWORLD_ENV_NAMES
from metaworld_algorithms.rl.algorithms import (
    get_algorithm_for_config, 
    Algorithm, 
    CPD, CPDConfig,
    WorkerPPO, WorkerPPOConfig,
    TE, TEConfig,
)
from metaworld_algorithms.types import ENCODERS,ENVLIST
# from sklearn.decomposition import PCA
# from sklearn.cluster import KMeans
# from sklearn.metrics.pairwise import rbf_kernel
from .distribute_run import Worker, WorkerStatus

_EVAL_CONTEXT: dict = {}
_EVAL_DEVICE_ID: int | None = None


def _serialize_eval_value(value):
    if isinstance(value, enum.Enum):
        return {
            "__kind__": "enum",
            "module": value.__class__.__module__,
            "class": value.__class__.__qualname__,
            "name": value.name,
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "__kind__": "dataclass",
            "module": value.__class__.__module__,
            "class": value.__class__.__qualname__,
            "fields": {
                field.name: _serialize_eval_value(getattr(value, field.name))
                for field in fields(value)
            },
        }
    if isinstance(value, dict):
        return {
            "__kind__": "dict",
            "items": [
                (_serialize_eval_value(key), _serialize_eval_value(item_value))
                for key, item_value in value.items()
            ],
        }
    if isinstance(value, list):
        return {
            "__kind__": "list",
            "items": [_serialize_eval_value(item) for item in value],
        }
    if isinstance(value, tuple):
        return {
            "__kind__": "tuple",
            "items": [_serialize_eval_value(item) for item in value],
        }
    return value


def _resolve_qualname(module_name: str, qualname: str):
    obj = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def _deserialize_eval_value(value):
    if not isinstance(value, dict) or "__kind__" not in value:
        return value
    kind = value["__kind__"]
    if kind == "enum":
        enum_cls = _resolve_qualname(value["module"], value["class"])
        return enum_cls[value["name"]]
    if kind == "dataclass":
        cls = _resolve_qualname(value["module"], value["class"])
        kwargs = {
            key: _deserialize_eval_value(item_value)
            for key, item_value in value["fields"].items()
        }
        return cls(**kwargs)
    if kind == "dict":
        return {
            _deserialize_eval_value(key): _deserialize_eval_value(item_value)
            for key, item_value in value["items"]
        }
    if kind == "list":
        return [_deserialize_eval_value(item) for item in value["items"]]
    if kind == "tuple":
        return tuple(_deserialize_eval_value(item) for item in value["items"])
    return value


def _init_eval_worker(context: dict) -> None:
    global _EVAL_CONTEXT, _EVAL_DEVICE_ID
    _EVAL_CONTEXT = _deserialize_eval_value(context)
    num_devices = max(1, int(_EVAL_CONTEXT.get("num_devices", 1)))
    process_identity = mp.current_process()._identity
    _EVAL_DEVICE_ID = (
        (process_identity[0] - 1) % num_devices
        if process_identity and num_devices > 1
        else 0
    )

@dataclass
class Run:
    run_name: str
    seed: int
    data_dir: pathlib.Path
    teacher_dir: pathlib.Path
    te_dir: pathlib.Path

    env: EnvConfig
    central_algorithm_config: AlgorithmConfig
    test_worker_config : AlgorithmConfig
    task_embedding_config: TEConfig
    teacher_configs: dict[str, AlgorithmConfig] | None = None
    # 主模型参数更新队列
    update_queue: PriorityQueue = PriorityQueue()

    load_pretrained: bool = False
    load_task_embedder: bool = False
    load_cm_path: Optional[pathlib.Path] = None
    
    distill_batch_size: int = 256  # 每次蒸馏的批次大小
    distill_num_epochs: int =  8   # 蒸馏的 epoch 数
    num_steps: int = 16384         # 每个worker收集的数据量
    use_te: bool = False
    distill_total_steps: int = 2_000
    log_frequency: int = 100
    eval_frequency: int = 500
    eval_num_episodes: int = 10
    train_eval_num_episodes: Optional[int] = None
    stage_transfer_eval_num_episodes: Optional[int] = None
    stage_transfer_record_expert_assignments: bool = False
    eval_terminate_on_success: bool = False
    plateau_threshold: float = 1e-5
    plateau_patience: int = 3
    disable_param_freeze: bool = False
    max_collect_devices: int = 1
    collect_workers_per_device: int = 1

    # Resume params
    resume: bool = False
    resume_stage: Optional[int] = None
    resume_load_cka_state: bool = True

    # Replay params
    use_replay: bool = True
    replay_ratio: float = 0.05
    replay_merge_ratio: float = 1.0

    # expand expert params
    use_expand: bool = True
    num_experts_to_add: int = 2
    max_experts: int = 16
    
    def __post_init__(self) -> None:
        self._timestamp = str(int(time.time()))
        self._wandb_enabled = False
        if isinstance(self.central_algorithm_config, CPDConfig):
            if self.use_te != self.central_algorithm_config.use_te:
                raise ValueError(
                    "Run.use_te and CPDConfig.use_te must be identical; otherwise "
                    "the collected observation size and policy input size diverge. "
                    f"Got Run.use_te={self.use_te}, "
                    f"CPDConfig.use_te={self.central_algorithm_config.use_te}."
                )
            if self.use_te:
                embedding_dim = (
                    self.task_embedding_config.policy_config.embedding_dim
                )
                if self.central_algorithm_config.te_len != embedding_dim:
                    raise ValueError(
                        "CPDConfig.te_len must match the task embedder output: "
                        f"{self.central_algorithm_config.te_len} != {embedding_dim}"
                    )
            if (
                self.central_algorithm_config.use_te
                and self.central_algorithm_config.use_task_one_hot
            ):
                raise ValueError(
                    "Task embedding and task one-hot conditioning are mutually "
                    "exclusive in the current student input pipeline."
                )
        get_algorithm_for_config(self.test_worker_config)
        if self.teacher_configs is not None:
            for teacher_config in self.teacher_configs.values():
                get_algorithm_for_config(teacher_config)

    def _get_data_dir(self) -> pathlib.Path:
        return self.data_dir.absolute() / self.run_name

    def _get_stage_meta_path(self) -> pathlib.Path:
        return self._get_data_dir() / "stages_meta.json"

    def _get_cka_state_dir(self) -> pathlib.Path:
        return self._get_data_dir() / "cka_state"
    
    def _get_teacher_dir(self) -> pathlib.Path:
        return self.teacher_dir.absolute()
    
    def _get_te_dir(self) -> pathlib.Path:
        return self.te_dir.absolute() / "task_embed"

    def _get_teacher_config(self, task_name: str) -> AlgorithmConfig:
        if self.teacher_configs is None:
            return self.test_worker_config
        return self.teacher_configs.get(
            task_name,
            self.teacher_configs.get("DEFAULT", self.test_worker_config),
        )

    def _init_central_model(self) -> Algorithm:
        algorithm_cls = get_algorithm_for_config(self.central_algorithm_config)
        central_model = algorithm_cls.initialize(
            self.central_algorithm_config, self.env, seed=self.seed
        )
        if self.load_pretrained:
            assert self.load_cm_path is not None
            checkpointer = PyTreeCheckpointer()
            load_path = self._get_data_dir() / self.load_cm_path
            cm_params = checkpointer.restore(load_path)
            central_model = central_model.replace(policy=central_model.policy.replace(params=cm_params))
        print("initialized central model")
        return central_model
    
    def _init_task_embedder(self) -> TE:
        task_embedder = TE(self.task_embedding_config,self.task_embedding_config.policy_config,seed=self.seed)

        if self.load_task_embedder:
            print(f"Attempting to load pretrained Task Embedder parameters...")
            try:
                checkpointer = PyTreeCheckpointer()
                load_path = self._get_te_dir()
                loaded_params = checkpointer.restore(load_path)
                task_embedder.params = loaded_params
                new_opt_state = task_embedder.tx.init(loaded_params)
                task_embedder.opt_state = new_opt_state
                

                print(f"Successfully loaded Task Embedder parameters from {load_path}")
            except Exception as e:
                print(f"Error loading Task Embedder: {e}. Using newly initialized parameters instead.")
        else:
            print("Initialized new Task Embedder parameters.")
            

        return task_embedder
    
    def _init_workers(self, sample_env: List[str]) -> List[Worker]:
        workers = []
        checkpointer = PyTreeCheckpointer()
        # Assert that saved workers' quantity equals to sample_env
        for worker_id, task_name in enumerate(sample_env):
            teacher_config = self._get_teacher_config(task_name)
            algorithm_cls = get_algorithm_for_config(teacher_config)
            worker_env = MetaworldConfig(
                env_id="MT1",
                env_name=task_name,
                terminate_on_success=True,
                use_one_hot=False,
            )
            worker_algorithm = algorithm_cls.initialize(
                teacher_config, worker_env, seed=self.seed + worker_id
            )
            # file addr refer to distribute_run.py
            worker_params = checkpointer.restore(self._get_teacher_dir() / f"{task_name}")  

            worker = Worker(
                worker_id=worker_id,
                algorithm=worker_algorithm.replace(policy=worker_algorithm.policy.replace(params=worker_params)),
                task_id=task_name,
                env_config=self.env,
                status=WorkerStatus.IDLE,
            )
            workers.append(worker)
        return workers

    def _collect_distillation_data(
        self,
        teacher_algorithm: Algorithm,
        envs: GymVectorEnv,
        num_steps: int,
        worker_id: int,
        onehot_vec: np.ndarray | None = None,
        device_id: int | None = None,
        target_num_samples: int | None = None,
    ) -> tuple[dict, Algorithm]:
        """
        Collect teacher rollouts directly from the teacher policy distribution.

        This keeps distillation independent of whether the teacher was trained with
        WorkerPPO, PPO, or another algorithm that exposes a continuous-action policy.
        """
        data = defaultdict(list)
        obs, _ = envs.reset()
        obs = np.asarray(obs)
        num_envs = int(obs.shape[0]) if obs.ndim > 1 else 1
        if onehot_vec is not None and onehot_vec.ndim == 1:
            onehot_vec = onehot_vec.reshape(1, -1)
        if onehot_vec is not None and onehot_vec.shape[0] == 1 and num_envs > 1:
            onehot_vec = np.repeat(onehot_vec, num_envs, axis=0)

        current_agent = teacher_algorithm
        timestep = np.zeros((num_envs,), dtype=np.int32)
        sample_limit = (
            int(target_num_samples)
            if target_num_samples is not None
            else int(num_steps * num_envs)
        )
        device = (
            jax.local_devices()[device_id]
            if device_id is not None and device_id < jax.local_device_count()
            else None
        )
        policy_params = (
            jax.device_put(current_agent.policy.params, device)
            if device is not None
            else current_agent.policy.params
        )
        for _ in range(num_steps):
            key, action_key = jax.random.split(current_agent.key)
            if device is None:
                action_dist = current_agent.policy.apply_fn(
                    policy_params,
                    obs,
                )
                action_jax = action_dist.sample(seed=action_key)
                action_cpu, action_mean, action_std = jax.device_get(
                    (action_jax, action_dist.mode(), action_dist.stddev())
                )
            else:
                with jax.default_device(device):
                    obs_device = jax.device_put(obs, device)
                    action_dist = current_agent.policy.apply_fn(
                        policy_params,
                        obs_device,
                    )
                    action_jax = action_dist.sample(seed=action_key)
                    action_cpu, action_mean, action_std = jax.device_get(
                        (action_jax, action_dist.mode(), action_dist.stddev())
                    )
            current_agent = current_agent.replace(key=key)

            next_obs, reward, terminated, truncated, _ = envs.step(action_cpu)
            next_obs = np.asarray(next_obs)
            done = np.logical_or(terminated, truncated)

            final_obs = obs
            if onehot_vec is not None:
                final_obs = np.concatenate([obs, onehot_vec], axis=1)

            data["observations"].append(final_obs)
            data["action_means"].append(action_mean)
            data["action_stds"].append(action_std)
            data["rewards"].append(reward)
            data["dones"].append(done)
            data["timesteps"].append(timestep.copy())
            data["task_id"].append(np.full((num_envs,), worker_id, dtype=np.int32))

            obs = next_obs
            timestep = np.where(done, 0, timestep + 1)

        final_data = {
            "observations": jnp.reshape(
                jnp.stack(data["observations"]),
                (-1, data["observations"][0].shape[-1]),
            )[:sample_limit],
            "action_means": jnp.reshape(
                jnp.stack(data["action_means"]),
                (-1, data["action_means"][0].shape[-1]),
            )[:sample_limit],
            "action_stds": jnp.reshape(
                jnp.stack(data["action_stds"]),
                (-1, data["action_stds"][0].shape[-1]),
            )[:sample_limit],
            "rewards": jnp.reshape(jnp.stack(data["rewards"]), (-1,))[:sample_limit],
            "dones": jnp.reshape(jnp.stack(data["dones"]), (-1,))[:sample_limit],
            "timesteps": jnp.reshape(jnp.stack(data["timesteps"]), (-1,))[:sample_limit],
            "task_id": jnp.reshape(jnp.stack(data["task_id"]), (-1,))[:sample_limit],
        }
        return final_data, current_agent

    def _collect_distillation_data_parallel(
        self,
        teacher_algorithm: Algorithm,
        env_config: MetaworldConfig,
        num_steps: int,
        worker_id: int,
        num_devices: int,
        workers_per_device: int = 1,
    ) -> tuple[dict, Algorithm]:
        num_devices = max(1, min(num_devices, jax.local_device_count()))
        workers_per_device = max(1, int(workers_per_device))
        num_envs = max(1, num_devices * workers_per_device)
        vector_steps = int(np.ceil(num_steps / num_envs))
        env = env_config.spawn(
            seed=self.seed + worker_id,
            num_envs=num_envs,
        )
        if env.autoreset_mode != AutoresetMode.SAME_STEP:
            env.autoreset_mode = AutoresetMode.SAME_STEP
        try:
            merged, _ = self._collect_distillation_data(
                teacher_algorithm,
                env,
                num_steps=vector_steps,
                worker_id=worker_id,
                device_id=0 if jax.local_device_count() else None,
                target_num_samples=num_steps,
            )
        finally:
            env.close()
        new_key = jax.random.fold_in(teacher_algorithm.key, num_steps)
        return merged, teacher_algorithm.replace(key=new_key)

    def _collect_workers_data(self, workers: List[Worker], env_names: List[str]) -> None:
        # 初始化累积的数据集
        accumulated_dataset = None
        replay_buffer = {}
        for worker in workers:
            worker_id = worker.worker_id
            env_name = env_names[worker_id]
            print(f"=== Processing Worker {worker_id} with env {env_name} ===")
            
            # === 1. 生成环境 & 采样数据 ===
            env_config = MetaworldConfig(
                env_id="MT1",
                env_name=env_name,
                terminate_on_success=False,
                use_one_hot=False,
            )
            worker_env = env_config.spawn(seed=self.seed + worker_id)
            if worker_env.autoreset_mode != AutoresetMode.SAME_STEP:
                worker_env.autoreset_mode = AutoresetMode.SAME_STEP   # 尝试强行修改
            # mean_success_rate, mean_returns, _ = env_config.evaluate(worker_env, worker.algorithm, num_episodes=20)
            # worker_env.close()
            # print(f"[Pre-Distill Eval] Worker {worker.worker_id} ({env_name}) - Success Rate: {mean_success_rate:.4f}")
            steps = self.num_steps
            
            start = time.time()

            teacher_config = self._get_teacher_config(env_name)
            if getattr(teacher_config, "use_expert_policy", False) and env_name in ENV_POLICY_MAP:
                print(f"Collecting {steps} steps of distillation data from worker {worker_id} using expert policy...")
                distillation_dataset, _ = worker.algorithm._collect_expert_data(
                    worker_env, num_steps=steps, worker_id=worker.worker_id, env_name = env_name
                )
            else:
                num_collect_devices = max(
                    1,
                    min(jax.local_device_count(), int(self.max_collect_devices)),
                )
                num_collect_shards = num_collect_devices * max(
                    1,
                    int(self.collect_workers_per_device),
                )
                print(
                    f"Collecting {steps} steps of distillation data from worker "
                    f"{worker_id} using teacher policy on {num_collect_devices} "
                    f"device(s), {num_collect_shards} env shard(s)..."
                )
                worker_env.close()
                worker_env = None
                distillation_dataset, updated_algorithm = self._collect_distillation_data_parallel(
                    worker.algorithm,
                    env_config,
                    num_steps=steps,
                    worker_id=worker.worker_id,
                    num_devices=num_collect_devices,
                    workers_per_device=self.collect_workers_per_device,
                )
                worker.algorithm = updated_algorithm
            end = time.time()
            print(f"Collect finish using {end - start}s. Start update...")

            rng = jax.random.PRNGKey(self.seed + worker_id)

            if getattr(self.central_algorithm_config, "use_task_one_hot", False):
                task_vector = self.task_embed[env_name]
                observations = distillation_dataset["observations"]
                if observations.ndim == 2:
                    task_array = jnp.broadcast_to(
                        task_vector[None, :],
                        (observations.shape[0], task_vector.shape[0]),
                    )
                else:
                    task_array = jnp.broadcast_to(
                        task_vector[None, None, :],
                        (
                            observations.shape[0],
                            observations.shape[1],
                            task_vector.shape[0],
                        ),
                    )
                distillation_dataset["observations"] = jnp.concatenate(
                    [observations, task_array],
                    axis=-1,
                )

            # TE is retained only for backward compatibility. The default
            # continual baseline uses an explicit task one-hot instead.
            if self.use_te:
                cur_trajs = self.split_into_trajectories(distillation_dataset)
                for traj in cur_trajs:
                    traj["task_id"] = worker_id
                best_traj = TrajectorySelector.select_topk_trajs(
                    cur_trajs,
                    10,
                    score_method='random',
                    emb_method='base',
                )
                worker_te = [self.task_embedder.get_embedding(traj) for traj in best_traj]
                # NOTE: 根据筛选的轨迹得到 te 的平均作为 task_id，并更新 task_embed
                self.task_embed[env_name] = jnp.mean(jnp.stack(worker_te), axis=0)
                embedding_array = jnp.broadcast_to(self.task_embed[env_name][None, None, :], (distillation_dataset['observations'].shape[0], 1, self.task_embed[env_name].shape[-1]))
                distillation_dataset['observations'] = jnp.concatenate([embedding_array, distillation_dataset['observations']], axis=-1)

                # print(distillation_dataset['observations'].shape)

                # Also add task embed to the selected best trajectory's observations
                for traj in best_traj:
                    B, S, D = traj['observations'].shape  # shape should be (batch, seq_len, obs_dim)
                    embedding_array = jnp.broadcast_to(self.task_embed[env_name][None, None, :], (B, S, self.task_embed[env_name].shape[-1]))
                    traj['observations'] = jnp.concatenate([embedding_array, traj['observations']], axis=-1)

            expected_obs_dim = self.env.observation_space.shape[-1]
            if self.central_algorithm_config.use_te:
                expected_obs_dim += self.central_algorithm_config.te_len
            if self.central_algorithm_config.use_task_one_hot:
                expected_obs_dim += self.central_algorithm_config.task_one_hot_dim
            actual_obs_dim = distillation_dataset["observations"].shape[-1]
            if actual_obs_dim != expected_obs_dim:
                raise ValueError(
                    "Student observation dimension mismatch after conditioning: "
                    f"expected {expected_obs_dim}, got {actual_obs_dim} "
                    f"for task {env_name}."
                )
            
            # === 5. 聚合数据操作 ===
            if accumulated_dataset is None:
                accumulated_dataset = distillation_dataset
            else:
                accumulated_dataset = {
                    k: jnp.concatenate([accumulated_dataset[k], distillation_dataset[k]], axis=0)
                    for k in accumulated_dataset.keys()
                }

            # Accumulate replay buffer
            replay_buffer[env_name] = self._build_replay_dataset(
                distillation_dataset,
                replay_ratio=self.replay_ratio,
                seed=self.seed + worker_id,
            )
            print(
                "[Collect Workers] Replay dataset shape: "
                f"{replay_buffer[env_name]['observations'].shape}"
            )
            # print(f"[Collect Workers] Add {len(best_traj)} trajs to replay buffer.")

            # Clean up
            if worker_env is not None:
                worker_env.close()

        return accumulated_dataset, replay_buffer

    @staticmethod
    def _build_replay_dataset(
        dataset: dict[str, Array],
        replay_ratio: float,
        seed: int,
    ) -> dict[str, Array]:
        """Store a random subset of single-step distillation samples."""
        if not 0.0 < replay_ratio <= 1.0:
            raise ValueError("replay_ratio must be in (0, 1]")

        total_size = int(dataset["observations"].shape[0])
        replay_size = max(1, int(total_size * replay_ratio))
        rng = np.random.default_rng(seed)
        indices = rng.choice(total_size, size=replay_size, replace=False)
        indices = np.sort(indices)

        return {
            key: value[indices]
            for key, value in dataset.items()
        }

    def _merge_replay_before_update(
        self,
        current_dataset: dict[str, Array],
        previous_tasks: list[str],
        previous_task_success: dict[str, float] | None = None,
    ) -> dict[str, Array]:
        """Merge current data with replay under a current-data-sized budget.

        ``replay_merge_ratio`` is interpreted as:

            max_replay_samples = current_samples * replay_merge_ratio

        Replay files are loaded lazily by task. If the available replay samples
        exceed the budget, tasks with lower previous-stage success are sampled
        first to prioritize recovery from forgetting.
        """
        if not previous_tasks:
            return current_dataset
        if not 0.0 < self.replay_merge_ratio <= 1.0:
            raise ValueError("replay_merge_ratio must be in (0, 1]")

        current_size = int(current_dataset["observations"].shape[0])
        replay_budget = int(current_size * self.replay_merge_ratio)
        if replay_budget <= 0:
            return current_dataset

        previous_task_success = previous_task_success or {}
        replay_dir = self._get_replay_buffer_dir()
        if not replay_dir.exists():
            return current_dataset

        task_priority = sorted(
            previous_tasks,
            key=lambda task: (
                float(previous_task_success.get(task, 0.0)),
                previous_tasks.index(task),
            ),
        )
        replay_datasets = []
        rng = np.random.default_rng(self.seed + int(self.central_model.stats.get("step", 0)))
        loaded_tasks = []
        remaining_budget = replay_budget
        for task_name in task_priority:
            if remaining_budget <= 0:
                break
            task_dataset = self._load_replay_dataset(task_name)
            if task_dataset is None:
                continue
            total_size = int(task_dataset["observations"].shape[0])
            if total_size <= 0:
                continue
            sample_size = min(total_size, remaining_budget)
            if sample_size < total_size:
                indices = rng.choice(total_size, size=sample_size, replace=False)
                indices = np.sort(indices)
                task_dataset = {
                    key: value[indices]
                    for key, value in task_dataset.items()
                }
            replay_datasets.append(task_dataset)
            loaded_tasks.append((task_name, sample_size))
            remaining_budget -= sample_size

        if not replay_datasets:
            return current_dataset

        merged = {
            key: jnp.concatenate(
                [current_dataset[key]] + [dataset[key] for dataset in replay_datasets],
                axis=0,
            )
            for key in current_dataset
        }
        print(
            f"[Replay] current={len(current_dataset['observations'])}, "
            f"replay={len(merged['observations']) - len(current_dataset['observations'])}, "
            f"budget={replay_budget}, merged={len(merged['observations'])}, "
            f"tasks={loaded_tasks}"
        )
        return merged

    def _get_replay_buffer_dir(self) -> pathlib.Path:
        return self._get_data_dir() / "replay_buffer"

    def _save_replay_buffer(
        self,
        replay_buffer: dict[str, dict[str, Array]],
    ) -> None:
        replay_dir = self._get_replay_buffer_dir()
        replay_dir.mkdir(parents=True, exist_ok=True)
        for task_name, task_dataset in replay_buffer.items():
            save_path = replay_dir / f"{task_name}.npz"
            np.savez_compressed(
                save_path,
                **{
                    key: np.asarray(value)
                    for key, value in task_dataset.items()
                },
            )
        print(f"[Replay] Saved {len(replay_buffer)} task replay file(s) to {replay_dir}")

    def _load_replay_dataset(self, task_name: str) -> dict[str, Array] | None:
        replay_file = self._get_replay_buffer_dir() / f"{task_name}.npz"
        if not replay_file.exists():
            return None
        with np.load(replay_file) as data:
            return {
                key: jnp.asarray(data[key])
                for key in data.files
            }

    def _load_replay_buffer(self) -> dict[str, dict[str, Array]]:
        replay_dir = self._get_replay_buffer_dir()
        if not replay_dir.exists():
            return {}

        replay_buffer: dict[str, dict[str, Array]] = {}
        for replay_file in sorted(replay_dir.glob("*.npz")):
            with np.load(replay_file) as data:
                replay_buffer[replay_file.stem] = {
                    key: jnp.asarray(data[key])
                    for key in data.files
                }
        if replay_buffer:
            print(f"[Replay] Loaded {len(replay_buffer)} task replay file(s) from {replay_dir}")
        return replay_buffer
    
    def get_num_to_expand(self) -> int:
        return self.num_experts_to_add

    def enable_wandb(self, project: str, entity: str, **wandb_kwargs) -> None:
        self._wandb_enabled = True
        self._wandb_project = project
        self._wandb_entity = entity

        run_id = f"{self.run_name}_{self.seed}_{self._timestamp}"

        self._wandb_run_id = run_id
        wandb.init(
            dir=str(self._get_data_dir()), 
            project=project,
            entity=entity,
            name=self._wandb_run_id,
            **wandb_kwargs
        )

    def _save_params(self, save_name: str | pathlib.Path) -> None:
        """保存当前中心模型参数到指定目录"""
        save_path = self._get_data_dir() / save_name
        if save_path.exists():
            shutil.rmtree(save_path)  
        PyTreeCheckpointer().save(save_path.absolute(), self.central_model.policy.params)
        print(f"\033[1;34m[Checkpoint] Saved model to {save_name}\033[0m")

    def _load_params(self, save_name: str | pathlib.Path) -> None:
        """读取指定目录的参数并覆盖当前中心模型"""
        save_path = self._get_data_dir() / save_name
        if not save_path.exists():
            print(f"\033[1;31m[Error] Checkpoint {save_name} not found!\033[0m")
            return
        
        loaded_params = PyTreeCheckpointer().restore(save_path.absolute())
        self.central_model = self.central_model.replace(
            policy=self.central_model.policy.replace(params=loaded_params)
        )
        print(f"\033[1;34m[Checkpoint] Loaded model from {save_name}\033[0m")

    @staticmethod
    def _get_policy_fc_params(params):
        if "params" in params and "fc" in params["params"]:
            return params["params"]["fc"]
        raise KeyError("Expected policy params to contain 'params/fc'.")

    def _save_cka_state(self, stage_number: int) -> None:
        if not getattr(self.central_algorithm_config, "use_cka", False):
            return
        stats = getattr(self.central_model, "stats", {})
        if "cka_base_params" not in stats:
            return

        state_dir = self._get_cka_state_dir() / f"stage_{stage_number}"
        if state_dir.exists():
            shutil.rmtree(state_dir)
        state_dir.parent.mkdir(parents=True, exist_ok=True)

        pool = {
            str(idx): vector
            for idx, vector in enumerate(stats.get("cka_pool", []))
        }
        stage_vectors = {
            str(key): value
            for key, value in stats.get("cka_stage_vectors", {}).items()
        }
        stage_alphas = {
            str(key): np.asarray(value, dtype=np.float32)
            for key, value in stats.get("cka_stage_alphas", {}).items()
        }
        state = {
            "base_params": stats["cka_base_params"],
            "pool": pool,
            "stage_vectors": stage_vectors,
            "stage_alphas": stage_alphas,
            "cka_stage": np.asarray(int(stats.get("cka_stage", stage_number))),
            "step": np.asarray(int(stats.get("step", 0))),
        }
        PyTreeCheckpointer().save(state_dir.absolute(), state)
        print(
            f"\033[1;34m[CKA] Saved knowledge-vector state for "
            f"stage {stage_number} to {state_dir}\033[0m"
        )

    def _load_cka_state(self, stage_number: int) -> None:
        if not getattr(self.central_algorithm_config, "use_cka", False):
            return
        state_dir = self._get_cka_state_dir() / f"stage_{stage_number}"
        if not state_dir.exists():
            message = f"[CKA] Knowledge-vector state {state_dir} not found."
            if self.resume_load_cka_state:
                raise FileNotFoundError(message)
            print(f"\033[1;33m{message} Continue without CKA state.\033[0m")
            return

        state = PyTreeCheckpointer().restore(state_dir.absolute())
        pool_dict = state.get("pool", {})
        pool = [
            pool_dict[key]
            for key in sorted(pool_dict.keys(), key=lambda item: int(item))
        ]
        stats = dict(self.central_model.stats)
        stats["cka_base_params"] = state["base_params"]
        stats["cka_pool"] = pool
        stats["cka_stage_vectors"] = state.get("stage_vectors", {})
        stats["cka_stage_alphas"] = state.get("stage_alphas", {})
        stats["cka_stage"] = int(np.asarray(state.get("cka_stage", stage_number)))
        stats["step"] = int(np.asarray(state.get("step", stats.get("step", 0))))
        self.central_model = self.central_model.replace(stats=stats)
        print(
            f"\033[1;34m[CKA] Loaded knowledge-vector state from "
            f"stage {stage_number}; pool_size={len(pool)}\033[0m"
        )

    def _infer_resume_stage(self, num_stages: int) -> int:
        if self.resume_stage is not None:
            if self.resume_stage < 1 or self.resume_stage > num_stages + 1:
                raise ValueError(
                    f"resume_stage must be in [1, {num_stages + 1}], "
                    f"got {self.resume_stage}."
                )
            return self.resume_stage

        completed = 0
        for stage_number in range(1, num_stages + 1):
            if (self._get_data_dir() / f"stage_{stage_number}_best_ckpt").exists():
                completed = stage_number
            else:
                break
        return completed + 1

    def _evaluate_model_on_tasks(
        self,
        model: Algorithm,
        tasks: list[str],
        seed: int,
        num_episodes: int | None = None,
        record_expert_assignments: bool | None = None,
    ) -> tuple[float, dict[str, float]]:
        if not tasks:
            return 0.0, {}

        if record_expert_assignments is None:
            record_expert_assignments = self._wandb_enabled

        env_config = MetaworldConfig(
            env_id="custom-mt-envs",
            terminate_on_success=self.eval_terminate_on_success,
            use_one_hot=self.env.use_one_hot,
            envs_list=tasks,
        )
        spawn_start = time.time()
        env = env_config.spawn(seed=seed)
        spawn_seconds = time.time() - spawn_start

        stats = dict(model.stats)
        stats["current_test_envs"] = len(tasks)
        stats["eval_record_expert_assignments"] = bool(record_expert_assignments)
        stats["eval_max_experts"] = self.max_experts
        full_eval_tasks = list(TRAIN_ENV_LIST_40)
        stats["eval_task_indices"] = [
            full_eval_tasks.index(task) for task in tasks if task in full_eval_tasks
        ]
        stats["eval_expert_assignment_counts"] = None
        stats["eval_expert_assignment_totals"] = None
        task_embed_list = [self.task_embed.get(task) for task in tasks]
        eval_model = model.replace(task_embed=task_embed_list, stats=stats)

        eval_start = time.time()
        mean_success_rate, _, mean_success_per_task = env_config.evaluate(
            env,
            eval_model,
            num_episodes=num_episodes,
        )
        eval_seconds = time.time() - eval_start
        env.close()
        heatmap_start = time.time()
        if self._wandb_enabled and record_expert_assignments:
            self._log_eval_expert_assignment_heatmaps(
                stats,
                step=int(model.stats.get("step", 0)),
            )
        if self._wandb_enabled:
            wandb.log(
                {
                    "time/eval_spawn_seconds": spawn_seconds,
                    "time/eval_rollout_seconds": eval_seconds,
                    "time/eval_heatmap_seconds": time.time() - heatmap_start,
                    "data/eval_num_tasks": len(tasks),
                    "data/eval_num_episodes": int(num_episodes or 0),
                },
                step=int(model.stats.get("step", 0)),
            )
        print(
            f"[EvalTiming] tasks={len(tasks)}, episodes={num_episodes}, "
            f"spawn={spawn_seconds:.2f}s, rollout={eval_seconds:.2f}s, "
            f"heatmap={time.time() - heatmap_start:.2f}s"
        )
        return float(mean_success_rate), {
            task: float(mean_success_per_task.get(task, 0.0))
            for task in tasks
        }

    def _log_eval_expert_assignment_heatmaps(
        self,
        stats: dict,
        step: int,
    ) -> None:
        counts = stats.get("eval_expert_assignment_counts")
        totals = stats.get("eval_expert_assignment_totals")
        if counts is None or totals is None:
            return

        counts = np.asarray(counts, dtype=np.float32)
        totals = np.asarray(totals, dtype=np.float32)
        task_indices = stats.get("eval_task_indices", [])
        max_experts = int(stats.get("eval_max_experts", self.max_experts))
        num_layers = counts.shape[0]
        for layer_idx in range(num_layers):
            matrix = np.zeros((40, max_experts), dtype=np.float32)
            for local_task_idx, global_task_idx in enumerate(task_indices):
                if local_task_idx >= counts.shape[1] or global_task_idx >= 40:
                    continue
                denom = totals[layer_idx, local_task_idx]
                if denom > 0:
                    matrix[global_task_idx] = counts[layer_idx, local_task_idx] / denom

            fig, ax = plt.subplots(figsize=(5, 8))
            ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
            ax.set_axis_off()
            fig.tight_layout(pad=0)
            wandb.log(
                {f"eval/layer{layer_idx}_expert_assignment": wandb.Image(fig)},
                step=step,
            )
            plt.close(fig)

    def _stage_score(
        self,
        model: Algorithm,
        current_tasks: list[str],
        trained_tasks: list[str],
        baseline_success: dict[str, float],
        stage_idx: int,
    ) -> tuple[float, dict[str, float]]:
        _, per_task = self._evaluate_model_on_tasks(
            model,
            trained_tasks,
            seed=self.seed + stage_idx,
            num_episodes=(
                self.train_eval_num_episodes
                if self.train_eval_num_episodes is not None
                else self.eval_num_episodes
            )
        )
        previous_tasks = trained_tasks[:-len(current_tasks)] if current_tasks else trained_tasks
        current_per_task = {
            task: float(per_task.get(task, 0.0))
            for task in current_tasks
        }
        prev_per_task = {
            task: float(per_task.get(task, 0.0))
            for task in previous_tasks
        }
        current_mean = (
            float(np.mean(list(current_per_task.values())))
            if current_per_task
            else 0.0
        )
        prev_mean = (
            float(np.mean(list(prev_per_task.values())))
            if prev_per_task
            else 0.0
        )

        current_baseline = [
            float(baseline_success.get(task, 0.0)) for task in current_tasks
        ]
        avg_baseline = float(np.mean(current_baseline)) if current_baseline else 0.0
        avg_ratio = current_mean / avg_baseline if avg_baseline > 0 else current_mean
        total_score = (
            (current_mean + prev_mean * stage_idx) / (stage_idx + 1)
            if stage_idx > 0
            else current_mean
        )
        logs = {
            "score/avg_current": current_mean,
            "score/avg_ratio": avg_ratio,
            "score/avg_previous": prev_mean,
            "score/total_score": total_score,
        }
        for task, success in current_per_task.items():
            logs[f"eval/{task}_success"] = success
        for task, success in prev_per_task.items():
            logs[f"eval/{task}_success"] = success
        return total_score, logs

    def _log_stage_transfer(
        self,
        stage_idx: int,
        all_tasks: list[str],
        trained_tasks: list[str],
        current_tasks: list[str],
        stage_best_task_success: dict[str, float],
        per_task_success: dict[str, float] | None = None,
        num_episodes: int | None = None,
    ) -> dict[str, float]:
        per_task = dict(per_task_success or {})
        missing_tasks = [task for task in all_tasks if task not in per_task]
        if missing_tasks:
            _, fresh_per_task = self._evaluate_model_on_tasks(
                self.central_model,
                missing_tasks,
                seed=self.seed + stage_idx,
                num_episodes=(
                    num_episodes if num_episodes is not None else self.eval_num_episodes
                ),
                record_expert_assignments=self.stage_transfer_record_expert_assignments,
            )
            per_task.update(fresh_per_task)
        untrained_tasks = [task for task in all_tasks if task not in trained_tasks]
        current_task_set = set(current_tasks)
        bwt_tasks = [
            task
            for task in trained_tasks
            if task in stage_best_task_success and task not in current_task_set
        ]
        avg_backward = (
            float(
                np.mean(
                    [
                        per_task.get(task, 0.0) - stage_best_task_success[task]
                        for task in bwt_tasks
                    ]
                )
            )
            if bwt_tasks
            else 0.0
        )
        avg_forward = (
            float(np.mean([per_task.get(task, 0.0) for task in untrained_tasks]))
            if untrained_tasks
            else 0.0
        )
        logs = {
            f"eval/{task}_success": float(per_task.get(task, 0.0))
            for task in all_tasks
        }
        logs["score/avg_backward_transfer"] = avg_backward
        logs["score/avg_forward_transfer"] = avg_forward
        for task in bwt_tasks:
            logs[f"transfer/{task}_backward"] = (
                float(per_task.get(task, 0.0))
                - float(stage_best_task_success[task])
            )
        logs["data/stage"] = stage_idx + 1
        if self._wandb_enabled:
            wandb.log(logs, step=self.central_model.stats["step"])
        return logs


    def start(self):
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError(
                "No accelerator found, aborting. Devices: %s" % jax.devices()
            )
        
        random.seed(self.seed)
        np.random.seed(self.seed)

        local_time = time.localtime()
        formatted_start_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        # print(self.central_algorithm_config)
        
        # create run dir
        if not self._get_data_dir().exists():
            self._get_data_dir().mkdir(parents=True, exist_ok=True)
        stage_meta_path = self._get_stage_meta_path()
        existing_stages_meta = {}
        if self.resume and stage_meta_path.exists():
            with open(stage_meta_path, "r") as f:
                existing_stages_meta = json.load(f)
            print(
                f"\033[1;34m[Resume] Loaded existing stage metadata from "
                f"{stage_meta_path}\033[0m"
            )
        
        print(f"\033[1;32mInitializing central model with learning rate {self.central_algorithm_config.learning_rate}\033[0m")
        self.central_model = self._init_central_model()
        
        if self.use_te:
            self.task_embedder = self._init_task_embedder()
            
        # Get environment names
        # This experiment distils the first 40 tasks in the explicit
        # curriculum below and leaves the final five MT50 tasks held out.
        sample_env_names = list(TRAIN_ENV_LIST_40)

        # Initialize workers
        print(f"\033[1;32mInitializing workers...\033[0m")
        self.workers = self._init_workers(sample_env_names)

        self.task_embed = {}

        # Evaluate Teachers (Baseline)
        baseline_success = existing_stages_meta.get("success_rates", {})
        if baseline_success:
            print(
                f"\033[1;36m=== Reusing Teacher Baselines from stages_meta.json "
                f"({len(baseline_success)} task(s)) ===\033[0m"
            )
        else:
            print(f"\033[1;36m=== Evaluating Teachers (Baseline) ===\033[0m")
        
        # 重排workers
        sorted_task_sequence = sample_env_names
        sorted_workers = []
        for idx, task in enumerate(sorted_task_sequence):
            for worker in self.workers:
                if worker.task_id == task:
                    worker.worker_id = idx
                    sorted_workers.append(worker)
                    break
        
        self.workers = sorted_workers
        sample_env_names = [worker.task_id for worker in self.workers]
        if getattr(self.central_algorithm_config, "use_task_one_hot", False):
            one_hot_dim = self.central_algorithm_config.task_one_hot_dim
            if one_hot_dim != len(sample_env_names):
                raise ValueError(
                    "task_one_hot_dim must equal the number of distilled tasks: "
                    f"{one_hot_dim} != {len(sample_env_names)}"
                )
            identity = jnp.eye(one_hot_dim, dtype=jnp.float32)
            self.task_embed = {
                task_name: identity[task_id]
                for task_id, task_name in enumerate(sample_env_names)
            }
        elif self.use_te:
            self.task_embed = {
                task_name: jnp.zeros(
                    (self.task_embedding_config.policy_config.embedding_dim,)
                )
                for task_name in sample_env_names
            }
        print(f"\033[32mSorted workers by predefined task sequence: {sample_env_names}\033[0m")


        if not baseline_success:
            for worker in self.workers:
                # print(f"=== MT1 Evaluation for Worker {worker.worker_id} ===")
                env_config = MetaworldConfig(
                    env_id="MT1",
                    env_name=worker.task_id,
                    terminate_on_success=False,
                    use_one_hot=False,
                )
                worker_env = env_config.spawn(seed=self.seed)
                
                if worker_env.autoreset_mode != AutoresetMode.SAME_STEP:
                    worker_env.autoreset_mode = AutoresetMode.SAME_STEP

                mean_success_rate, _, _ = (env_config.evaluate(worker_env, worker.algorithm, 50))
                baseline_success[worker.task_id] = mean_success_rate  # 使用实际评估的成功率
                print(f"Worker {worker.worker_id} ({worker.task_id}) - Success Rate: {baseline_success[worker.task_id]:.4f}")
                worker_env.close()

        if self._wandb_enabled:
            wandb.config.update({
                "baselines": baseline_success,
            }, allow_val_change=True)

        # Define 40 stages (1 tasks each)
        group_size = 1
        stages = [
            sample_env_names[i:i + group_size]
            for i in range(0, len(sample_env_names), group_size)
        ]
        add_experts_meta = list(existing_stages_meta.get("num_experts_to_add", []))


        # pre-save stage meta
        stage_tasks = {
            f"stage{idx + 1}": list(stage)
            for idx, stage in enumerate(stages)
        }
        if self.resume and existing_stages_meta:
            stages_meta = dict(existing_stages_meta)
            if stages_meta.get("stage_tasks") != stage_tasks:
                raise ValueError(
                    "Existing stages_meta.json uses a different stage/task "
                    "curriculum. Refusing to resume into mismatched metadata."
                )
            stages_meta.setdefault("success_rates", baseline_success)
            stages_meta.setdefault("stage_best_task_success", {})
            stages_meta.setdefault("num_experts", {})
        else:
            stages_meta = {
                "stage_tasks": stage_tasks,
                "success_rates": baseline_success,
                "stage_best_task_success": {},
                "num_experts": {},
            }
        with open(stage_meta_path, "w") as f:
            json.dump(stages_meta, f, indent=4)
        stage_best_task_success: dict[str, float] = dict(
            stages_meta.get("stage_best_task_success", {})
        )

        start_stage_number = 1
        if self.resume:
            start_stage_number = self._infer_resume_stage(len(stages))
            if start_stage_number > len(stages):
                print(
                    f"\033[1;32m[Resume] All {len(stages)} stages already "
                    "have best checkpoints. Nothing to train.\033[0m"
                )
                return
            if start_stage_number > 1:
                previous_stage = start_stage_number - 1
                previous_ckpt = self._get_data_dir() / f"stage_{previous_stage}_best_ckpt"
                if not previous_ckpt.exists():
                    raise FileNotFoundError(
                        f"Cannot resume stage {start_stage_number}: "
                        f"missing {previous_ckpt}."
                    )
                print(
                    f"\033[1;34m[Resume] Continuing from stage "
                    f"{start_stage_number}; loading stage {previous_stage} "
                    "best checkpoint.\033[0m"
                )
                for add_idx, add_count in enumerate(
                    add_experts_meta[: max(0, previous_stage - 1)]
                ):
                    if int(add_count) <= 0:
                        continue
                    self.central_model = self.central_model.expand_experts(
                        int(add_count)
                    )
                    print(
                        f"\033[1;34m[Resume] Replayed expert expansion "
                        f"{add_idx + 1}: +{int(add_count)}, "
                        f"num_experts={self.central_model.num_experts}\033[0m"
                    )
                self._load_params(f"stage_{previous_stage}_best_ckpt")
                stats = dict(self.central_model.stats)
                stats["step"] = max(
                    int(stats.get("step", 0)),
                    previous_stage * int(self.distill_total_steps),
                )
                stats["round_step"] = 0
                self.central_model = self.central_model.replace(stats=stats)
                if self.resume_load_cka_state:
                    self._load_cka_state(previous_stage)
        
        # ====== Start Continual Policy Distillation ======
        for stage_idx, current_tasks in enumerate(
            stages[start_stage_number - 1:],
            start=start_stage_number - 1,
        ):
            # NOTE: 继承上一阶段模型参数 (不重新初始化)
            # print(f"\033[1;32mRe-Initializing central model for Stage {stage_idx + 1}...\033[0m")
            # self.central_model = self._init_central_model()
            
            best_stage_score = -1.0
            print(f"\n\n========== Stage {stage_idx + 1} / {len(stages)} ==========")
            print(f"Tasks: {current_tasks}")
            
            current_workers = [w for w in self.workers if w.task_id in current_tasks]
            
            # Collect data for current stage
            dataset_current_stage, replay_buffer_current_stage = self._collect_workers_data(
                current_workers, sample_env_names
            )
            
            # Update Task Embeddings (if used)
            # Ensure the order of task embeddings matches the order of workers (and thus task_ids in data)

            # print(f"\033[1;33m[DEBUG] Tasks before sort (Set): {current_tasks}\033[0m")
            sorted_env_names = [w.task_id for w in current_workers]
            print(f"\033[1;33m[DEBUG] Tasks after sort (Worker Order): {sorted_env_names}\033[0m")            
            task_embed_list = [self.task_embed.get(name) for name in sorted_env_names]
            self.central_model = self.central_model.replace(task_embed=task_embed_list)

            # Prepare for Distillation
            # NOTE: 使用动态专家拓展
            experts_added_this_stage = 0
            if self.disable_param_freeze:
                self.central_model = self.central_model.freeze_params(type='unfreeze')
                print(
                    "\033[1;33m[Param Freeze] Disabled; training all parameters "
                    "without stage-start or plateau masks.\033[0m"
                )
            if self.use_expand and stage_idx > 0:
                current_experts = self.central_model.num_experts
                remaining_capacity = max(0, self.max_experts - current_experts)
                experts_added_this_stage = min(
                    self.num_experts_to_add,
                    remaining_capacity,
                )
                new_experts = current_experts + experts_added_this_stage

                if experts_added_this_stage > 0:
                    print(
                        f"\033[1;33mExpanding experts from {current_experts} "
                        f"to {new_experts} (adding {experts_added_this_stage})...\033[0m"
                    )
                    self.central_model = self.central_model.expand_experts(
                        experts_added_this_stage
                    )
                    if self.disable_param_freeze:
                        self.central_model = self.central_model.freeze_params(type='unfreeze')
                        print(
                            "\033[1;33m[Expert Expand] Freeze disabled; "
                            "expanded experts without applying expansion mask.\033[0m"
                        )
                    else:
                        self.central_model = self.central_model.freeze_params(
                            type='expand',
                            old_num_experts=current_experts,
                        )
                        print(
                            "\033[1;33m[Expert Freeze] Expansion mask: froze old gate "
                            "columns, kept experts at base LR, scaled shared LR by 0.1.\033[0m"
                        )
                elif current_experts >= self.max_experts:
                    if self.disable_param_freeze:
                        self.central_model = self.central_model.freeze_params(type='unfreeze')
                        print(
                            "\033[1;33m[Expert Freeze] Max experts reached, "
                            "but freeze is disabled.\033[0m"
                        )
                    else:
                        self.central_model = self.central_model.freeze_params(type='gate_only')
                        print(
                            "\033[1;33m[Expert Freeze] Max experts reached; froze all "
                            "gates and kept expert/shared LR unchanged.\033[0m"
                        )
                else:
                    self.central_model = self.central_model.freeze_params(type='unfreeze')
                    print(
                        "\033[1;33m[Expert Freeze] No expansion requested; "
                        "training without stage-start freeze.\033[0m"
                    )

                add_experts_meta.append(experts_added_this_stage)

            if self._wandb_enabled:
                wandb.log({
                    "data/num_experts": self.central_model.num_experts,
                }, step=self.central_model.stats['step'])
            
            print(f"\n--- CPD replay merge ---")
            replay_merge_start = time.time()
            previous_trained_tasks = [
                task
                for stage in stages[:stage_idx]
                for task in stage
            ]
            merged_training_dataset = self._merge_replay_before_update(
                dataset_current_stage,
                previous_trained_tasks if self.use_replay else [],
                stage_best_task_success,
            )
            replay_merge_seconds = time.time() - replay_merge_start
            print(f"Replay merge finished in {replay_merge_seconds:.2f}s")
            if self._wandb_enabled:
                wandb.log(
                    {"time/replay_merge_seconds": replay_merge_seconds},
                    step=self.central_model.stats["step"],
                )

            print(f"\n--- CPD offline train ---")
            start = time.time()
            trained_tasks = [
                task
                for stage in stages[:stage_idx + 1]
                for task in stage
            ]
            latest_eval_logs: dict[str, float] = {}

            def eval_stage(model: Algorithm) -> tuple[float, dict[str, float]]:
                nonlocal latest_eval_logs
                total_score, eval_logs = self._stage_score(
                    model,
                    sorted_env_names,
                    trained_tasks,
                    baseline_success,
                    stage_idx,
                )
                eval_logs["data/stage"] = stage_idx + 1
                latest_eval_logs = eval_logs
                return total_score, eval_logs

            def save_stage_best(model: Algorithm, score: float) -> None:
                nonlocal best_stage_score
                best_stage_score = score
                current_total = latest_eval_logs.get("score/total_score", 0.0)
                avg_current = latest_eval_logs.get("score/avg_current", 0.0)
                if (
                    current_total > 0.8
                    and avg_current > 0.9
                ):
                    self.num_experts_to_add = 0
                elif current_total < 0.6:
                    self.num_experts_to_add = 2
                else:
                    self.num_experts_to_add = 1

                self.central_model = model
                self._save_params(f"stage_{stage_idx+1}_best_ckpt")
                print(
                    f"\033[1;32m[Checkpoint] New best model saved "
                    f"with score {score:.4f}; next add={self.num_experts_to_add}\033[0m"
                )

            train_config = OffPolicyTrainingConfig(
                total_steps=self.distill_total_steps,
                batch_size=self.distill_batch_size,
            )
            self.central_model = self.central_model.train(
                train_config,
                envs=None,
                env_config=self.env,
                seed=self.seed,
                track=self._wandb_enabled,
                distillation_dataset=merged_training_dataset,
                learning_rate=self.central_algorithm_config.learning_rate,
                batch_size=self.distill_batch_size,
                log_frequency=self.log_frequency,
                eval_frequency=self.eval_frequency,
                plateau_threshold=(
                    0.0
                    if self.disable_param_freeze
                    else self.plateau_threshold
                ),
                plateau_patience=self.plateau_patience,
                plateau_scale=(
                    1.0
                    if self.central_model.num_experts >= self.max_experts
                    else 0.1
                ),
                eval_fn=eval_stage,
                checkpoint_fn=save_stage_best,
                warmup_step=0,
                post_warmup_freeze="gating",
                old_num_experts=None,
            )
            if best_stage_score < 0:
                score, eval_logs = eval_stage(self.central_model)
                save_stage_best(self.central_model, score)
                if self._wandb_enabled:
                    wandb.log(eval_logs, step=self.central_model.stats["step"])
            print(f"Update finished in {time.time() - start:.2f}s")

            # Unfreeze everything for next stage
            if not self.disable_param_freeze:
                self.central_model = self.central_model.freeze_params(type='unfreeze')

            # Update accumulated replay buffer
            # NOTE: 使用累积重放缓冲区
            if self.use_replay:
                self._save_replay_buffer(replay_buffer_current_stage)

            # NOTE：加载当前阶段最佳模型以用于下一阶段
            # Load Best Model for Next Stage (Disabled for independent stages)
            print(f"\n=== Loading Best Model from Stage {stage_idx+1} ===")
            eval_start = time.time()
            self._load_params(f"stage_{stage_idx+1}_best_ckpt")
            if (
                getattr(self.central_algorithm_config, "use_cka", False)
                and stage_idx == 0
                and "cka_base_params" in self.central_model.stats
                and not self.central_model.stats.get("cka_pool", [])
            ):
                stats = dict(self.central_model.stats)
                stats["cka_base_params"] = self.central_model.policy.params
                null_vector = jax.tree_util.tree_map(
                    jnp.zeros_like,
                    self._get_policy_fc_params(self.central_model.policy.params),
                )
                stats["cka_pool"] = [null_vector]
                stats["cka_stage_vectors"] = {"stage1": null_vector}
                stats["cka_stage_alphas"] = {"stage1": np.asarray([1.0], dtype=np.float32)}
                self.central_model = self.central_model.replace(stats=stats)
                print("[CKA] Synced stage 1 best checkpoint as CKA base params.")
            transfer_eval_episodes = (
                self.stage_transfer_eval_num_episodes
                if self.stage_transfer_eval_num_episodes is not None
                else (
                    self.train_eval_num_episodes
                    if self.train_eval_num_episodes is not None
                    else self.eval_num_episodes
                )
            )
            print(
                f"[TransferEval] Evaluating stage {stage_idx+1} best checkpoint on "
                f"{len(sample_env_names)} tasks x {transfer_eval_episodes} episodes "
                f"(record_expert_assignments="
                f"{self.stage_transfer_record_expert_assignments})."
            )
            _, stage_eval_success = self._evaluate_model_on_tasks(
                self.central_model,
                sample_env_names,
                seed=self.seed + stage_idx,
                num_episodes=transfer_eval_episodes,
                record_expert_assignments=self.stage_transfer_record_expert_assignments,
            )
            current_best_success = {
                task: float(stage_eval_success.get(task, 0.0))
                for task in sorted_env_names
            }
            print(f"Stage {stage_idx+1} load best ckpt and evaluation use {time.time() - eval_start:.2f}s")

            stage_best_task_success.update(current_best_success)
            stages_meta["stage_best_task_success"] = stage_best_task_success
            stages_meta["num_experts"][f"stage{stage_idx+1}"] = self.central_model.num_experts
            if add_experts_meta:
                stages_meta["num_experts_to_add"] = add_experts_meta
            with open(stage_meta_path, "w") as f:
                json.dump(stages_meta, f, indent=4)
            self._save_cka_state(stage_idx + 1)

            trained_tasks = [
                task
                for stage in stages[:stage_idx + 1]
                for task in stage
            ]
            transfer_logs = self._log_stage_transfer(
                stage_idx,
                sample_env_names,
                trained_tasks,
                sorted_env_names,
                stage_best_task_success,
                stage_eval_success,
                transfer_eval_episodes,
            )
            print(
                "\033[1;33m[Transfer] "
                f"backward={transfer_logs['score/avg_backward_transfer']:.4f}, "
                f"forward={transfer_logs['score/avg_forward_transfer']:.4f}\033[0m"
            )

            # # 加载后进行一次MT25测试
            # stage_mt25_eval_config = MetaworldConfig(env_id="MT25", terminate_on_success=False, use_one_hot=self.env.use_one_hot)
            # stage_mt25_env = stage_mt25_eval_config.spawn(seed=self.seed + 300 + stage_idx)
            # stats = dict(self.central_model.stats)
            # stats['current_test_envs'] = len(ENVLIST["MT25"])
            # self.central_model = self.central_model.replace(stats=stats)
            # mean_suc, _, mean_suc_pertask = stage_mt25_eval_config.evaluate(stage_mt25_env, self.central_model, f"test_MT25_stage_{stage_idx+1}", num_episodes=10)
            # stage_mt25_env.close()

            # print(f"\033[1;33m[MT25 Performance]\033[0m")
            # for stage in stages:
            #     sucs = []
            #     for task in stage:
            #         sucs.append(mean_suc_pertask.get(task, 0.0))
            #     print(f"  Stage {stages.index(stage)+1}: {np.mean(sucs):.4f}")

            print("✅ Test over. Start new stage.")
                


        # Final Evaluation
        print(f"\033[1;36m=== Final Evaluation on the 40 Distilled Tasks ===\033[0m")
        
        # Restore full task embeddings
        distilled_tasks = list(TRAIN_ENV_LIST_40)
        full_task_embed_list = [self.task_embed.get(name) for name in distilled_tasks]
        
        stats = dict(self.central_model.stats)
        stats['current_test_envs'] = len(distilled_tasks)
        self.central_model = self.central_model.replace(
            task_embed=full_task_embed_list,
            stats=stats
        )

        env_config = MetaworldConfig(
            env_id="custom-mt-envs",
            terminate_on_success=False,
            use_one_hot=False,
            envs_list=distilled_tasks,
        )
        env_mt50 = env_config.spawn(seed=self.seed + 42)
        self.central_model.evaluate(
            env_mt50,
            env_config,
            "test_40_tasks_after_distill",
            num_episodes=20,
        )
        env_mt50.close()

        # save meta again
        with open(self._get_data_dir() / "stages_meta.json", "r") as f:
            stages_meta = json.load(f)
        stages_meta['stage_best_task_success'] = stage_best_task_success
        stages_meta['num_experts'] = stages_meta.get(
            'num_experts',
            {},
        )
        stages_meta['task_embed'] = {task: self.task_embed[task].tolist() for task in self.task_embed} if self.use_te else {}
        if self.use_expand:
            stages_meta['num_experts_to_add'] = add_experts_meta
        
        with open(self._get_data_dir() / "stages_meta.json", "w") as f:
            json.dump(stages_meta, f, indent=4)

        
        local_time = time.localtime()
        formatted_end_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(f"\033[0;32mProgram started at: {formatted_start_time}, ended at: {formatted_end_time}\033[0m")

        if self._wandb_enabled:
            wandb.config.update({
                "run_name": self.run_name,
                "seed": self.seed,
                "central_algorithm_config": self.central_algorithm_config.__dict__,
                "start_time": formatted_start_time,
                "end_time": formatted_end_time,
            }, allow_val_change=True)
            wandb.finish()



    def test(self, num_episodes: int | None = None):
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError("No accelerator found, aborting. Devices: %s" % jax.devices())
        if num_episodes is None:
            num_episodes = self.eval_num_episodes

        local_time = time.localtime()
        formatted_start_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)

        random.seed(self.seed)
        np.random.seed(self.seed)

        print(f"\033[1;32mInitializing central model...\033[0m")
        self.central_model = self._init_central_model()

        # ==========================================================
        # load stage definition
        # ==========================================================
        stage_json = self._get_data_dir() / "stages_meta.json"
        with open(stage_json, "r") as f:
            stage_dict = json.load(f)

        # ==========================================================
        # find checkpoints
        # ==========================================================
        pattern = re.compile(rf"stage_(\d+)_best_ckpt")
        ckpts = {}

        for p in self._get_data_dir().iterdir():
            if not p.is_dir():
                continue
            m = pattern.match(p.name)
            if m:
                stage_id = int(m.group(1))
                ckpts[stage_id] = p

        ckpts = dict(sorted(ckpts.items()))
        stage_tasks = stage_dict['stage_tasks']
        available_stages = [
            stage_id
            for stage_id in sorted(ckpts)
            if f"stage{stage_id}" in stage_tasks
        ][:40]
        num_stages = len(available_stages)
        stage_to_matrix_idx = {
            stage_id: matrix_idx
            for matrix_idx, stage_id in enumerate(available_stages)
        }
        stage_labels = [str(stage_id) for stage_id in available_stages]
        print(
            f"Found {len(ckpts)} checkpoints; testing {num_stages} stage(s) "
            f"with matching stage metadata."
        )
        if num_stages == 0:
            raise RuntimeError("No matching checkpoints/stage metadata found for testing.")

        # Task conditioning used by evaluation.
        self.task_embed = {}
        if getattr(self.central_algorithm_config, "use_task_one_hot", False):
            task_names = list(TRAIN_ENV_LIST_40)
            identity = jnp.eye(len(task_names), dtype=jnp.float32)
            self.task_embed = {
                task_name: identity[task_id]
                for task_id, task_name in enumerate(task_names)
            }
        elif self.use_te:
            self.task_embed = stage_dict['task_embed']

        # ==========================================================
        # baseline
        # ==========================================================
        baseline_success = stage_dict['success_rates']

        # ==========================================================
        # result matrix
        # ==========================================================

        success_matrix_path = self._get_data_dir() / "success_matrix.npy"
        ratio_matrix_path = self._get_data_dir() / "ratio_matrix.npy"
        test_meta_path = self._get_data_dir() / "test_eval_meta.json"
        test_meta = {}
        if test_meta_path.exists():
            with open(test_meta_path, "r") as f:
                test_meta = json.load(f)
        heatmap_raw = np.full((num_stages, num_stages), np.nan)
        heatmap_ratio = np.full((num_stages, num_stages), np.nan)
        if success_matrix_path.exists() and ratio_matrix_path.exists():
            saved_success = np.load(success_matrix_path)
            saved_ratio = np.load(ratio_matrix_path)
            saved_eval_meta = test_meta or stage_dict.get("test_eval", {})
            saved_stages = saved_eval_meta.get("available_stages")
            saved_num_episodes = saved_eval_meta.get("num_episodes")
            resume_metadata_matches = (
                saved_stages == [int(stage_id) for stage_id in available_stages]
                and saved_num_episodes == int(num_episodes)
            )
            if (
                saved_success.shape == heatmap_raw.shape
                and saved_ratio.shape == heatmap_ratio.shape
                and resume_metadata_matches
            ):
                heatmap_raw = saved_success
                heatmap_ratio = saved_ratio
                completed_rows = int(np.sum(np.all(np.isfinite(heatmap_raw), axis=1)))
                print(
                    f"Loaded existing test matrices; {completed_rows}/{num_stages} "
                    "checkpoint rows are already complete."
                )
            else:
                print(
                    "Existing test matrices have incompatible shape or metadata; "
                    "starting evaluation from scratch."
                )

        def save_test_progress() -> None:
            np.save(success_matrix_path, heatmap_raw)
            np.save(ratio_matrix_path, heatmap_ratio)
            completed_ckpt_stages = [
                int(stage_id)
                for stage_id in available_stages
                if np.all(np.isfinite(heatmap_raw[stage_to_matrix_idx[stage_id]]))
            ]
            test_meta = {
                "available_stages": [int(stage_id) for stage_id in available_stages],
                "completed_ckpt_stages": completed_ckpt_stages,
                "num_episodes": int(num_episodes),
                "success_matrix": success_matrix_path.name,
                "ratio_matrix": ratio_matrix_path.name,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            }
            with open(test_meta_path, "w") as f:
                json.dump(test_meta, f, indent=4)

        def apply_row_results(row_results: list[tuple[int, int, float, float]]) -> None:
            for ckpt_stage, eval_stage, avg_success, avg_ratio in row_results:
                ckpt_idx = stage_to_matrix_idx[ckpt_stage]
                eval_idx = stage_to_matrix_idx[eval_stage]
                heatmap_raw[ckpt_idx, eval_idx] = avg_success
                heatmap_ratio[ckpt_idx, eval_idx] = avg_ratio
            save_test_progress()

        # ==========================================================
        # evaluation loop
        # ==========================================================
        eval_jobs = []
        for ckpt_stage in available_stages:
            ckpt_idx = stage_to_matrix_idx[ckpt_stage]
            if np.all(np.isfinite(heatmap_raw[ckpt_idx])):
                print(f"[Eval] skip completed checkpoint row {ckpt_stage}.")
                continue
            eval_jobs.append({
                "ckpt_stage": ckpt_stage,
                "num_devices": max(1, min(jax.local_device_count(), 4)),
                "ckpt_path": str(ckpts[ckpt_stage]),
                "eval_stages": [
                    {
                        "eval_stage": eval_stage,
                        "stage_tasks": stage_tasks[f"stage{eval_stage}"],
                    }
                    for eval_stage in available_stages
                ],
                "baseline_success": baseline_success,
                "seed": self.seed,
                "num_episodes": num_episodes,
            })

        num_eval_devices = max(1, min(jax.local_device_count(), 4))
        eval_workers_per_device = max(
            1,
            int(os.environ.get("SLCPD_EVAL_WORKERS_PER_DEVICE", "2")),
        )
        max_eval_workers = min(
            len(eval_jobs),
            num_eval_devices * eval_workers_per_device,
        )
        eval_context = _serialize_eval_value({
            "use_expand": self.use_expand,
            "use_te": self.use_te,
            "central_algorithm_config": self.central_algorithm_config,
            "env_config": self.env,
            "task_embed": stage_dict.get("task_embed", {}),
            "num_experts_to_add": stage_dict.get("num_experts_to_add", []),
            "num_devices": num_eval_devices,
        })
        print(
            f"Running {len(eval_jobs)} checkpoint-row evaluation jobs "
            f"({num_stages * num_stages} cells) with {max_eval_workers} process(es) "
            f"on {num_eval_devices} device(s), "
            f"{eval_workers_per_device} worker(s)/device."
        )
        if len(eval_jobs) == 0:
            print("All checkpoint rows already completed; using saved matrices.")
        elif max_eval_workers == 1:
            _init_eval_worker(eval_context)
            for job in eval_jobs:
                row_results = _evaluate_checkpoint_row(job)
                apply_row_results(row_results)
                ckpt_stage = row_results[0][0] if row_results else job["ckpt_stage"]
                print(
                    f"[Eval] saved checkpoint row {ckpt_stage} "
                    f"({len(row_results)} stage evaluations)."
                )
        else:
            with ProcessPoolExecutor(
                max_workers=max_eval_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_eval_worker,
                initargs=(eval_context,),
            ) as executor:
                futures = [executor.submit(_evaluate_checkpoint_row, job) for job in eval_jobs]
                for future in as_completed(futures):
                    row_results = future.result()
                    apply_row_results(row_results)
                    ckpt_stage = row_results[0][0] if row_results else -1
                    print(
                        f"[Eval] saved checkpoint row {ckpt_stage} "
                        f"({len(row_results)} stage evaluations)."
                    )

        # ==========================================================
        # save numpy
        # ==========================================================

        save_test_progress()

        heatmap_raw = np.load(success_matrix_path)
        heatmap_ratio = np.load(ratio_matrix_path)

        # ==========================================================
        # plot success heatmap
        # ==========================================================

        heatmap_figsize = (18, 16) if num_stages > 20 else (12, 10)
        heatmap_annot = num_stages <= 20
        plt.figure(figsize=heatmap_figsize)
        mask = np.isnan(heatmap_raw)
        sns.heatmap(
            heatmap_raw,
            mask=mask,
            annot=heatmap_annot,
            fmt=".2f",
            cmap="YlGnBu",
            vmin=0.0,
            vmax=1.0,
            square=True,
            xticklabels=stage_labels,
            yticklabels=stage_labels,
            cbar_kws={"shrink": 0.8},
        )

        plt.xlabel("Task Stage")
        plt.ylabel("Checkpoint Stage")
        plt.title("Continual Learning Success Rate")
        plt.xticks(rotation=90, fontsize=7 if num_stages > 20 else 10)
        plt.yticks(rotation=0, fontsize=7 if num_stages > 20 else 10)
        plt.tight_layout()
        plt.savefig(self._get_data_dir() / f"success_heatmap.png", dpi=300,)
        plt.close()

        # ==========================================================
        # plot ratio heatmap
        # ==========================================================

        plt.figure(figsize=heatmap_figsize)
        mask = np.isnan(heatmap_ratio)
        sns.heatmap(
            heatmap_ratio,
            mask=mask,
            annot=heatmap_annot,
            fmt=".2f",
            cmap="YlGnBu",
            vmin=0.0,
            vmax=1.0,
            square=True,
            xticklabels=stage_labels,
            yticklabels=stage_labels,
            cbar_kws={"shrink": 0.8},
        )

        plt.xlabel("Task Stage")
        plt.ylabel("Checkpoint Stage")
        plt.title("Continual Learning Retention Ratio")
        plt.xticks(rotation=90, fontsize=7 if num_stages > 20 else 10)
        plt.yticks(rotation=0, fontsize=7 if num_stages > 20 else 10)
        plt.tight_layout()
        plt.savefig(self._get_data_dir() / f"ratio_heatmap.png", dpi=300,)
        plt.close()

        # # wandb log (if enabled)
        # if self._wandb_enabled:
        #     wandb.log({
        #         "success_heatmap": wandb.Image(self._get_data_dir() / f"success_heatmap.png"),
        #         "ratio_heatmap": wandb.Image(self._get_data_dir() / f"ratio_heatmap.png")
        #     })

        print(f"\033[1;32mTesting Finished.\033[0m\n")

        local_time = time.localtime()
        formatted_end_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(f"\033[0;32mProgram started at: {formatted_start_time}, ended at: {formatted_end_time}\033[0m")

    def test_checkpoints_on_all_tasks(
        self,
        start_stage: int,
        end_stage: int | None = None,
        num_episodes: int | None = None,
    ) -> None:
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError("No accelerator found, aborting. Devices: %s" % jax.devices())
        if end_stage is None:
            end_stage = start_stage
        if start_stage < 1 or end_stage < start_stage:
            raise ValueError(
                f"Invalid checkpoint stage range: {start_stage}..{end_stage}."
            )
        if num_episodes is None:
            num_episodes = self.eval_num_episodes

        local_time = time.localtime()
        formatted_start_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        random.seed(self.seed)
        np.random.seed(self.seed)

        stage_json = self._get_data_dir() / "stages_meta.json"
        with open(stage_json, "r") as f:
            stage_dict = json.load(f)

        pattern = re.compile(rf"stage_(\d+)_best_ckpt")
        ckpts = {}
        for p in self._get_data_dir().iterdir():
            if not p.is_dir():
                continue
            m = pattern.match(p.name)
            if m:
                ckpts[int(m.group(1))] = p
        ckpts = dict(sorted(ckpts.items()))

        max_stage_count = len(TRAIN_ENV_LIST_40)
        available_stages = [
            stage_id
            for stage_id in sorted(ckpts)
            if 1 <= stage_id <= max_stage_count
        ]
        requested_stages = list(range(start_stage, end_stage + 1))
        missing_stages = [stage_id for stage_id in requested_stages if stage_id not in ckpts]
        if missing_stages:
            raise ValueError(f"Missing checkpoint(s) for stage(s): {missing_stages}")
        if any(stage_id < 1 or stage_id > max_stage_count for stage_id in requested_stages):
            raise ValueError(
                "Requested checkpoint stages must be within the first "
                f"{max_stage_count} train stages."
            )

        stage_to_matrix_idx = {
            stage_id: stage_id - 1
            for stage_id in range(1, max_stage_count + 1)
        }
        eval_tasks = list(TRAIN_ENV_LIST_40)
        results_path = self._get_data_dir() / "single_ckpt_all_tasks_success.npy"
        single_test_meta_path = self._get_data_dir() / "single_ckpt_all_tasks_test_meta.json"
        success_matrix = np.full((max_stage_count, len(eval_tasks)), np.nan)

        if single_test_meta_path.exists():
            with open(single_test_meta_path, "r") as f:
                saved_meta = json.load(f)
        else:
            saved_meta = stage_dict.get("single_ckpt_all_tasks_test", {})
        saved_tasks = saved_meta.get("tasks")
        if results_path.exists() and (saved_tasks is None or saved_tasks == eval_tasks):
            saved_matrix = np.load(results_path)
            if saved_matrix.ndim != 2:
                raise ValueError(
                    "Existing single-checkpoint matrix must be 2D, "
                    f"got shape {saved_matrix.shape}."
                )
            rows_to_copy = min(saved_matrix.shape[0], success_matrix.shape[0])
            cols_to_copy = min(saved_matrix.shape[1], success_matrix.shape[1])
            success_matrix[:rows_to_copy, :cols_to_copy] = saved_matrix[
                :rows_to_copy,
                :cols_to_copy,
            ]
            completed_rows = [
                stage_id
                for stage_id in range(1, max_stage_count + 1)
                if np.all(np.isfinite(success_matrix[stage_to_matrix_idx[stage_id]]))
            ]
            print(
                f"Loaded existing single-checkpoint test matrix from {results_path.name}; "
                f"shape {saved_matrix.shape} -> {success_matrix.shape}, "
                f"completed stages={completed_rows}."
            )
            if saved_meta.get("num_episodes") not in (None, int(num_episodes)):
                print(
                    "[SingleCkptEval] Existing matrix was generated with "
                    f"num_episodes={saved_meta.get('num_episodes')}, current "
                    f"num_episodes={int(num_episodes)}; preserving existing rows."
                )
        elif results_path.exists():
            if saved_tasks is not None:
                print(
                    "Existing single-checkpoint matrix task metadata does not match; "
                    "starting from an empty cumulative matrix."
                )
            else:
                print(
                    "Existing single-checkpoint matrix metadata is missing tasks; "
                    "starting from an empty cumulative matrix."
                )

        def save_single_ckpt_progress() -> None:
            np.save(results_path, success_matrix)
            completed_ckpt_stages = [
                int(stage_id)
                for stage_id in range(1, max_stage_count + 1)
                if np.all(np.isfinite(success_matrix[stage_to_matrix_idx[stage_id]]))
            ]
            single_test_meta = {
                "matrix_stages": [int(stage_id) for stage_id in range(1, max_stage_count + 1)],
                "available_stages": [int(stage_id) for stage_id in available_stages],
                "completed_ckpt_stages": completed_ckpt_stages,
                "tasks": eval_tasks,
                "num_episodes": int(num_episodes),
                "success_matrix": results_path.name,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            }
            with open(single_test_meta_path, "w") as f:
                json.dump(single_test_meta, f, indent=4)

        jobs = []
        for ckpt_stage in requested_stages:
            row_idx = stage_to_matrix_idx[ckpt_stage]
            if np.all(np.isfinite(success_matrix[row_idx])):
                print(f"[SingleCkptEval] skip completed checkpoint stage {ckpt_stage}.")
                continue
            jobs.append({
                "ckpt_stage": ckpt_stage,
                "num_devices": max(1, min(jax.local_device_count(), 4)),
                "ckpt_path": str(ckpts[ckpt_stage]),
                "tasks": eval_tasks,
                "seed": self.seed,
                "num_episodes": num_episodes,
            })

        num_eval_devices = max(1, min(jax.local_device_count(), 4))
        eval_workers_per_device = max(
            1,
            int(os.environ.get("SLCPD_EVAL_WORKERS_PER_DEVICE", "2")),
        )
        max_eval_workers = min(
            len(jobs),
            num_eval_devices * eval_workers_per_device,
        )
        eval_context = _serialize_eval_value({
            "use_expand": self.use_expand,
            "use_te": self.use_te,
            "central_algorithm_config": self.central_algorithm_config,
            "env_config": self.env,
            "task_embed": stage_dict.get("task_embed", {}),
            "num_experts_to_add": stage_dict.get("num_experts_to_add", []),
            "num_devices": num_eval_devices,
        })
        print(
            f"Running single-checkpoint all-task eval for stages "
            f"{start_stage}..{end_stage}: {len(jobs)} pending job(s), "
            f"{len(eval_tasks)} task(s), {max_eval_workers} process(es)."
        )

        def apply_single_ckpt_result(result: tuple[int, list[float]]) -> None:
            ckpt_stage, task_successes = result
            row_idx = stage_to_matrix_idx[ckpt_stage]
            success_matrix[row_idx] = np.asarray(task_successes, dtype=np.float32)
            save_single_ckpt_progress()
            print(f"[SingleCkptEval] saved checkpoint stage {ckpt_stage}.")

        if len(jobs) == 0:
            print("Requested checkpoint stage range is already complete.")
        elif max_eval_workers == 1:
            _init_eval_worker(eval_context)
            for job in jobs:
                apply_single_ckpt_result(_evaluate_single_checkpoint_all_tasks(job))
        else:
            with ProcessPoolExecutor(
                max_workers=max_eval_workers,
                mp_context=mp.get_context("spawn"),
                initializer=_init_eval_worker,
                initargs=(eval_context,),
            ) as executor:
                futures = [
                    executor.submit(_evaluate_single_checkpoint_all_tasks, job)
                    for job in jobs
                ]
                for future in as_completed(futures):
                    apply_single_ckpt_result(future.result())

        save_single_ckpt_progress()
        completed_plot_stages = [
            stage_id
            for stage_id in range(1, max_stage_count + 1)
            if np.all(np.isfinite(success_matrix[stage_to_matrix_idx[stage_id]]))
        ]
        if completed_plot_stages:
            plot_end_stage = max(completed_plot_stages)
            plot_stages = list(range(1, plot_end_stage + 1))
            plot_data = success_matrix[
                [stage_to_matrix_idx[stage_id] for stage_id in plot_stages]
            ]
            plt.figure(figsize=(18, max(4, 0.45 * len(plot_stages) + 3)))
            sns.heatmap(
                plot_data,
                annot=False,
                cmap="YlGnBu",
                vmin=0.0,
                vmax=1.0,
                xticklabels=False,
                yticklabels=[str(stage_id) for stage_id in plot_stages],
                cbar_kws={"shrink": 0.8},
            )
            plt.xlabel("Task")
            plt.ylabel("Checkpoint Stage")
            plt.title(
                "Single Checkpoint Evaluation on TRAIN_ENV_LIST_40 "
                f"(Stages 1-{plot_end_stage})"
            )
            plt.tight_layout()
            plot_path = self._get_data_dir() / "single_ckpt_all_tasks_success_heatmap.png"
            plt.savefig(plot_path, dpi=300)
            plt.close()
            print(f"[SingleCkptEval] saved plot to {plot_path}.")

        local_time = time.localtime()
        formatted_end_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(
            f"\033[0;32mSingle checkpoint eval started at: {formatted_start_time}, "
            f"ended at: {formatted_end_time}\033[0m"
        )

    @staticmethod
    def split_into_trajectories(dataset):
        dones = np.asarray(dataset['dones']).reshape(-1).astype(bool)
        done_indices = np.flatnonzero(dones)
        trajs = []
        start = 0
        for done_idx in done_indices:
            end = done_idx + 1
            traj = {k: v[start:end] for k, v in dataset.items()}
            trajs.append(traj)
            start = end
        if start < len(dones):
            traj = {k: v[start:] for k, v in dataset.items()}
            trajs.append(traj)
        return trajs

    @staticmethod
    def sample_trajectories(trajs, num_trajs, rng):
        num_total = len(trajs)
        num_trajs = min(num_trajs, num_total)
        idx = jax.random.choice(rng, num_total, shape=(num_trajs,), replace=False)
        sampled = [trajs[i] for i in np.array(idx)]
        # 合并
        merged = {k: jnp.concatenate([t[k] for t in sampled], axis=0) for k in sampled[0].keys()}
        return merged

    @staticmethod
    def traj2dataset(trajs: List[dict]) -> dict:
        """
        将轨迹列表转换为单一数据集字典
        """
        dataset = {}
        for key in trajs[0].keys():
            if key == "task_id":
                tid_group = []
                for traj in trajs:
                    traj[key] = jnp.full((traj['observations'].shape[0],), traj[key])
                    tid_group.append(traj[key])
                dataset[key] = jnp.concatenate(tid_group, axis=0)
            else:
                dataset[key] = jnp.concatenate([traj[key] for traj in trajs], axis=0)
        return dataset


@dataclass
class TrajectorySelector:
    def select_topk_trajs(input_trajs: List[dict], k: int, score_method: str="", emb_method: str="base") -> List[dict]:
        # print(f"[EDER] Building features for {len(input_trajs)} trajectory...")
        
        # embed for trajectories
        if emb_method == 'keyframe':
            embs = [TrajectorySelector.keyframe_based_feat(traj) for traj in input_trajs]
        else:
            embs = [TrajectorySelector.base_feat(traj) for traj in input_trajs]
        
        # select based on algorithms on embedded trajectories
        if k == 0:
            print("[EDER] k=0, returning empty list.")
            return []
        elif k >= len(input_trajs):
            return input_trajs
        elif score_method == "dpp":  # greedy DPP select
            embs = np.array(embs)
            embs = (embs - embs.mean(axis=0, keepdims=True)) / (embs.std(axis=0, keepdims=True) + 1e-8)  # normalize
            L = embs @ embs.T
            selected_idxs = TrajectorySelector.greedy_dpp_select(L, k)
        elif score_method == "ffs":  # farthest first select
            selected_idxs = TrajectorySelector.farthest_first_select(np.array(embs), k)
        else:                     # random choose
            selected_idxs = random.sample(range(len(input_trajs)), k)

        selected_trajs = [input_trajs[i] for i in selected_idxs]
        return selected_trajs


    @staticmethod
    def base_feat(traj: dict) -> np.ndarray:
        """
        embedding for single trajectory based on means and stds only.
        """
        obs = np.array(traj['observations'])
        if obs.ndim == 3 and obs.shape[1] == 1:
            obs = obs[:,0,:]
        mean = obs.mean(axis=0)
        std = obs.std(axis=0)
        return np.concatenate([mean, std], axis=0)

    @staticmethod
    def keyframe_based_feat(traj: dict) -> np.ndarray:
        """
        embedding for single trajectory based on key frames.
        """
        obs = np.array(traj['observations'])
        if obs.ndim == 3 and obs.shape[1] == 1:
            obs = obs[:,0,:] 
        
        changes = np.linalg.norm(obs[1:] - obs[:-1], axis=1)
        threshold = np.percentile(changes, 75)
        key_frames = obs[1:][changes > threshold]

        if len(key_frames) > 0:
            # use key frames
            event_feature = np.concatenate([
                key_frames.mean(axis=0),
                key_frames.std(axis=0),
                [len(key_frames)]
            ])
        else:
            # no key frames, use whole traj
            event_feature = np.concatenate([obs.mean(axis=0), obs.std(axis=0), [0]])

        return event_feature

    # ---- Farthest-first (fast, scalable) ----
    def farthest_first_select(embeddings: np.ndarray, k: int):
        N = embeddings.shape[0]
        if k >= N:
            return np.arange(N).tolist()
        selected = [np.random.randint(0, N)]
        dists = np.linalg.norm(embeddings - embeddings[selected[0]], axis=1)
        for _ in range(k-1):
            idx = np.argmax(dists)
            selected.append(int(idx))
            newd = np.linalg.norm(embeddings - embeddings[idx], axis=1)
            dists = np.minimum(dists, newd)
        return selected

    # ---- Greedy k-DPP (approx) ----
    def greedy_dpp_select(L: np.ndarray, k: int):
        """
        Greedy k-DPP(determinantal point process) selection based on marginal gains. L is PSD kernel (N x N).
        Returns list of selected indices (length k).
        Note: O(k * N^3) in worst-case (uses determinant), but ok for modest N (~few hundreds).
        For large N use farthest_first_select or Nystrom approximations.
        """
        N = L.shape[0]
        selected = []
        remaining = set(range(N))
        # cache submatrix for determinant computation (simple)
        for _ in range(min(k, N)):
            best_idx, best_gain = None, -1.0
            for i in remaining:
                cand = selected + [i]
                subL = L[np.ix_(cand, cand)]
                # use slogdet for stability
                sign, ld = np.linalg.slogdet(subL + 1e-8 * np.eye(len(cand)))
                gain = ld if sign > 0 else -1e9
                if gain > best_gain:
                    best_gain = gain
                    best_idx = i
            if best_idx is None:
                break
            selected.append(best_idx)
            remaining.remove(best_idx)
        return selected


def _evaluate_stage_cell(args: dict) -> tuple[int, int, float, float]:
    ckpt_stage = args["ckpt_stage"]
    eval_stage = args["eval_stage"]
    num_devices = max(1, args.get("num_devices", 1))
    device_id = _EVAL_DEVICE_ID if _EVAL_DEVICE_ID is not None else 0
    device = (
        jax.local_devices()[device_id]
        if num_devices > 1 and device_id < jax.local_device_count()
        else None
    )
    ckpt_path = pathlib.Path(args["ckpt_path"])
    stage_tasks = args["stage_tasks"]
    baseline_success = args["baseline_success"]
    seed = args["seed"]
    num_episodes = args["num_episodes"]
    use_expand = _EVAL_CONTEXT["use_expand"]
    use_te = _EVAL_CONTEXT["use_te"]
    central_algorithm_config = _EVAL_CONTEXT["central_algorithm_config"]
    env_config_base = _EVAL_CONTEXT["env_config"]
    task_embed_source = _EVAL_CONTEXT["task_embed"]
    num_experts_to_add = _EVAL_CONTEXT.get("num_experts_to_add", [])

    device_context = (
        jax.default_device(device)
        if device is not None
        else contextlib.nullcontext()
    )
    with device_context:
        local_time = time.localtime()
        formatted_start_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)

        algorithm_cls = get_algorithm_for_config(central_algorithm_config)
        central_model = algorithm_cls.initialize(
            central_algorithm_config,
            env_config_base,
            seed=seed,
        )
        if use_expand:
            for expand_stage in range(2, ckpt_stage + 1):
                add_idx = expand_stage - 2
                if add_idx < len(num_experts_to_add):
                    central_model = central_model.expand_experts(num_experts_to_add[add_idx])

        loaded_params = PyTreeCheckpointer().restore(ckpt_path.absolute())
        loaded_params = jax.device_put(loaded_params, device) if device is not None else loaded_params
        central_model = central_model.replace(
            policy=central_model.policy.replace(params=loaded_params)
        )

        task_embed = {}
        if getattr(central_algorithm_config, "use_task_one_hot", False):
            task_names = list(TRAIN_ENV_LIST_40)
            identity = jnp.eye(len(task_names), dtype=jnp.float32)
            task_embed = {
                task_name: identity[task_id]
                for task_id, task_name in enumerate(task_names)
            }
        elif use_te:
            task_embed = {
                task_name: jnp.asarray(value)
                for task_name, value in task_embed_source.items()
            }

        eval_env_config = MetaworldConfig(
            env_id="custom-mt-envs",
            terminate_on_success=False,
            use_one_hot=env_config_base.use_one_hot,
            envs_list=stage_tasks,
        )
        env = eval_env_config.spawn(seed=seed + ckpt_stage * 100 + eval_stage)
        stats = dict(central_model.stats)
        stats["current_test_envs"] = len(stage_tasks)
        task_embed_list = [task_embed.get(task) for task in stage_tasks]
        central_model = central_model.replace(task_embed=task_embed_list, stats=stats)
        mean_success_rate, _, mean_per_task = eval_env_config.evaluate(
            env,
            central_model,
            num_episodes=num_episodes,
        )
        env.close()

        local_time = time.localtime()
        formatted_end_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(
            f"\033[1;32m[Eval] ckpt={ckpt_stage}, stage={eval_stage}, "
            f"success={mean_success_rate:.4f}, "
            f"start={formatted_start_time}, end={formatted_end_time}\033[0m"
        )

    task_successes = [
        float(mean_per_task.get(task, 0.0))
        for task in stage_tasks
    ]
    task_baselines = [
        float(baseline_success.get(task, 0.0))
        for task in stage_tasks
    ]
    avg_success = float(np.mean(task_successes)) if task_successes else float(mean_success_rate)
    avg_baseline = float(np.mean(task_baselines)) if task_baselines else 0.0
    avg_ratio = avg_success / avg_baseline if avg_baseline > 0 else 1.0
    avg_ratio = min(avg_ratio, 1.0)
    return ckpt_stage, eval_stage, avg_success, avg_ratio


def _evaluate_checkpoint_row(args: dict) -> list[tuple[int, int, float, float]]:
    ckpt_stage = args["ckpt_stage"]
    eval_stages = args["eval_stages"]
    num_devices = max(1, args.get("num_devices", 1))
    device_id = _EVAL_DEVICE_ID if _EVAL_DEVICE_ID is not None else 0
    device = (
        jax.local_devices()[device_id]
        if num_devices > 1 and device_id < jax.local_device_count()
        else None
    )
    ckpt_path = pathlib.Path(args["ckpt_path"])
    baseline_success = args["baseline_success"]
    seed = args["seed"]
    num_episodes = args["num_episodes"]
    use_expand = _EVAL_CONTEXT["use_expand"]
    use_te = _EVAL_CONTEXT["use_te"]
    central_algorithm_config = _EVAL_CONTEXT["central_algorithm_config"]
    env_config_base = _EVAL_CONTEXT["env_config"]
    task_embed_source = _EVAL_CONTEXT["task_embed"]
    num_experts_to_add = _EVAL_CONTEXT.get("num_experts_to_add", [])

    device_context = (
        jax.default_device(device)
        if device is not None
        else contextlib.nullcontext()
    )
    results = []
    with device_context:
        algorithm_cls = get_algorithm_for_config(central_algorithm_config)
        central_model = algorithm_cls.initialize(
            central_algorithm_config,
            env_config_base,
            seed=seed,
        )
        if use_expand:
            for expand_stage in range(2, ckpt_stage + 1):
                add_idx = expand_stage - 2
                if add_idx < len(num_experts_to_add):
                    central_model = central_model.expand_experts(num_experts_to_add[add_idx])

        loaded_params = PyTreeCheckpointer().restore(ckpt_path.absolute())
        loaded_params = jax.device_put(loaded_params, device) if device is not None else loaded_params
        central_model = central_model.replace(
            policy=central_model.policy.replace(params=loaded_params)
        )

        task_embed = {}
        if getattr(central_algorithm_config, "use_task_one_hot", False):
            task_names = list(TRAIN_ENV_LIST_40)
            identity = jnp.eye(len(task_names), dtype=jnp.float32)
            task_embed = {
                task_name: identity[task_id]
                for task_id, task_name in enumerate(task_names)
            }
        elif use_te:
            task_embed = {
                task_name: jnp.asarray(value)
                for task_name, value in task_embed_source.items()
            }

        all_eval_tasks = []
        seen_tasks = set()
        for eval_spec in eval_stages:
            for task in eval_spec["stage_tasks"]:
                if task not in seen_tasks:
                    all_eval_tasks.append(task)
                    seen_tasks.add(task)

        local_time = time.localtime()
        formatted_start_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        eval_env_config = MetaworldConfig(
            env_id="custom-mt-envs",
            terminate_on_success=False,
            use_one_hot=env_config_base.use_one_hot,
            envs_list=all_eval_tasks,
        )
        env = eval_env_config.spawn(seed=seed + ckpt_stage * 100)
        stats = dict(central_model.stats)
        stats["current_test_envs"] = len(all_eval_tasks)
        task_embed_list = [task_embed.get(task) for task in all_eval_tasks]
        eval_model = central_model.replace(task_embed=task_embed_list, stats=stats)
        mean_success_rate, _, mean_per_task = eval_env_config.evaluate(
            env,
            eval_model,
            num_episodes=num_episodes,
        )
        env.close()

        local_time = time.localtime()
        formatted_end_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(
            f"\033[1;32m[Eval] ckpt={ckpt_stage}, "
            f"{len(all_eval_tasks)} tasks success={mean_success_rate:.4f}, "
            f"start={formatted_start_time}, end={formatted_end_time}\033[0m"
        )

        for eval_spec in eval_stages:
            eval_stage = eval_spec["eval_stage"]
            stage_tasks = eval_spec["stage_tasks"]
            task_successes = [
                float(mean_per_task.get(task, 0.0))
                for task in stage_tasks
            ]
            task_baselines = [
                float(baseline_success.get(task, 0.0))
                for task in stage_tasks
            ]
            avg_success = (
                float(np.mean(task_successes))
                if task_successes
                else float(mean_success_rate)
            )
            avg_baseline = float(np.mean(task_baselines)) if task_baselines else 0.0
            avg_ratio = avg_success / avg_baseline if avg_baseline > 0 else 1.0
            avg_ratio = min(avg_ratio, 1.0)
            results.append((ckpt_stage, eval_stage, avg_success, avg_ratio))

    return results


def _evaluate_single_checkpoint_all_tasks(args: dict) -> tuple[int, list[float]]:
    ckpt_stage = args["ckpt_stage"]
    tasks = args["tasks"]
    num_devices = max(1, args.get("num_devices", 1))
    device_id = _EVAL_DEVICE_ID if _EVAL_DEVICE_ID is not None else 0
    device = (
        jax.local_devices()[device_id]
        if num_devices > 1 and device_id < jax.local_device_count()
        else None
    )
    ckpt_path = pathlib.Path(args["ckpt_path"])
    seed = args["seed"]
    num_episodes = args["num_episodes"]
    use_expand = _EVAL_CONTEXT["use_expand"]
    use_te = _EVAL_CONTEXT["use_te"]
    central_algorithm_config = _EVAL_CONTEXT["central_algorithm_config"]
    env_config_base = _EVAL_CONTEXT["env_config"]
    task_embed_source = _EVAL_CONTEXT["task_embed"]
    num_experts_to_add = _EVAL_CONTEXT.get("num_experts_to_add", [])

    device_context = (
        jax.default_device(device)
        if device is not None
        else contextlib.nullcontext()
    )
    with device_context:
        algorithm_cls = get_algorithm_for_config(central_algorithm_config)
        central_model = algorithm_cls.initialize(
            central_algorithm_config,
            env_config_base,
            seed=seed,
        )
        if use_expand:
            for expand_stage in range(2, ckpt_stage + 1):
                add_idx = expand_stage - 2
                if add_idx < len(num_experts_to_add):
                    central_model = central_model.expand_experts(num_experts_to_add[add_idx])

        loaded_params = PyTreeCheckpointer().restore(ckpt_path.absolute())
        loaded_params = jax.device_put(loaded_params, device) if device is not None else loaded_params
        central_model = central_model.replace(
            policy=central_model.policy.replace(params=loaded_params)
        )

        task_embed = {}
        if getattr(central_algorithm_config, "use_task_one_hot", False):
            task_names = list(TRAIN_ENV_LIST_40)
            identity = jnp.eye(len(task_names), dtype=jnp.float32)
            task_embed = {
                task_name: identity[task_id]
                for task_id, task_name in enumerate(task_names)
            }
        elif use_te:
            task_embed = {
                task_name: jnp.asarray(value)
                for task_name, value in task_embed_source.items()
            }

        local_time = time.localtime()
        formatted_start_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        eval_env_config = MetaworldConfig(
            env_id="custom-mt-envs",
            terminate_on_success=False,
            use_one_hot=env_config_base.use_one_hot,
            envs_list=tasks,
        )
        env = eval_env_config.spawn(seed=seed + ckpt_stage * 100)
        stats = dict(central_model.stats)
        stats["current_test_envs"] = len(tasks)
        task_embed_list = [task_embed.get(task) for task in tasks]
        eval_model = central_model.replace(task_embed=task_embed_list, stats=stats)
        mean_success_rate, _, mean_per_task = eval_env_config.evaluate(
            env,
            eval_model,
            num_episodes=num_episodes,
        )
        env.close()

        local_time = time.localtime()
        formatted_end_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(
            f"\033[1;32m[SingleCkptEval] ckpt={ckpt_stage}, "
            f"{len(tasks)} tasks success={mean_success_rate:.4f}, "
            f"start={formatted_start_time}, end={formatted_end_time}\033[0m"
        )

    task_successes = [
        float(mean_per_task.get(task, 0.0))
        for task in tasks
    ]
    return ckpt_stage, task_successes

TRAIN_ENV_LIST_40 = [
    "reach-v3", "reach-wall-v3", "push-v3", "push-wall-v3", "hammer-v3",
    "button-press-v3", "button-press-topdown-v3", "button-press-wall-v3", "button-press-topdown-wall-v3", "push-back-v3",
    "drawer-open-v3", "drawer-close-v3", "window-open-v3", "window-close-v3", "door-open-v3",
    "door-close-v3", "door-lock-v3", "door-unlock-v3", "faucet-open-v3", "faucet-close-v3",
    "handle-press-v3", "handle-press-side-v3", "handle-pull-v3", "handle-pull-side-v3", "dial-turn-v3",
    "plate-slide-v3", "plate-slide-side-v3", "plate-slide-back-v3", "plate-slide-back-side-v3", "soccer-v3",
    "pick-out-of-hole-v3", "peg-insert-side-v3", "peg-unplug-side-v3", "bin-picking-v3", "shelf-place-v3",
    "stick-push-v3", "stick-pull-v3", "lever-pull-v3", "sweep-v3", "sweep-into-v3",
]


TRAIN_ENV_LIST = [
    "reach-v3", "reach-wall-v3", "push-v3", "push-wall-v3", "pick-place-v3",
    "button-press-v3", "button-press-topdown-v3", "button-press-wall-v3", "button-press-topdown-wall-v3", "push-back-v3",
    "drawer-open-v3", "drawer-close-v3", "window-open-v3", "window-close-v3", "door-open-v3",
    "door-close-v3", "door-lock-v3", "door-unlock-v3", "faucet-open-v3", "faucet-close-v3",
    "handle-press-v3", "handle-press-side-v3", "handle-pull-v3", "handle-pull-side-v3", "dial-turn-v3",
    "plate-slide-v3", "plate-slide-side-v3", "plate-slide-back-v3", "plate-slide-back-side-v3", "soccer-v3",
    "pick-out-of-hole-v3", "peg-insert-side-v3", "peg-unplug-side-v3", "bin-picking-v3", "shelf-place-v3",
    "stick-push-v3", "stick-pull-v3", "hammer-v3", "lever-pull-v3", "box-close-v3",
    "coffee-pull-v3", "coffee-push-v3", "coffee-button-v3", "sweep-v3", "sweep-into-v3",
]
