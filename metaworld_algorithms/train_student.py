"""
This script is used for testing distillation.
If you save workers' params, then you can use this to directly distill a central model.
"""
import os
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import json
import enum
import importlib
import contextlib
import pickle
import jax.numpy as jnp
import numpy as np
import wandb
import shutil
import time
import random
import pathlib
import multiprocessing as mp
import gc
import dataclasses
from concurrent.futures import ProcessPoolExecutor, as_completed
from orbax.checkpoint import PyTreeCheckpointer
from jaxtyping import Array
from dataclasses import dataclass, fields, is_dataclass
from typing import List, Optional
from collections import defaultdict
from collections.abc import Mapping

try:
    from metaworld.policies import ENV_POLICY_MAP
except ImportError:
    ENV_POLICY_MAP = {}
from metaworld_algorithms.config.envs import EnvConfig
try:
    from metaworld_algorithms.envs import MetaworldConfig
except Exception:
    MetaworldConfig = None
from gymnasium.vector.vector_env import AutoresetMode
from metaworld_algorithms.config.rl import AlgorithmConfig, OffPolicyTrainingConfig
from metaworld_algorithms.types import GymVectorEnv
from metaworld_algorithms.rl.algorithms import (
    get_algorithm_for_config, 
    Algorithm, 
    CKACPDConfig,
)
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


def _config_num_experts(config: AlgorithmConfig) -> int:
    network_config = getattr(getattr(config, "policy_config", None), "network_config", None)
    return int(getattr(network_config, "num_experts", 1))


def _stage_num_experts_from_meta(
    num_experts_meta: Mapping | None,
    stage_number: int,
) -> int | None:
    if not num_experts_meta:
        return None
    for key in (f"stage{stage_number}", str(stage_number), stage_number):
        if key not in num_experts_meta:
            continue
        try:
            return int(num_experts_meta[key])
        except (TypeError, ValueError):
            return None
    return None


def _infer_num_experts_from_params(params) -> int | None:
    candidates: list[int] = []

    def visit(node, path: tuple[str, ...]) -> None:
        if isinstance(node, Mapping):
            for key, value in node.items():
                visit(value, (*path, str(key).lower()))
            return
        shape = getattr(node, "shape", None)
        if shape is None or len(shape) == 0:
            return
        key_text = "/".join(path)
        is_router = (
            ("moe" in key_text and "gate" in key_text)
            or ("br_moe" in key_text and "expert_routers" in key_text)
        )
        is_expert_bank = (
            ("moe" in key_text and "experts" in key_text)
            or (
                "br_moe" in key_text
                and "experts" in key_text
                and "shared_expert" not in key_text
            )
        )
        if is_router:
            candidates.append(int(shape[-1]))
        elif is_expert_bank:
            candidates.append(int(shape[0]))

    visit(params, ())
    return max(candidates) if candidates else None


def _target_num_experts_for_eval(
    *,
    ckpt_stage: int,
    central_algorithm_config: AlgorithmConfig,
    loaded_params,
    stage_num_experts: Mapping | None = None,
    num_experts_to_add: list[int] | tuple[int, ...] | None = None,
    job_target_num_experts: int | None = None,
) -> int:
    candidates: list[int] = []
    if job_target_num_experts is not None:
        try:
            candidates.append(int(job_target_num_experts))
        except (TypeError, ValueError):
            pass
    meta_target = _stage_num_experts_from_meta(stage_num_experts, ckpt_stage)
    if meta_target is not None:
        candidates.append(int(meta_target))
    inferred = _infer_num_experts_from_params(loaded_params)
    if inferred is not None:
        candidates.append(int(inferred))
    target = _config_num_experts(central_algorithm_config)
    for value in list(num_experts_to_add or [])[: max(0, ckpt_stage - 1)]:
        try:
            target += int(value)
        except (TypeError, ValueError):
            continue
    candidates.append(int(target))
    return max(candidates)


@dataclass
class Run:
    run_name: str
    seed: int
    data_dir: pathlib.Path
    teacher_dir: pathlib.Path
    env: EnvConfig
    central_algorithm_config: AlgorithmConfig
    test_worker_config : AlgorithmConfig
    teacher_configs: dict[str, AlgorithmConfig] | None = None
    
    distill_batch_size: int = 256  # 每次蒸馏的批次大小
    num_steps: int = 16384         # 每个worker收集的数据量
    distill_total_steps: int = 2_000
    log_frequency: int = 100
    save_frequency: int = 500
    eval_frequency: int = 0
    eval_num_episodes: int = 10
    eval_terminate_on_success: bool = False
    ft_reference_eval_path: pathlib.Path | None = None
    plateau_threshold: float = 1e-5
    plateau_patience: int = 3
    disable_param_freeze: bool = False
    max_collect_devices: int = 1
    collect_workers_per_device: int = 1
    curriculum_tasks: list[str] | None = None
    # Keys used by training metadata may identify repeated task occurrences
    # (for example CW20's ``hammer-v1#1`` and ``hammer-v1#2``).  The values
    # remain the concrete task names accepted by the environment factory.
    task_instance_to_env_name: dict[str, str] | None = None
    stage_group_size: int = 1
    save_single_task_baselines: bool = True
    save_stage_zero_checkpoint: bool = False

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
    expansion_decision: str = "fixed"
    router_saturation_threshold: float = 0.5
    router_target_bias_boost: float = 1.0
    router_gate_freeze_warmup_steps: int = 1500

    def _router_saturation_decision(self, stage_number: int) -> tuple[int, list[int], dict]:
        usage = np.asarray(
            self.central_model.stats.get("router_stage_usage", []),
            dtype=np.float32,
        ).reshape((-1,))
        num_experts = int(getattr(self.central_model, "num_experts", 0))
        if usage.size == 0 or num_experts <= 0:
            decision = {
                "stage": stage_number,
                "available": False,
                "num_experts": num_experts,
                "threshold": float(self.router_saturation_threshold),
                "min_required_usage": 0.0,
                "usage": [],
                "underused_experts": [],
                "next_experts_to_add": 0,
            }
            return 0, [], decision

        usage = usage[:num_experts]
        min_required = float(self.router_saturation_threshold) / float(num_experts)
        underused = [
            int(index)
            for index, value in enumerate(usage)
            if float(value) < min_required
        ]
        saturated = len(underused) == 0
        next_add = (
            1
            if saturated and num_experts < int(self.max_experts)
            else 0
        )
        decision = {
            "stage": stage_number,
            "available": True,
            "num_experts": num_experts,
            "threshold": float(self.router_saturation_threshold),
            "min_required_usage": min_required,
            "usage": [float(value) for value in usage],
            "underused_experts": underused,
            "next_experts_to_add": int(next_add),
            "saturated": bool(saturated),
        }
        print(
            f"\033[1;36m[Router Saturation] stage={stage_number}, "
            f"min_required={min_required:.4f}, "
            f"min_usage={float(np.min(usage)):.4f}, "
            f"underused={underused}, next_add={next_add}\033[0m"
        )
        return int(next_add), underused, decision
    
    def __post_init__(self) -> None:
        self._timestamp = str(int(time.time()))
        self._wandb_enabled = False
        if int(self.eval_frequency) < 0:
            raise ValueError("eval_frequency must be non-negative.")
        if int(self.eval_frequency) > 0 and int(self.eval_num_episodes) <= 0:
            raise ValueError("eval_num_episodes must be positive when online evaluation is enabled.")
        if getattr(self.central_algorithm_config, "use_te", False):
            raise ValueError("The CPD/CKA-CPD student pipeline does not support TE.")
        get_algorithm_for_config(self.test_worker_config)
        if self.teacher_configs is not None:
            for teacher_config in self.teacher_configs.values():
                get_algorithm_for_config(teacher_config)

    def _get_data_dir(self) -> pathlib.Path:
        return self.data_dir.absolute() / self.run_name

    def _get_online_eval_meta_path(self) -> pathlib.Path:
        return self._get_data_dir() / "online_eval_meta.json"

    def _load_online_eval_meta(self) -> dict:
        path = self._get_online_eval_meta_path()
        if self.resume and path.exists():
            try:
                with open(path, "r") as handle:
                    payload = json.load(handle)
                if isinstance(payload, dict):
                    payload.setdefault("stage_curves", {})
                    return payload
            except (OSError, json.JSONDecodeError):
                print(f"[OnlineEval] Could not reuse malformed metadata: {path}")
        return {
            "run_name": self.run_name,
            "eval_frequency": int(self.eval_frequency),
            "eval_num_episodes": int(self.eval_num_episodes),
            "stage_curves": {},
        }

    def _save_online_eval_meta(self) -> None:
        path = self._get_online_eval_meta_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(self._online_eval_meta)
        payload["updated_at"] = time.strftime(
            "%Y-%m-%d %H:%M:%S",
            time.localtime(),
        )
        tmp_path = path.with_suffix(".tmp")
        with open(tmp_path, "w") as handle:
            json.dump(payload, handle, indent=4)
        os.replace(tmp_path, path)

    def _evaluate_online_stage(
        self,
        stage_number: int,
        current_tasks: list[str],
        model: Algorithm,
        checkpoint_progress: int,
    ) -> None:
        """Evaluate one stage checkpoint on CPU without touching pmap state."""
        if self.eval_frequency <= 0 or len(current_tasks) != 1:
            return
        cpu_devices = jax.devices("cpu")
        if not cpu_devices:
            raise RuntimeError("Online evaluation requires a CPU JAX device.")
        cpu = cpu_devices[0]
        eval_config = self._make_single_task_env_config(
            current_tasks[0],
            terminate_on_success=self.eval_terminate_on_success,
        )
        eval_env = None
        try:
            with jax.default_device(cpu):
                # ``model`` is the unreplicated snapshot supplied by CPD after
                # its multi-GPU update.  Move only policy parameters: moving
                # the whole CPD object would also visit non-array leaves such
                # as CPDConfig, which JAX cannot place on a device.
                cpu_params = jax.device_put(model.policy.params, cpu)
                eval_model = model.replace(
                    policy=model.policy.replace(params=cpu_params),
                )
                stats = dict(eval_model.stats)
                stats["current_test_envs"] = len(current_tasks)
                eval_model = eval_model.replace(stats=stats)
                eval_env = eval_config.spawn(
                    seed=self.seed + stage_number * 100_000 + checkpoint_progress
                )
                mean_success, mean_return, mean_per_task = eval_config.evaluate(
                    eval_env,
                    eval_model,
                    num_episodes=int(self.eval_num_episodes),
                )
        finally:
            if eval_env is not None:
                eval_env.close()

        stage_key = f"stage{stage_number}"
        stage_data = self._online_eval_meta.setdefault("stage_curves", {}).setdefault(
            stage_key,
            {
                "task": current_tasks[0],
                "evaluations": [],
            },
        )
        stage_data["task"] = current_tasks[0]
        evaluations = [
            item
            for item in stage_data.get("evaluations", [])
            if int(item.get("epoch", -1)) != int(checkpoint_progress)
        ]
        evaluations.append(
            {
                "epoch": int(checkpoint_progress),
                "relative_progress": float(checkpoint_progress)
                / max(1, int(getattr(self, "distill_num_epochs", checkpoint_progress))),
                "mean_success": float(mean_success),
                "mean_return": float(mean_return),
                "success_per_task": {
                    current_tasks[0]: float(
                        mean_per_task.get(
                            self._resolve_env_task_name(current_tasks[0]),
                            mean_success,
                        )
                    )
                },
            }
        )
        stage_data["evaluations"] = sorted(
            evaluations,
            key=lambda item: int(item.get("epoch", 0)),
        )
        self._save_online_eval_meta()
        print(
            f"[OnlineEval] stage={stage_number}, epoch={checkpoint_progress}, "
            f"task={current_tasks[0]}, success={float(mean_success):.4f}"
        )

    def _finalize_online_eval(self) -> None:
        if self.eval_frequency <= 0:
            return
        if not self._online_eval_meta.get("stage_curves"):
            self._save_online_eval_meta()
            print("[OnlineEval] No single-task stages; skipping curve/FT finalization.")
            return
        reference_meta = None
        if self.ft_reference_eval_path is not None:
            reference_path = pathlib.Path(self.ft_reference_eval_path).expanduser()
            if not reference_path.exists():
                raise FileNotFoundError(
                    f"Missing FT reference online evaluation: {reference_path}"
                )
            with open(reference_path, "r") as handle:
                reference_meta = json.load(handle)
            from metaworld_algorithms.cw_v1.metrics import compute_online_auc_ft

            forward_transfer = compute_online_auc_ft(
                reference_meta,
                self._online_eval_meta,
            )
            self._online_eval_meta["forward_transfer"] = forward_transfer
            self._online_eval_meta["average_forward_transfer_raw"] = forward_transfer[
                "average_forward_transfer_raw"
            ]
            self._online_eval_meta["average_forward_transfer_normalized"] = forward_transfer[
                "average_forward_transfer_normalized"
            ]
            self._online_eval_meta["ft_reference_eval_path"] = str(reference_path)
        self._save_online_eval_meta()
        from metaworld_algorithms.cw_v1.metrics import write_online_eval_plot

        plot_path = write_online_eval_plot(
            self._get_data_dir(),
            self._online_eval_meta,
            reference_meta=reference_meta,
        )
        self._online_eval_meta["plot_path"] = str(plot_path)
        self._save_online_eval_meta()

    def _get_stage_meta_path(self) -> pathlib.Path:
        return self._get_data_dir() / "stages_meta.json"

    def _get_cka_state_dir(self) -> pathlib.Path:
        return self._get_data_dir() / "cka_state"

    def _get_latest_cka_state_dir(self) -> pathlib.Path:
        return self._get_cka_state_dir() / "latest"
    
    def _get_teacher_dir(self) -> pathlib.Path:
        return self.teacher_dir.absolute()
    
    def _get_teacher_config(self, task_name: str) -> AlgorithmConfig:
        if self.teacher_configs is None:
            return self.test_worker_config
        return self.teacher_configs.get(
            task_name,
            self.teacher_configs.get("DEFAULT", self.test_worker_config),
        )

    def _get_curriculum_tasks(self) -> list[str]:
        if self.curriculum_tasks is not None:
            return list(self.curriculum_tasks)
        task_sequence = getattr(self.env, "task_sequence", None)
        if task_sequence is not None:
            return list(task_sequence)
        return list(TRAIN_ENV_LIST_40)

    def _resolve_env_task_name(self, task_name: str) -> str:
        mapping = self.task_instance_to_env_name or {}
        return str(mapping.get(task_name, task_name))

    def _make_single_task_env_config(
        self,
        task_name: str,
        *,
        terminate_on_success: bool,
    ) -> EnvConfig:
        make_single = getattr(self.env, "make_single_task_config", None)
        env_task_name = self._resolve_env_task_name(task_name)
        if callable(make_single):
            return make_single(
                env_task_name,
                terminate_on_success=terminate_on_success,
            )
        if MetaworldConfig is None:
            raise RuntimeError(
                "MetaworldConfig is unavailable in this environment and the "
                "active EnvConfig does not provide make_single_task_config()."
            )
        return MetaworldConfig(
            env_id="MT1",
            env_name=env_task_name,
            terminate_on_success=terminate_on_success,
            use_one_hot=False,
        )

    def _init_central_model(self) -> Algorithm:
        algorithm_cls = get_algorithm_for_config(self.central_algorithm_config)
        central_model = algorithm_cls.initialize(
            self.central_algorithm_config, self.env, seed=self.seed
        )
        print("initialized central model")
        return central_model
    
    def _init_workers(self, sample_env: List[str]) -> List[Worker]:
        workers = []
        checkpointer = PyTreeCheckpointer()
        # Assert that saved workers' quantity equals to sample_env
        for worker_id, task_name in enumerate(sample_env):
            teacher_config = self._get_teacher_config(task_name)
            algorithm_cls = get_algorithm_for_config(teacher_config)
            worker_env = self._make_single_task_env_config(
                task_name,
                terminate_on_success=True,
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
        target_num_episodes: int | None = None,
        episode_length: int | None = None,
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

        if target_num_episodes is not None and episode_length is not None:
            final_data = self._rollout_lists_to_episode_dataset(
                data,
                episode_length=int(episode_length),
                target_num_episodes=int(target_num_episodes),
            )
        else:
            final_data = {
                "observations": np.reshape(
                    np.stack(data["observations"]),
                    (-1, data["observations"][0].shape[-1]),
                )[:sample_limit],
                "action_means": np.reshape(
                    np.stack(data["action_means"]),
                    (-1, data["action_means"][0].shape[-1]),
                )[:sample_limit],
                "action_stds": np.reshape(
                    np.stack(data["action_stds"]),
                    (-1, data["action_stds"][0].shape[-1]),
                )[:sample_limit],
                "rewards": np.reshape(np.stack(data["rewards"]), (-1,))[:sample_limit],
                "dones": np.reshape(np.stack(data["dones"]), (-1,))[:sample_limit],
                "timesteps": np.reshape(np.stack(data["timesteps"]), (-1,))[:sample_limit],
                "task_id": np.reshape(np.stack(data["task_id"]), (-1,))[:sample_limit],
            }
        return final_data, current_agent

    @staticmethod
    def _rollout_lists_to_episode_dataset(
        data: defaultdict,
        episode_length: int,
        target_num_episodes: int | None = None,
    ) -> dict[str, Array]:
        """Convert vector-env rollout lists [time, env, ...] to [episode, time, ...]."""
        stacked = {
            key: np.asarray(jax.device_get(np.stack(values)))
            for key, values in data.items()
        }
        return Run._rollout_arrays_to_episode_dataset(
            stacked,
            episode_length=episode_length,
            target_num_episodes=target_num_episodes,
        )

    @staticmethod
    def _rollout_arrays_to_episode_dataset(
        dataset: dict[str, Array],
        episode_length: int,
        target_num_episodes: int | None = None,
    ) -> dict[str, Array]:
        """Convert rollout arrays [time, env, ...] to [episode, time, ...]."""
        if episode_length <= 0:
            raise ValueError("episode_length must be positive.")

        stacked = {
            key: np.asarray(jax.device_get(value))
            for key, value in dataset.items()
        }
        observations = stacked["observations"]
        if observations.ndim < 3:
            observations = observations[:, None, ...]
        num_steps, num_envs = observations.shape[:2]
        complete_chunks = num_steps // episode_length
        if complete_chunks <= 0:
            raise ValueError(
                f"Collected {num_steps} steps, fewer than one episode of "
                f"length {episode_length}."
            )

        max_episodes = complete_chunks * num_envs
        episode_count = (
            min(max_episodes, int(target_num_episodes))
            if target_num_episodes is not None
            else max_episodes
        )
        final_data = {}
        for key, value in stacked.items():
            array = np.asarray(value)
            if array.ndim == 1:
                array = array[:, None]
            elif array.shape[0] == num_steps and array.ndim >= 2 and array.shape[1] != num_envs:
                array = array[:, None, ...]

            trimmed = array[: complete_chunks * episode_length]
            episode_shape = (
                complete_chunks,
                episode_length,
                num_envs,
                *trimmed.shape[2:],
            )
            episodes = trimmed.reshape(episode_shape)
            episodes = np.swapaxes(episodes, 1, 2)
            episodes = episodes.reshape(
                complete_chunks * num_envs,
                episode_length,
                *trimmed.shape[2:],
            )
            final_data[key] = np.asarray(episodes[:episode_count])
        return final_data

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
        episode_length = int(getattr(env_config, "max_episode_steps", 500))
        target_episodes = max(1, int(np.ceil(num_steps / episode_length)))
        episodes_per_env = max(1, int(np.ceil(target_episodes / num_envs)))
        vector_steps = episodes_per_env * episode_length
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
                target_num_episodes=target_episodes,
                episode_length=episode_length,
            )
        finally:
            env.close()
        new_key = jax.random.fold_in(teacher_algorithm.key, vector_steps * num_envs)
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
            env_config = self._make_single_task_env_config(
                env_name,
                terminate_on_success=False,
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
                episode_length = int(getattr(env_config, "max_episode_steps", 500))
                target_episodes = max(1, int(np.ceil(steps / episode_length)))
                expert_steps = target_episodes * episode_length
                print(
                    f"Collecting {target_episodes} episode(s) "
                    f"({expert_steps} steps) of distillation data from "
                    f"worker {worker_id} using expert policy..."
                )
                distillation_dataset, _ = worker.algorithm._collect_expert_data(
                    worker_env,
                    num_steps=expert_steps,
                    worker_id=worker.worker_id,
                    env_name=env_name,
                )
                distillation_dataset = self._rollout_arrays_to_episode_dataset(
                    distillation_dataset,
                    episode_length=episode_length,
                    target_num_episodes=target_episodes,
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
                episode_length = int(getattr(env_config, "max_episode_steps", 500))
                target_episodes = max(1, int(np.ceil(steps / episode_length)))
                print(
                    f"Collecting {target_episodes} episode(s) "
                    f"(about {steps} requested steps) of distillation data "
                    f"from worker {worker_id} using teacher policy on "
                    f"{num_collect_devices} device(s), "
                    f"{num_collect_shards} env shard(s)..."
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

            expected_obs_dim = self.env.observation_space.shape[-1]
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
                    k: np.concatenate([accumulated_dataset[k], distillation_dataset[k]], axis=0)
                    for k in accumulated_dataset.keys()
                }

            if self.use_replay:
                replay_buffer[env_name] = self._build_replay_dataset(
                    distillation_dataset,
                    replay_ratio=self.replay_ratio,
                    seed=self.seed + worker_id,
                )
                print(
                    "[Collect Workers] Replay dataset shape: "
                    f"{replay_buffer[env_name]['observations'].shape}"
                )
            else:
                print("[Collect Workers] Replay disabled; skipping replay dataset.")
            # print(f"[Collect Workers] Add {len(best_traj)} trajs to replay buffer.")

            # Clean up
            if worker_env is not None:
                worker_env.close()

        return accumulated_dataset, replay_buffer

    @staticmethod
    def _dataset_sample_count(dataset: dict[str, Array]) -> int:
        observations = dataset["observations"]
        if observations.ndim >= 3:
            return int(observations.shape[0] * observations.shape[1])
        return int(observations.shape[0])

    @staticmethod
    def _mark_replay_dataset(
        dataset: dict[str, Array],
        is_replay: bool,
    ) -> dict[str, Array]:
        marked = dict(dataset)
        observations = marked["observations"]
        replay_shape = observations.shape[:-1]
        fill = 1.0 if is_replay else 0.0
        marked["is_replay"] = np.full(replay_shape, fill, dtype=np.float32)
        return marked

    @staticmethod
    def _flatten_dataset_to_steps(dataset: dict[str, Array]) -> dict[str, Array]:
        """Flatten [episode, step, ...] datasets to single-step samples."""
        observations = np.asarray(jax.device_get(dataset["observations"]))
        if observations.ndim < 3:
            return {
                key: np.asarray(jax.device_get(value))
                for key, value in dataset.items()
            }

        episode_prefix = observations.shape[:-1]
        flat = {}
        for key, value in dataset.items():
            array = np.asarray(jax.device_get(value))
            if array.shape[: len(episode_prefix)] == episode_prefix:
                suffix = array.shape[len(episode_prefix):]
                flat[key] = array.reshape((-1, *suffix))
            elif array.ndim >= 3:
                flat[key] = array.reshape((-1, array.shape[-1]))
            else:
                flat[key] = array
        return flat

    @staticmethod
    def _build_replay_dataset(
        dataset: dict[str, Array],
        replay_ratio: float,
        seed: int,
    ) -> dict[str, Array]:
        """Store a random subset of complete distillation episodes."""
        if not 0.0 < replay_ratio <= 1.0:
            raise ValueError("replay_ratio must be in (0, 1]")

        observations = dataset["observations"]
        total_size = int(observations.shape[0])
        replay_size = max(1, int(np.ceil(total_size * replay_ratio)))
        rng = np.random.default_rng(seed)
        indices = rng.choice(total_size, size=replay_size, replace=False)
        indices = np.sort(indices)

        return {
            key: value[indices]
            for key, value in dataset.items()
            if key != "is_replay"
        }

    def _router_replay_enabled(self) -> bool:
        config = self.central_algorithm_config
        return (
            float(getattr(config, "router_replay_loss_coef", 0.0)) > 0.0
            or float(getattr(config, "router_current_target_loss_coef", 0.0)) > 0.0
        )

    def _router_num_blocks(self) -> int:
        return int(
            getattr(
                getattr(self.central_algorithm_config, "policy_config", None),
                "block_depth",
                1,
            )
        )

    def _ensure_router_replay_fields(
        self,
        dataset: dict[str, Array],
        *,
        num_experts: int,
        available_default: bool,
    ) -> dict[str, Array]:
        dataset = dict(dataset)
        observations = np.asarray(jax.device_get(dataset["observations"]))
        sample_prefix = observations.shape[:-1]
        num_blocks = self._router_num_blocks()

        mask = dataset.get("router_allowed_expert_mask", None)
        if mask is None:
            mask_array = np.zeros(
                (*sample_prefix, num_blocks, int(num_experts)),
                dtype=np.float32,
            )
        else:
            mask_array = np.asarray(jax.device_get(mask), dtype=np.float32)
            if mask_array.shape[: len(sample_prefix)] != sample_prefix:
                mask_array = np.broadcast_to(
                    mask_array,
                    (*sample_prefix, *mask_array.shape[-2:]),
                ).copy()
            old_experts = int(mask_array.shape[-1])
            if old_experts < int(num_experts):
                pad_width = [(0, 0)] * mask_array.ndim
                pad_width[-1] = (0, int(num_experts) - old_experts)
                mask_array = np.pad(mask_array, pad_width)
            elif old_experts > int(num_experts):
                mask_array = mask_array[..., : int(num_experts)]
        dataset["router_allowed_expert_mask"] = mask_array.astype(np.float32)

        available = dataset.get("router_target_available", None)
        if available is None:
            fill = 1.0 if available_default and np.any(mask_array) else 0.0
            available_array = np.full(sample_prefix, fill, dtype=np.float32)
        else:
            available_array = np.asarray(jax.device_get(available), dtype=np.float32)
            if available_array.shape != sample_prefix:
                available_array = np.broadcast_to(available_array, sample_prefix).copy()
        if not np.any(mask_array):
            available_array = np.zeros(sample_prefix, dtype=np.float32)
        dataset["router_target_available"] = available_array.astype(np.float32)
        return dataset

    def _annotate_replay_router_targets(
        self,
        replay_buffer: dict[str, dict[str, Array]],
    ) -> dict[str, dict[str, Array]]:
        if not self._router_replay_enabled() or not replay_buffer:
            return replay_buffer
        if not hasattr(self.central_model, "policy"):
            return replay_buffer

        num_experts = int(getattr(self.central_model, "num_experts", 1))
        experts_per_task = max(
            1,
            min(
                num_experts,
                int(
                    getattr(
                        self.central_algorithm_config,
                        "router_replay_experts_per_task",
                        2,
                    )
                ),
            ),
        )
        annotated: dict[str, dict[str, Array]] = {}
        batch_size = max(1, min(int(self.distill_batch_size), 8192))
        for task_name, dataset in replay_buffer.items():
            observations = np.asarray(jax.device_get(dataset["observations"]))
            sample_prefix = observations.shape[:-1]
            flat_obs = observations.reshape((-1, observations.shape[-1]))
            counts = None
            for start in range(0, flat_obs.shape[0], batch_size):
                obs_batch = jnp.asarray(flat_obs[start : start + batch_size])
                _, aux_info = self.central_model.policy.apply_fn(
                    self.central_model.policy.params,
                    obs_batch,
                    deterministic=True,
                    rngs={"dropout": jax.random.PRNGKey(0)},
                )
                expert_ids = aux_info.get("expert_assignments", None)
                if expert_ids is None:
                    continue
                ids = np.asarray(jax.device_get(expert_ids), dtype=np.int32)
                if ids.ndim != 4:
                    continue
                if counts is None:
                    counts = np.zeros((ids.shape[0], num_experts), dtype=np.float64)
                for block_idx in range(ids.shape[0]):
                    block_ids = ids[block_idx].reshape(-1)
                    block_ids = block_ids[
                        (block_ids >= 0)
                        & (block_ids < num_experts)
                    ]
                    if block_ids.size == 0:
                        continue
                    counts[block_idx] += np.bincount(
                        block_ids,
                        minlength=num_experts,
                    )[:num_experts]

            dataset = dict(dataset)
            if counts is None or not np.any(counts):
                annotated[task_name] = self._ensure_router_replay_fields(
                    dataset,
                    num_experts=num_experts,
                    available_default=False,
                )
                print(f"[Router Replay] No router targets for {task_name}; saved plain ER.")
                continue

            mask = np.zeros_like(counts, dtype=np.float32)
            for block_idx in range(counts.shape[0]):
                order = np.argsort(-counts[block_idx])
                selected = [
                    expert
                    for expert in order[:experts_per_task]
                    if counts[block_idx, expert] > 0
                ]
                if not selected:
                    continue
                mask[block_idx, selected] = 1.0
            full_mask = np.broadcast_to(
                mask,
                (*sample_prefix, *mask.shape),
            ).copy()
            dataset["router_allowed_expert_mask"] = full_mask.astype(np.float32)
            dataset["router_target_available"] = np.full(
                sample_prefix,
                1.0 if np.any(mask) else 0.0,
                dtype=np.float32,
            )
            annotated[task_name] = dataset
            selected_by_block = [
                np.where(mask[block_idx] > 0)[0].astype(int).tolist()
                for block_idx in range(mask.shape[0])
            ]
            print(
                f"[Router Replay] task={task_name}, "
                f"allowed_experts={selected_by_block}"
            )
        return annotated

    def _merge_replay_before_update(
        self,
        current_dataset: dict[str, Array],
        previous_tasks: list[str],
        previous_task_success: dict[str, float] | None = None,
    ) -> dict[str, Array]:
        """Merge current data with replay under a current-data-sized budget.

        ``replay_merge_ratio`` is interpreted as:

            max_replay_samples = current_samples * replay_merge_ratio

        Replay files are loaded lazily by task. Historical tasks are sampled in
        a random order because this training flow does not require online eval
        scores to prioritize replay.
        """
        del previous_task_success
        if not previous_tasks:
            return self._flatten_dataset_to_steps(
                self._ensure_router_replay_fields(
                    self._mark_replay_dataset(current_dataset, False),
                    num_experts=int(getattr(self.central_model, "num_experts", 1)),
                    available_default=False,
                )
            )
        # if not 0.0 < self.replay_merge_ratio <= 1.0:
        #     raise ValueError("replay_merge_ratio must be in (0, 1]")

        current_size = self._dataset_sample_count(current_dataset)
        replay_budget = int(current_size * self.replay_merge_ratio)
        if replay_budget <= 0:
            return self._flatten_dataset_to_steps(
                self._ensure_router_replay_fields(
                    self._mark_replay_dataset(current_dataset, False),
                    num_experts=int(getattr(self.central_model, "num_experts", 1)),
                    available_default=False,
                )
            )

        replay_dir = self._get_replay_buffer_dir()
        if not replay_dir.exists():
            return self._flatten_dataset_to_steps(
                self._ensure_router_replay_fields(
                    self._mark_replay_dataset(current_dataset, False),
                    num_experts=int(getattr(self.central_model, "num_experts", 1)),
                    available_default=False,
                )
            )

        task_priority = list(previous_tasks)
        replay_datasets = []
        rng = np.random.default_rng(self.seed + int(self.central_model.stats.get("step", 0)))
        rng.shuffle(task_priority)
        loaded_tasks = []
        remaining_budget = replay_budget
        for task_name in task_priority:
            if remaining_budget <= 0:
                break
            task_dataset = self._load_replay_dataset(task_name)
            if task_dataset is None:
                continue
            if (
                task_dataset["observations"].ndim
                != current_dataset["observations"].ndim
            ):
                print(
                    f"[Replay] Skip incompatible replay file for {task_name}: "
                    f"current_ndim={current_dataset['observations'].ndim}, "
                    f"replay_ndim={task_dataset['observations'].ndim}."
                )
                continue
            total_size = self._dataset_sample_count(task_dataset)
            if total_size <= 0:
                continue
            observations = task_dataset["observations"]
            if observations.ndim >= 3:
                episode_len = int(observations.shape[1])
                total_episodes = int(observations.shape[0])
                sample_episodes = min(
                    total_episodes,
                    max(1, int(np.ceil(remaining_budget / episode_len))),
                )
                if sample_episodes < total_episodes:
                    indices = rng.choice(
                        total_episodes,
                        size=sample_episodes,
                        replace=False,
                    )
                    indices = np.sort(indices)
                    task_dataset = {
                        key: value[indices]
                        for key, value in task_dataset.items()
                    }
                sample_size = sample_episodes * episode_len
            else:
                sample_size = min(total_size, remaining_budget)
                indices = rng.choice(total_size, size=sample_size, replace=False)
                indices = np.sort(indices)
                task_dataset = {
                    key: value[indices]
                    for key, value in task_dataset.items()
                }
            task_dataset = self._mark_replay_dataset(task_dataset, True)
            task_dataset = self._ensure_router_replay_fields(
                task_dataset,
                num_experts=int(getattr(self.central_model, "num_experts", 1)),
                available_default=True,
            )
            replay_datasets.append(task_dataset)
            loaded_tasks.append((task_name, sample_size))
            remaining_budget -= sample_size

        if not replay_datasets:
            return self._flatten_dataset_to_steps(
                self._ensure_router_replay_fields(
                    self._mark_replay_dataset(current_dataset, False),
                    num_experts=int(getattr(self.central_model, "num_experts", 1)),
                    available_default=False,
                )
            )

        current_dataset = self._mark_replay_dataset(current_dataset, False)
        current_dataset = self._ensure_router_replay_fields(
            current_dataset,
            num_experts=int(getattr(self.central_model, "num_experts", 1)),
            available_default=False,
        )
        merged = {
            key: np.concatenate(
                [current_dataset[key]] + [dataset[key] for dataset in replay_datasets],
                axis=0,
            )
            for key in current_dataset
        }
        print(
            f"[Replay] current={self._dataset_sample_count(current_dataset)}, "
            f"replay={self._dataset_sample_count(merged) - self._dataset_sample_count(current_dataset)}, "
            f"budget={replay_budget}, merged={self._dataset_sample_count(merged)}, "
            f"tasks={loaded_tasks}"
        )
        return self._flatten_dataset_to_steps(merged)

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
                key: np.asarray(data[key])
                for key in data.files
            }

    def _load_external_best_task_success(self) -> dict[str, float]:
        """Read watcher results when they are available, without touching stage metadata."""
        data_dir = self._get_data_dir()
        eval_meta_path = data_dir / "student_eval_meta.json"
        legacy_eval_meta_path = data_dir / "eval_stages_meta.json"
        legacy_results_path = data_dir / "checkpoint_eval_success.npy"
        legacy_meta_path = data_dir / "checkpoint_eval_meta.json"
        if eval_meta_path.exists():
            meta_path = eval_meta_path
        elif legacy_eval_meta_path.exists():
            meta_path = legacy_eval_meta_path
        elif legacy_results_path.exists() and legacy_meta_path.exists():
            meta_path = legacy_meta_path
        else:
            return {}
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            matrix_payload = meta.get("checkpoint_eval_success")
            if matrix_payload is not None:
                matrix = np.asarray(matrix_payload, dtype=np.float32)
            elif legacy_results_path.exists():
                matrix = np.load(legacy_results_path)
            else:
                return {}
            tasks = list(meta.get("tasks", []))
            best_checkpoints = meta.get("best_checkpoints", {})
            scores: dict[str, float] = {}
            for stage_key, checkpoint_id in best_checkpoints.items():
                stage_number = int(stage_key)
                if stage_number < 1 or stage_number > matrix.shape[0]:
                    continue
                row = matrix[stage_number - 1]
                for task_index, task_name in enumerate(tasks):
                    value = float(row[task_index])
                    if np.isfinite(value):
                        scores[task_name] = value
            return scores
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            # The watcher may be between its atomic metadata and npy writes.
            return {}

    def _evaluate_or_load_teacher_success_rates(
        self,
        task_names: list[str],
        num_episodes: int,
        stage_tasks: dict[int, list[str]],
        eval_meta_path: pathlib.Path,
    ) -> tuple[dict[str, float], dict]:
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
            and int(eval_meta.get("teacher_num_episodes", -1)) == int(num_episodes)
            and all(task in cached_rates for task in task_names)
        ):
            print(
                f"\033[1;36m[Eval] Reusing teacher success rates from "
                f"{eval_meta_path}\033[0m"
            )
            return {task: float(cached_rates[task]) for task in task_names}, eval_meta

        print(
            f"\033[1;36m[Eval] Evaluating {len(task_names)} teacher(s) "
            f"for ratio metrics...\033[0m"
        )
        checkpointer = PyTreeCheckpointer()
        teacher_success_rates: dict[str, float] = {}
        for worker_id, task_name in enumerate(task_names):
            teacher_config = self._get_teacher_config(task_name)
            algorithm_cls = get_algorithm_for_config(teacher_config)
            teacher_env_config = self._make_single_task_env_config(
                task_name,
                terminate_on_success=True,
            )
            teacher_algorithm = algorithm_cls.initialize(
                teacher_config,
                teacher_env_config,
                seed=self.seed + worker_id,
            )
            teacher_params = checkpointer.restore(self._get_teacher_dir() / task_name)
            teacher_algorithm = teacher_algorithm.replace(
                policy=teacher_algorithm.policy.replace(params=teacher_params)
            )

            eval_env_config = self._make_single_task_env_config(
                task_name,
                terminate_on_success=self.eval_terminate_on_success,
            )
            env = eval_env_config.spawn(seed=self.seed + 10_000 + worker_id)
            if env.autoreset_mode != AutoresetMode.SAME_STEP:
                env.autoreset_mode = AutoresetMode.SAME_STEP
            try:
                mean_success, _, _ = eval_env_config.evaluate(
                    env,
                    teacher_algorithm,
                    num_episodes=num_episodes,
                )
            finally:
                env.close()
            teacher_success_rates[task_name] = float(mean_success)
            print(
                f"[Eval Teacher] {worker_id + 1}/{len(task_names)} "
                f"{task_name}: success={float(mean_success):.4f}"
            )
            del env, teacher_algorithm, teacher_params
            gc.collect()
            if hasattr(jax, "clear_caches"):
                jax.clear_caches()

        eval_meta.update(
            {
                "tasks": task_names,
                "stage_tasks": {
                    f"stage{stage}": tasks
                    for stage, tasks in sorted(stage_tasks.items())
                },
                "teacher_num_episodes": int(num_episodes),
                "teacher_success_rates": teacher_success_rates,
                "teacher_evaluated_at": time.strftime(
                    "%Y-%m-%d %H:%M:%S",
                    time.localtime(),
                ),
            }
        )
        tmp_path = eval_meta_path.with_suffix(".tmp")
        with open(tmp_path, "w") as f:
            json.dump(eval_meta, f, indent=4)
        os.replace(tmp_path, eval_meta_path)
        if hasattr(jax, "clear_caches"):
            jax.clear_caches()
        return teacher_success_rates, eval_meta
    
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

    def _save_stage_checkpoint(
        self,
        stage_number: int,
        checkpoint_progress: int,
        *,
        model: Algorithm | None = None,
        prefix: str = "",
    ) -> None:
        """Persist a train-only checkpoint without evaluating the model.

        ``checkpoint_progress`` is an epoch label for epoch-mode distillation.
        The model still retains its cumulative optimizer step in ``stats``.
        ``prefix='base'`` is used for single-task FT reference checkpoints.
        """
        checkpoint_name = (
            f"{prefix}_{int(checkpoint_progress)}"
            if prefix
            else str(int(checkpoint_progress))
        )
        checkpoint_dir = (
            self._get_data_dir()
            / f"stage_{stage_number}"
            / "checkpoints"
            / checkpoint_name
        )
        checkpoint_dir.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint_dir.exists():
            shutil.rmtree(checkpoint_dir)
        checkpoint_model = self.central_model if model is None else model
        PyTreeCheckpointer().save(
            checkpoint_dir.absolute(),
            checkpoint_model.policy.params,
        )
        # The watcher only considers checkpoints with this marker. This avoids
        # restoring an Orbax directory while the training process is writing it.
        (checkpoint_dir.parent / f".{checkpoint_dir.name}.complete").touch()
        print(
            f"\033[1;34m[Checkpoint] Saved stage {stage_number} "
            f"progress={int(checkpoint_progress)} prefix={prefix or 'student'} "
            f"optimizer_step={int(checkpoint_model.stats.get('step', 0))} "
            f"to {checkpoint_dir}\033[0m"
        )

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

    def _regularizer_state_path(self, stage_number: int) -> pathlib.Path:
        return (
            self._get_data_dir()
            / "regularizer_state"
            / f"stage_{int(stage_number)}.pkl"
        )

    def _save_continual_regularizer_state(self, stage_number: int) -> None:
        keys = ("ewc_fisher", "ewc_reference_params", "kl_reference_params")
        payload = {
            key: self.central_model.stats[key]
            for key in keys
            if key in self.central_model.stats
        }
        if not payload:
            return
        output_path = self._regularizer_state_path(stage_number)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_suffix(".tmp")
        with open(tmp_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, output_path)
        print(
            f"[Regularizer] Saved continual state for stage {stage_number} "
            f"to {output_path}"
        )

    def _load_continual_regularizer_state(self, stage_number: int) -> None:
        state_path = self._regularizer_state_path(stage_number)
        if not state_path.exists():
            print(
                f"[Regularizer] No saved continual state for stage {stage_number} "
                f"at {state_path}; continuing without it."
            )
            return
        with open(state_path, "rb") as f:
            payload = pickle.load(f)
        stats = dict(self.central_model.stats)
        stats.update(payload)
        self.central_model = self.central_model.replace(stats=stats)
        print(
            f"[Regularizer] Loaded continual state for stage {stage_number} "
            f"from {state_path}"
        )

    def _stage_checkpoint_paths(
        self,
        stage_number: int,
        prefix: str = "",
    ) -> list[pathlib.Path]:
        checkpoint_dir = self._get_data_dir() / f"stage_{stage_number}" / "checkpoints"
        if not checkpoint_dir.exists():
            return []
        paths = []
        for path in checkpoint_dir.iterdir():
            if not path.is_dir():
                continue
            if prefix:
                expected_prefix = f"{prefix}_"
                if not path.name.startswith(expected_prefix):
                    continue
                progress_name = path.name[len(expected_prefix):]
                if not progress_name.isdigit():
                    continue
            elif not path.name.isdigit():
                continue
            marker = checkpoint_dir / f".{path.name}.complete"
            if marker.exists():
                paths.append(path)
        return sorted(
            paths,
            key=lambda path: int(path.name[len(prefix) + 1:]) if prefix else int(path.name),
        )

    def _latest_stage_checkpoint(self, stage_number: int) -> pathlib.Path | None:
        paths = self._stage_checkpoint_paths(stage_number)
        return paths[-1] if paths else None

    def _stage_baseline_checkpoint_paths(self, stage_number: int) -> list[pathlib.Path]:
        return self._stage_checkpoint_paths(stage_number, prefix="base")

    def _stage_progress_target(self) -> int:
        distill_epochs = getattr(self, "distill_num_epochs", None)
        if distill_epochs is not None:
            return int(distill_epochs)
        return int(self.distill_total_steps)

    def _single_task_baseline_config(self) -> AlgorithmConfig:
        """Return the same policy config without continual regularization."""
        config = self.central_algorithm_config
        overrides = {}
        for field_name, value in {
            "continual_regularization": "none",
            "ewc_lambda": 0.0,
            "kl_lambda": 0.0,
            "router_replay_loss_coef": 0.0,
            "router_current_target_loss_coef": 0.0,
            "router_task_specialization_num_tasks": 1,
        }.items():
            if hasattr(config, field_name):
                overrides[field_name] = value
        return dataclasses.replace(config, **overrides)

    def _single_task_baselines_enabled(self) -> bool:
        return bool(getattr(self, "save_single_task_baselines", True)) and int(
            getattr(self, "stage_group_size", 1)
        ) == 1 and hasattr(self, "distill_num_epochs")

    def _train_single_task_baseline(
        self,
        stage_number: int,
        current_tasks: list[str],
        dataset_current_stage: dict[str, Array],
    ) -> None:
        """Train a fresh same-architecture reference model for FT."""
        if not self._single_task_baselines_enabled():
            return
        if len(current_tasks) != 1:
            raise ValueError(
                "Single-task FT baselines require exactly one task per stage; "
                f"got stage {stage_number}: {current_tasks}."
            )
        target_progress = self._stage_progress_target()
        existing = self._stage_baseline_checkpoint_paths(stage_number)
        if self.resume and existing:
            last_progress = int(existing[-1].name.split("_", maxsplit=1)[1])
            if last_progress >= target_progress:
                print(
                    f"[Baseline] Reusing completed baseline checkpoints for stage "
                    f"{stage_number}: {existing[-1]}"
                )
                return

        baseline_config = self._single_task_baseline_config()
        algorithm_cls = get_algorithm_for_config(baseline_config)
        baseline_env = self._make_single_task_env_config(
            current_tasks[0],
            terminate_on_success=False,
        )
        baseline_model = algorithm_cls.initialize(
            baseline_config,
            baseline_env,
            seed=self.seed + 100_000 + stage_number,
        )

        baseline_dataset = {
            key: np.asarray(jax.device_get(value))
            for key, value in dataset_current_stage.items()
        }
        for key in ("task_id", "task_ids", "replay_task_id"):
            if key in baseline_dataset:
                baseline_dataset[key] = np.zeros_like(baseline_dataset[key])
        baseline_dataset.pop("is_replay", None)
        baseline_dataset = self._flatten_dataset_to_steps(baseline_dataset)
        stats = dict(baseline_model.stats)
        effective_devices = max(1, min(jax.local_device_count(), 4))
        updates_per_epoch = int(
            np.ceil(
                self._dataset_sample_count(baseline_dataset)
                / max(1, int(self.distill_batch_size) * effective_devices)
            )
        )
        stats.update(
            {
                "distill_epoch_ordered_batches": True,
                "distill_batch_size_is_global": False,
                "distill_num_epochs": int(getattr(self, "distill_num_epochs")),
                "distill_updates_per_epoch": updates_per_epoch,
            }
        )
        baseline_model = baseline_model.replace(stats=stats)

        def save_baseline_checkpoint(model: Algorithm, checkpoint_progress: float) -> None:
            if not np.isfinite(checkpoint_progress):
                checkpoint_progress = float(model.stats.get("step", 0))
            self._save_stage_checkpoint(
                stage_number,
                int(checkpoint_progress),
                model=model,
                prefix="base",
            )

        print(
            f"[Baseline] Training stage {stage_number} single-task reference "
            f"for {current_tasks[0]} with {self.distill_num_epochs} epochs."
        )
        baseline_model.train(
            OffPolicyTrainingConfig(
                total_steps=self.distill_total_steps,
                batch_size=self.distill_batch_size,
            ),
            envs=None,
            env_config=baseline_env,
            seed=self.seed + 100_000 + stage_number,
            track=False,
            distillation_dataset=baseline_dataset,
            learning_rate=baseline_config.learning_rate,
            batch_size=self.distill_batch_size,
            log_frequency=self.log_frequency,
            save_frequency=self.save_frequency,
            plateau_threshold=0.0,
            plateau_patience=self.plateau_patience,
            plateau_scale=1.0,
            checkpoint_fn=save_baseline_checkpoint,
            warmup_step=0,
            post_warmup_freeze="unfreeze",
            old_num_experts=None,
            current_target_experts=None,
        )
        del baseline_model, baseline_dataset
        gc.collect()

    @staticmethod
    def _get_policy_head_params(params):
        head_names = ("fc", "log_head")
        if "params" in params and all(name in params["params"] for name in head_names):
            return {
                name: params["params"][name]
                for name in head_names
            }
        raise KeyError(
            "Expected policy params to contain 'params/fc' and 'params/log_head'."
        )

    def _save_cka_state(self, stage_number: int) -> None:
        if not isinstance(self.central_algorithm_config, CKACPDConfig):
            return
        stats = getattr(self.central_model, "stats", {})
        if "cka_base_params" not in stats:
            return

        state_dir = self._get_latest_cka_state_dir()
        if state_dir.exists():
            shutil.rmtree(state_dir)
        state_dir.parent.mkdir(parents=True, exist_ok=True)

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
            "stage_vectors": stage_vectors,
            "stage_alphas": stage_alphas,
            "cka_stage": np.asarray(int(stats.get("cka_stage", stage_number))),
            "step": np.asarray(int(stats.get("step", 0))),
        }
        PyTreeCheckpointer().save(state_dir.absolute(), state)
        for legacy_dir in self._get_cka_state_dir().glob("stage_*"):
            if legacy_dir.is_dir():
                shutil.rmtree(legacy_dir)
        print(
            f"\033[1;34m[CKA] Saved latest knowledge-vector state "
            f"through stage {stage_number} to {state_dir}\033[0m"
        )

    def _load_cka_state(self, stage_number: int) -> None:
        if not isinstance(self.central_algorithm_config, CKACPDConfig):
            return
        state_dir = self._get_latest_cka_state_dir()
        if not state_dir.exists():
            legacy_state_dir = self._get_cka_state_dir() / f"stage_{stage_number}"
            if legacy_state_dir.exists():
                state_dir = legacy_state_dir
        if not state_dir.exists():
            message = f"[CKA] Knowledge-vector state {state_dir} not found."
            if self.resume_load_cka_state:
                raise FileNotFoundError(message)
            print(f"\033[1;33m{message} Continue without CKA state.\033[0m")
            return

        state = PyTreeCheckpointer().restore(state_dir.absolute())
        saved_stage = int(np.asarray(state.get("cka_stage", stage_number)))
        if stage_number > saved_stage:
            raise ValueError(
                f"Cannot load CKA stage {stage_number}: latest state only "
                f"contains stages through {saved_stage}."
            )
        stage_vectors = dict(state.get("stage_vectors", {}))
        stage_alphas = dict(state.get("stage_alphas", {}))
        pool = self._rebuild_cka_pool_from_stage_vectors(
            stage_vectors,
            target_stage=stage_number,
        )
        stage_vectors = {
            key: value
            for key, value in stage_vectors.items()
            if self._parse_stage_key(key) <= stage_number
        }
        stage_alphas = {
            key: value
            for key, value in stage_alphas.items()
            if self._parse_stage_key(key) <= stage_number
        }
        stats = dict(self.central_model.stats)
        stats["cka_base_params"] = state["base_params"]
        stats["cka_pool"] = pool
        stats["cka_stage_vectors"] = stage_vectors
        stats["cka_stage_alphas"] = stage_alphas
        stats["cka_stage"] = stage_number
        if stage_number == saved_stage:
            stats["step"] = int(np.asarray(state.get("step", stats.get("step", 0))))
        else:
            stats["step"] = max(
                int(stats.get("step", 0)),
                stage_number * int(self.distill_total_steps),
            )
        self.central_model = self.central_model.replace(stats=stats)
        print(
            f"\033[1;34m[CKA] Loaded knowledge-vector state from {state_dir} "
            f"at stage {stage_number}; pool_size={len(pool)}\033[0m"
        )

    @staticmethod
    def _parse_stage_key(stage_key: str) -> int:
        return int(str(stage_key).replace("stage", ""))

    def _rebuild_cka_pool_from_stage_vectors(
        self,
        stage_vectors: dict,
        target_stage: int,
    ) -> list:
        pool = []
        max_size = int(getattr(self.central_algorithm_config, "cka_max_pool_size", 40))
        merge_fn = getattr(self.central_model, "_merge_similar_vectors", None)
        for stage_idx in range(1, target_stage + 1):
            stage_key = f"stage{stage_idx}"
            if stage_key not in stage_vectors:
                raise KeyError(
                    f"Cannot rebuild CKA pool: missing {stage_key} in latest state."
                )
            if max_size <= 0:
                raise ValueError("cka_max_pool_size must be positive.")
            if max_size == 1:
                pool = []
            elif len(pool) >= max_size:
                if merge_fn is None:
                    raise AttributeError("Central model cannot merge CKA vectors.")
                pool = merge_fn(pool, max_size - 1)
            pool.append(stage_vectors[stage_key])
        return pool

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
            checkpoint_dir = self._get_data_dir() / f"stage_{stage_number}" / "checkpoints"
            checkpoint_paths = self._stage_checkpoint_paths(stage_number)
            if checkpoint_paths and int(checkpoint_paths[-1].name) >= self._stage_progress_target():
                completed = stage_number
            else:
                break
        return completed + 1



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
        self._online_eval_meta = self._load_online_eval_meta()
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
        
        # Get environment names. Defaults to the long MetaWorld-v3 curriculum,
        # but CW-v1 and other benchmarks can provide an explicit sequence.
        sample_env_names = self._get_curriculum_tasks()

        # Initialize workers
        print(f"\033[1;32mInitializing workers...\033[0m")
        self.workers = self._init_workers(sample_env_names)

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
        print(f"\033[32mSorted workers by predefined task sequence: {sample_env_names}\033[0m")


        if not baseline_success:
            # Training is intentionally evaluation-free. The standalone test
            # watcher owns all environment rollouts; these placeholders keep
            # older metadata consumers structurally compatible.
            baseline_success = {task: 1.0 for task in sample_env_names}
            print(
                "[Train] Skipping teacher baseline evaluation; "
                "the independent test watcher owns evaluation."
            )

        if self._wandb_enabled:
            wandb.config.update({
                "baselines": baseline_success,
            }, allow_val_change=True)

        # Define continual stages. The default is one task per stage; the
        # independent baseline passes all tasks as a single multitask stage.
        group_size = max(1, int(getattr(self, "stage_group_size", 1)))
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
            stages_meta.setdefault(
                "task_instance_to_env_name",
                self.task_instance_to_env_name or {},
            )
            stages_meta.setdefault("stage_best_task_success", {})
            stages_meta.setdefault("num_experts", {})
            stages_meta.setdefault("router_expansion_decisions", {})
        else:
            stages_meta = {
                "stage_tasks": stage_tasks,
                "task_instance_to_env_name": self.task_instance_to_env_name or {},
                "success_rates": baseline_success,
                "stage_best_task_success": {},
                "num_experts": {},
                "router_expansion_decisions": {},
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
                previous_ckpt = self._latest_stage_checkpoint(previous_stage)
                if previous_ckpt is None:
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
                self._load_params(previous_ckpt.relative_to(self._get_data_dir()))
                stats = dict(self.central_model.stats)
                stats["step"] = max(
                    int(stats.get("step", 0)),
                    previous_stage * int(self.distill_total_steps),
                )
                stats["round_step"] = 0
                self.central_model = self.central_model.replace(stats=stats)
                if self.resume_load_cka_state:
                    self._load_cka_state(previous_stage)
                if str(
                    getattr(
                        self.central_algorithm_config,
                        "continual_regularization",
                        "none",
                    )
                ).lower() != "none":
                    self._load_continual_regularizer_state(previous_stage)
        
        router_saturation_expand = (
            str(self.expansion_decision).lower() == "router_saturation"
        )
        router_replay_enabled = self._router_replay_enabled()
        router_target_experts_for_next_stage: list[int] = []

        # ====== Start Continual Policy Distillation ======
        for stage_idx, current_tasks in enumerate(
            stages[start_stage_number - 1:],
            start=start_stage_number - 1,
        ):
            # NOTE: 继承上一阶段模型参数 (不重新初始化)
            # print(f"\033[1;32mRe-Initializing central model for Stage {stage_idx + 1}...\033[0m")
            # self.central_model = self._init_central_model()
            
            print(f"\n\n========== Stage {stage_idx + 1} / {len(stages)} ==========")
            print(f"Tasks: {current_tasks}")
            if getattr(self, "reset_aux_loss_each_stage", False):
                stats = dict(self.central_model.stats)
                stats["round_step"] = 0
                aux_loss_coef = float(
                    getattr(self.central_algorithm_config, "aux_loss_coef", 0.1)
                )
                stats["aux_loss_coef"] = aux_loss_coef
                self.central_model = self.central_model.replace(stats=stats)
                print(
                    "\033[1;33m[Aux Loss] Reset round_step and aux coefficient "
                    f"to {aux_loss_coef:g} for stage {stage_idx + 1}.\033[0m"
                )
            
            current_workers = [w for w in self.workers if w.task_id in current_tasks]
            
            # Collect data for current stage
            dataset_current_stage, replay_buffer_current_stage = self._collect_workers_data(
                current_workers, sample_env_names
            )

            # Train a fresh single-task reference with the same epoch/checkpoint
            # schedule.  This is skipped by the independent baseline, whose
            # single multitask stage is not a continual-learning stage.
            self._train_single_task_baseline(
                stage_idx + 1,
                current_tasks,
                dataset_current_stage,
            )
            
            # Update Task Embeddings (if used)
            # Ensure the order of task embeddings matches the order of workers (and thus task_ids in data)

            # print(f"\033[1;33m[DEBUG] Tasks before sort (Set): {current_tasks}\033[0m")
            sorted_env_names = [w.task_id for w in current_workers]
            print(f"\033[1;33m[DEBUG] Tasks after sort (Worker Order): {sorted_env_names}\033[0m")            
            # Prepare for Distillation
            # NOTE: 使用动态专家拓展
            experts_added_this_stage = 0
            old_num_experts_for_warmup = None
            stage_gate_freeze_warmup = 0
            current_target_experts_for_stage: list[int] = []
            if self.disable_param_freeze:
                self.central_model = self.central_model.freeze_params(type='unfreeze')
                print(
                    "\033[1;33m[Param Freeze] Disabled; training all parameters "
                    "without stage-start or plateau masks.\033[0m"
                )
            if self.use_expand and stage_idx > 0:
                current_experts = self.central_model.num_experts
                remaining_capacity = max(0, self.max_experts - current_experts)
                transition_idx = stage_idx - 1
                router_previous_decision = {}
                router_rebalance_this_stage = False
                if router_saturation_expand:
                    if not router_target_experts_for_next_stage:
                        router_previous_decision = stages_meta.get(
                            "router_expansion_decisions",
                            {},
                        ).get(f"stage{stage_idx}", {})
                        router_target_experts_for_next_stage = list(
                            router_previous_decision.get("underused_experts", [])
                        )
                    requested_experts = (
                        int(add_experts_meta[transition_idx])
                        if transition_idx < len(add_experts_meta)
                        else 0
                    )
                    router_rebalance_this_stage = (
                        requested_experts <= 0
                        and (
                            bool(router_target_experts_for_next_stage)
                            or not bool(router_previous_decision.get("available", False))
                        )
                    )
                else:
                    requested_experts = self.num_experts_to_add
                experts_added_this_stage = min(
                    requested_experts,
                    remaining_capacity,
                )
                new_experts = current_experts + experts_added_this_stage

                if experts_added_this_stage > 0:
                    current_target_experts_for_stage = list(
                        range(current_experts, new_experts)
                    )
                    print(
                        f"\033[1;33mExpanding experts from {current_experts} "
                        f"to {new_experts} (adding {experts_added_this_stage})...\033[0m"
                    )
                    self.central_model = self.central_model.expand_experts(
                        experts_added_this_stage
                    )
                    self.central_model = self.central_model.boost_router_targets(
                        list(range(current_experts, new_experts)),
                        boost=self.router_target_bias_boost,
                    )
                    if router_replay_enabled:
                        self.central_model = self.central_model.freeze_params(type='unfreeze')
                        print(
                            "\033[1;33m[Router Replay] Expansion target loss is "
                            "enabled; training gates instead of applying the "
                            "expansion freeze mask.\033[0m"
                        )
                    elif self.disable_param_freeze:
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
                        old_num_experts_for_warmup = current_experts
                        stage_gate_freeze_warmup = int(
                            self.router_gate_freeze_warmup_steps
                        )
                elif current_experts >= self.max_experts:
                    if (
                        router_saturation_expand
                        and router_target_experts_for_next_stage
                    ):
                        current_target_experts_for_stage = list(
                            router_target_experts_for_next_stage
                        )
                        self.central_model = self.central_model.boost_router_targets(
                            router_target_experts_for_next_stage,
                            boost=self.router_target_bias_boost,
                        )
                    if router_replay_enabled:
                        self.central_model = self.central_model.freeze_params(type='unfreeze')
                        print(
                            "\033[1;33m[Router Replay] Max experts reached; "
                            "training gates with replay router targets instead "
                            "of freezing them.\033[0m"
                        )
                    elif self.disable_param_freeze:
                        self.central_model = self.central_model.freeze_params(type='unfreeze')
                        print(
                            "\033[1;33m[Expert Freeze] Max experts reached, "
                            "but freeze is disabled.\033[0m"
                        )
                    elif router_rebalance_this_stage:
                        self.central_model = self.central_model.freeze_params(
                            type='router_rebalance'
                        )
                        print(
                            "\033[1;33m[Router Rebalance] Max experts reached but "
                            "some experts are still under-used; kept router/MoE "
                            "trainable instead of freezing gates.\033[0m"
                        )
                    else:
                        self.central_model = self.central_model.freeze_params(type='gate_only')
                        print(
                            "\033[1;33m[Expert Freeze] Max experts reached; froze all "
                            "gates and kept expert/shared LR unchanged.\033[0m"
                        )
                else:
                    if (
                        router_saturation_expand
                        and router_target_experts_for_next_stage
                    ):
                        current_target_experts_for_stage = list(
                            router_target_experts_for_next_stage
                        )
                        self.central_model = self.central_model.boost_router_targets(
                            router_target_experts_for_next_stage,
                            boost=self.router_target_bias_boost,
                        )
                    if router_replay_enabled:
                        self.central_model = self.central_model.freeze_params(type='unfreeze')
                        print(
                            "[Router Replay] No expansion requested; "
                            "training gates and targeting under-used experts "
                            "through the current-task router loss."
                        )
                    elif self.disable_param_freeze:
                        self.central_model = self.central_model.freeze_params(type='unfreeze')
                        print(
                            "[Expert Freeze] No expansion requested; "
                            "freeze disabled."
                        )
                    elif router_rebalance_this_stage:
                        self.central_model = self.central_model.freeze_params(
                            type='router_rebalance'
                        )
                        print(
                            "[Router Rebalance] No expansion requested because "
                            "existing experts are not sufficiently used; kept "
                            "router/MoE trainable and boosted under-used experts."
                        )
                    else:
                        self.central_model = self.central_model.freeze_params(type='gate_only')
                        print(
                            "[Expert Freeze] No expansion requested; "
                            "froze gates for the whole stage and boosted "
                            "underused experts if available."
                        )

                if transition_idx < len(add_experts_meta):
                    add_experts_meta[transition_idx] = experts_added_this_stage
                else:
                    add_experts_meta.append(experts_added_this_stage)
                router_target_experts_for_next_stage = []

            if self._wandb_enabled:
                router_log = {
                    "data/num_experts": self.central_model.num_experts,
                }
                if self.use_expand or current_target_experts_for_stage:
                    router_log["router/current_target_expert_count"] = len(
                        current_target_experts_for_stage
                    )
                wandb.log(router_log, step=self.central_model.stats['step'])
            if current_target_experts_for_stage:
                print(
                    "[Router Target] Current-task target experts: "
                    f"{current_target_experts_for_stage}"
                )

            # Preserve the pre-update policy so external CW20 evaluation can
            # integrate each stage curve over the full [0, 1] progress range.
            if self.save_stage_zero_checkpoint:
                self._save_stage_checkpoint(stage_idx + 1, 0)
            
            previous_trained_tasks = [
                task
                for stage in stages[:stage_idx]
                for task in stage
            ]
            print(f"\n--- CPD offline train ---")
            start = time.time()
            trained_tasks = [
                task
                for stage in stages[:stage_idx + 1]
                for task in stage
            ]
            def save_stage_checkpoint(model: Algorithm, checkpoint_progress: float) -> None:
                if not np.isfinite(checkpoint_progress):
                    checkpoint_progress = float(model.stats.get("step", 0))
                self.central_model = model
                self._save_stage_checkpoint(
                    stage_idx + 1,
                    int(checkpoint_progress),
                    model=model,
                )

            def evaluate_stage_checkpoint(model: Algorithm, checkpoint_progress: float) -> None:
                self._evaluate_online_stage(
                    stage_idx + 1,
                    current_tasks,
                    model,
                    int(checkpoint_progress),
                )

            train_config = OffPolicyTrainingConfig(
                total_steps=self.distill_total_steps,
                batch_size=self.distill_batch_size,
            )
            if self.eval_frequency > 0 and len(current_tasks) == 1:
                # Include the stage-start point so the trapezoidal AUC covers
                # the full normalized interval [0, 1].
                self._evaluate_online_stage(
                    stage_idx + 1,
                    current_tasks,
                    self.central_model,
                    0,
                )
            print(f"\n--- CPD replay merge ---")
            replay_merge_start = time.time()
            continual_regularization_method = str(
                getattr(
                    self.central_algorithm_config,
                    "continual_regularization",
                    "none",
                )
            ).lower()
            regularizer_dataset_current_stage = (
                dataset_current_stage
                if continual_regularization_method != "none"
                else None
            )
            merged_training_dataset = self._merge_replay_before_update(
                dataset_current_stage,
                previous_trained_tasks if self.use_replay else [],
                None,
            )
            replay_merge_seconds = time.time() - replay_merge_start
            self._last_replay_merge_seconds = replay_merge_seconds
            print(f"Replay merge finished in {replay_merge_seconds:.2f}s")
            if regularizer_dataset_current_stage is None:
                del dataset_current_stage
            gc.collect()
            if self._wandb_enabled:
                wandb.log(
                    {"time/replay_merge_seconds": replay_merge_seconds},
                    step=self.central_model.stats["step"],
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
                save_frequency=self.save_frequency,
                eval_frequency=self.eval_frequency,
                eval_fn=(
                    evaluate_stage_checkpoint
                    if self.eval_frequency > 0 and len(current_tasks) == 1
                    else None
                ),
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
                checkpoint_fn=save_stage_checkpoint,
                warmup_step=0 if router_replay_enabled else stage_gate_freeze_warmup,
                post_warmup_freeze=(
                    "unfreeze" if router_replay_enabled else "gating"
                ),
                old_num_experts=old_num_experts_for_warmup,
                current_target_experts=current_target_experts_for_stage,
            )
            print(f"Update finished in {time.time() - start:.2f}s")

            # Unfreeze everything for next stage
            if not self.disable_param_freeze:
                self.central_model = self.central_model.freeze_params(type='unfreeze')

            # Update accumulated replay buffer
            # NOTE: 使用累积重放缓冲区
            if self.use_replay:
                replay_buffer_current_stage = self._annotate_replay_router_targets(
                    replay_buffer_current_stage
                )
                self._save_replay_buffer(replay_buffer_current_stage)
            del merged_training_dataset, replay_buffer_current_stage
            gc.collect()
            if hasattr(jax, "clear_caches"):
                jax.clear_caches()

            # NOTE：加载当前阶段最佳模型以用于下一阶段
            # Load Best Model for Next Stage (Disabled for independent stages)
            print(f"\n=== Loading Final Checkpoint from Stage {stage_idx+1} ===")
            final_ckpt = self._latest_stage_checkpoint(stage_idx + 1)
            if final_ckpt is None:
                raise FileNotFoundError(
                    f"Stage {stage_idx + 1} produced no checkpoint under "
                    f"{self._get_data_dir() / f'stage_{stage_idx + 1}' / 'checkpoints'}"
                )
            self._load_params(final_ckpt.relative_to(self._get_data_dir()))
            if (
                isinstance(self.central_algorithm_config, CKACPDConfig)
                and stage_idx == 0
                and "cka_base_params" in self.central_model.stats
                and not self.central_model.stats.get("cka_pool", [])
            ):
                stats = dict(self.central_model.stats)
                stats["cka_base_params"] = self.central_model.policy.params
                null_vector = jax.tree_util.tree_map(
                    jnp.zeros_like,
                    self._get_policy_head_params(self.central_model.policy.params),
                )
                stats["cka_pool"] = [null_vector]
                stats["cka_stage_vectors"] = {"stage1": null_vector}
                stats["cka_stage_alphas"] = {"stage1": np.asarray([1.0], dtype=np.float32)}
                self.central_model = self.central_model.replace(stats=stats)
                print("[CKA] Synced stage 1 best checkpoint as CKA base params.")
            if (
                regularizer_dataset_current_stage is not None
                and hasattr(self.central_model, "update_continual_regularizer")
            ):
                self.central_model = self.central_model.update_continual_regularizer(
                    regularizer_dataset_current_stage,
                    method=continual_regularization_method,
                    seed=self.seed + stage_idx,
                )
                self._save_continual_regularizer_state(stage_idx + 1)
                del regularizer_dataset_current_stage, dataset_current_stage
                gc.collect()
                if hasattr(jax, "clear_caches"):
                    jax.clear_caches()
            elif regularizer_dataset_current_stage is not None:
                del regularizer_dataset_current_stage, dataset_current_stage
                gc.collect()
            if self.use_expand and router_saturation_expand:
                next_add, underused, router_decision = self._router_saturation_decision(
                    stage_idx + 1
                )
                if stage_idx >= len(stages) - 1:
                    next_add = 0
                    router_decision["next_experts_to_add"] = 0
                router_target_experts_for_next_stage = (
                    underused if next_add == 0 else []
                )
                stages_meta.setdefault("router_expansion_decisions", {})[
                    f"stage{stage_idx + 1}"
                ] = router_decision
                transition_idx = stage_idx
                if stage_idx < len(stages) - 1:
                    if transition_idx < len(add_experts_meta):
                        add_experts_meta[transition_idx] = int(next_add)
                    else:
                        add_experts_meta.append(int(next_add))
                if self._wandb_enabled:
                    wandb.log(
                        {
                            "router_saturation/min_required_usage": router_decision[
                                "min_required_usage"
                            ],
                            "router_saturation/min_usage": (
                                min(router_decision["usage"])
                                if router_decision["usage"]
                                else 0.0
                            ),
                            "router_saturation/underused_count": len(
                                router_decision["underused_experts"]
                            ),
                            "router_saturation/next_experts_to_add": int(next_add),
                        },
                        step=self.central_model.stats["step"],
                    )
            stages_meta["num_experts"][f"stage{stage_idx+1}"] = self.central_model.num_experts
            if add_experts_meta:
                stages_meta["num_experts_to_add"] = add_experts_meta
            with open(stage_meta_path, "w") as f:
                json.dump(stages_meta, f, indent=4)
            self._save_cka_state(stage_idx + 1)

            print(
                f"[Stage {stage_idx + 1}] Training complete. "
                "Evaluation is handled by the independent test watcher."
            )

            print("✅ Test over. Start new stage.")
                


        if self.eval_frequency > 0:
            print(
                "\033[1;36m=== Training finished; finalizing online evaluation "
                "curves and FT metadata. ===\033[0m"
            )
            self._finalize_online_eval()
        else:
            print(
                "\033[1;36m=== Training finished; start the independent test watcher "
                "to evaluate saved checkpoints. ===\033[0m"
            )

        # save meta again
        with open(self._get_data_dir() / "stages_meta.json", "r") as f:
            stages_meta = json.load(f)
        stages_meta['stage_best_task_success'] = stage_best_task_success
        stages_meta['num_experts'] = stages_meta.get(
            'num_experts',
            {},
        )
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



    def test(
        self,
        num_episodes: int | None = None,
        poll_interval: int = 30,
        wait_for_training: bool = True,
    ):
        """Watch and evaluate stage checkpoints without affecting training.

        Each checkpoint is evaluated on all 40 tasks once. The result for a
        stage is replaced only when the checkpoint has the best average success
        on tasks available up to that stage. Progress lives in files separate
        from ``stages_meta.json`` so training and testing can run concurrently.
        """
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError("No accelerator found, aborting. Devices: %s" % jax.devices())
        num_episodes = self.eval_num_episodes if num_episodes is None else int(num_episodes)
        data_dir = self._get_data_dir()
        stage_json = data_dir / "stages_meta.json"
        if not stage_json.exists():
            raise FileNotFoundError(f"Missing stage metadata: {stage_json}")
        with open(stage_json, "r") as f:
            stage_dict = json.load(f)

        stage_tasks = {
            int(key.replace("stage", "")): list(value)
            for key, value in stage_dict.get("stage_tasks", {}).items()
            if key.startswith("stage")
        }
        task_names = [
            task
            for stage_number in sorted(stage_tasks)
            for task in stage_tasks[stage_number]
        ]
        if not task_names:
            task_names = self._get_curriculum_tasks()
        max_stage = min(len(task_names), max(stage_tasks, default=0))
        eval_stage_meta_path = data_dir / "student_eval_meta.json"
        legacy_eval_stage_meta_path = data_dir / "eval_stages_meta.json"
        legacy_results_path = data_dir / "checkpoint_eval_success.npy"
        legacy_meta_path = data_dir / "checkpoint_eval_meta.json"
        if (
            not eval_stage_meta_path.exists()
            and legacy_eval_stage_meta_path.exists()
        ):
            with open(legacy_eval_stage_meta_path, "r") as f:
                legacy_eval_meta = json.load(f)
            tmp_path = eval_stage_meta_path.with_suffix(".tmp")
            with open(tmp_path, "w") as f:
                json.dump(legacy_eval_meta, f, indent=4)
            os.replace(tmp_path, eval_stage_meta_path)
        matrix = np.full((max_stage, len(task_names)), np.nan, dtype=np.float32)
        teacher_success_rates, eval_stage_meta = self._evaluate_or_load_teacher_success_rates(
            task_names,
            num_episodes,
            stage_tasks,
            eval_stage_meta_path,
        )
        meta = eval_stage_meta
        matrix_payload = meta.get("checkpoint_eval_success")
        if matrix_payload is not None:
            saved = np.asarray(matrix_payload, dtype=np.float32)
            if saved.shape == matrix.shape:
                matrix = saved
            else:
                meta = {}
        elif legacy_meta_path.exists():
            with open(legacy_meta_path, "r") as f:
                legacy_meta = json.load(f)
            if (
                legacy_meta.get("tasks") == task_names
                and int(legacy_meta.get("num_episodes", -1)) == num_episodes
                and legacy_results_path.exists()
            ):
                saved = np.load(legacy_results_path)
                if saved.shape == matrix.shape:
                    matrix = saved.astype(np.float32)
                    meta.update(legacy_meta)
                else:
                    meta = {}
        best_scores = {
            int(key): float(value)
            for key, value in meta.get("best_scores", {}).items()
        }
        best_checkpoints = {
            int(key): value
            for key, value in meta.get("best_checkpoints", {}).items()
        }
        best_stage_metrics = {
            int(key): value
            for key, value in eval_stage_meta.get("best_stage_metrics", {}).items()
        }
        checkpoint_metrics = dict(eval_stage_meta.get("checkpoint_metrics", {}))
        checkpoint_task_success = dict(
            eval_stage_meta.get("checkpoint_task_success", {})
        )
        baseline_checkpoint_task_success = dict(
            eval_stage_meta.get("baseline_checkpoint_task_success", {})
        )
        baseline_checkpoint_metrics = dict(
            eval_stage_meta.get("baseline_checkpoint_metrics", {})
        )
        eval_best_wandb_next_stage = int(
            eval_stage_meta.get("eval_best_wandb_next_stage", 1)
        )
        evaluated = set(meta.get("evaluated_checkpoints", []))
        task_to_stage = {
            task: stage_number
            for stage_number, tasks in stage_tasks.items()
            for task in tasks
        }
        pending_wandb_stage_metrics: dict[int, dict[str, float]] = {}

        def log_eval_best_to_wandb(
            stage_number: int,
            metrics: dict[str, float],
        ) -> None:
            if not self._wandb_enabled:
                return
            wandb.log(
                {
                    "eval_best/stage": stage_number,
                    "eval_best/trained_task_score": metrics["trained_task_score"],
                    "eval_best/avg_current": metrics["avg_current"],
                    "eval_best/avg_ratio": metrics["avg_ratio"],
                    "eval_best/avg_previous": metrics["avg_previous"],
                    "eval_best/forward_transfer": metrics["forward_transfer"],
                    "eval_best/backward_transfer": metrics["backward_transfer"],
                    "eval_best/total_score": metrics["total_score"],
                    "eval_best/checkpoint_progress": metrics.get(
                        "checkpoint_progress",
                        float("nan"),
                    ),
                },
                step=stage_number,
            )

        def completed_training_stages() -> set[int]:
            try:
                with open(stage_json, "r") as f:
                    current_stage_meta = json.load(f)
            except (OSError, json.JSONDecodeError):
                current_stage_meta = stage_dict
            completed = set()
            for key in current_stage_meta.get("num_experts", {}):
                try:
                    completed.add(int(str(key).replace("stage", "")))
                except ValueError:
                    continue
            for stage_number in range(1, max_stage):
                later_checkpoint_dir = (
                    data_dir
                    / f"stage_{stage_number + 1}"
                    / "checkpoints"
                )
                if later_checkpoint_dir.exists():
                    completed.add(stage_number)
            return completed

        def ready_checkpoint_ids(stage_number: int) -> list[str]:
            checkpoint_dir = data_dir / f"stage_{stage_number}" / "checkpoints"
            if not checkpoint_dir.exists():
                return []
            checkpoint_ids = []
            for checkpoint_path in checkpoint_dir.iterdir():
                if not checkpoint_path.is_dir():
                    continue
                is_student = checkpoint_path.name.isdigit()
                is_baseline = checkpoint_path.name.startswith("base_") and checkpoint_path.name[5:].isdigit()
                if not is_student and not (
                    is_baseline and self._single_task_baselines_enabled()
                ):
                    continue
                marker = checkpoint_dir / f".{checkpoint_path.name}.complete"
                if marker.exists():
                    checkpoint_ids.append(f"{stage_number}:{checkpoint_path.name}")
            return checkpoint_ids

        def stage_eval_complete(stage_number: int) -> bool:
            if stage_number not in best_stage_metrics:
                return False
            if stage_number not in completed_training_stages():
                return False
            checkpoint_ids = ready_checkpoint_ids(stage_number)
            if not checkpoint_ids:
                return False
            return all(checkpoint_id in evaluated for checkpoint_id in checkpoint_ids)

        def all_stage_evals_complete() -> bool:
            return all(
                stage_eval_complete(stage_number)
                for stage_number in range(1, max_stage + 1)
            )

        def flush_ordered_wandb_logs() -> None:
            if not self._wandb_enabled:
                return
            nonlocal eval_best_wandb_next_stage
            for stage_number, metrics in best_stage_metrics.items():
                if stage_number >= eval_best_wandb_next_stage:
                    pending_wandb_stage_metrics[stage_number] = metrics
            while eval_best_wandb_next_stage <= max_stage:
                if not stage_eval_complete(eval_best_wandb_next_stage):
                    break
                metrics = pending_wandb_stage_metrics.get(
                    eval_best_wandb_next_stage
                )
                if metrics is None:
                    break
                log_eval_best_to_wandb(eval_best_wandb_next_stage, metrics)
                pending_wandb_stage_metrics.pop(eval_best_wandb_next_stage, None)
                eval_best_wandb_next_stage += 1

        def task_indices(tasks: list[str]) -> list[int]:
            return [task_names.index(task) for task in tasks if task in task_names]

        def safe_mean(values) -> float:
            array = np.asarray(values, dtype=np.float32)
            if array.size == 0:
                return 0.0
            array = np.nan_to_num(array, nan=0.0)
            return float(np.mean(array))

        def matrix_to_json(array: np.ndarray) -> list[list[float | None]]:
            return [
                [
                    None if not np.isfinite(value) else float(value)
                    for value in row
                ]
                for row in np.asarray(array, dtype=np.float32)
            ]

        def compute_stage_metrics(stage_number: int, row: np.ndarray) -> dict[str, float]:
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
            current_indices = task_indices(current_tasks)
            previous_indices = task_indices(previous_tasks)
            trained_indices = task_indices(trained_tasks)
            future_indices = task_indices(future_tasks)

            current_values = row[current_indices] if current_indices else []
            current_ratios = []
            for task in current_tasks:
                if task not in task_names:
                    continue
                teacher_score = float(teacher_success_rates.get(task, 0.0))
                student_score = float(row[task_names.index(task)])
                if teacher_score > 1e-6:
                    current_ratios.append(student_score / teacher_score)
                else:
                    current_ratios.append(0.0)

            bwt_values = []
            for task in previous_tasks:
                if task not in task_names:
                    continue
                task_index = task_names.index(task)
                learned_stage = int(task_to_stage.get(task, 0))
                reference = 0.0
                if 1 <= learned_stage <= matrix.shape[0]:
                    reference_value = matrix[learned_stage - 1, task_index]
                    if np.isfinite(reference_value):
                        reference = float(reference_value)
                bwt_values.append(float(row[task_index]) - reference)

            metrics = {
                "stage": float(stage_number),
                "trained_task_score": (
                    safe_mean(row[trained_indices])
                    if trained_indices
                    else safe_mean(row)
                ),
                "avg_current": safe_mean(current_values),
                "avg_ratio": safe_mean(current_ratios),
                "avg_previous": (
                    safe_mean(row[previous_indices])
                    if previous_indices
                    else 0.0
                ),
                "forward_transfer": (
                    safe_mean(row[future_indices])
                    if future_indices
                    else 0.0
                ),
                "backward_transfer": safe_mean(bwt_values),
                "total_score": safe_mean(row),
            }
            return metrics

        def refresh_best_stage_metrics() -> None:
            for stage_number, checkpoint_id in best_checkpoints.items():
                matrix_index = stage_number - 1
                if matrix_index < 0 or matrix_index >= matrix.shape[0]:
                    continue
                row = matrix[matrix_index]
                if not np.any(np.isfinite(row)):
                    continue
                metrics = compute_stage_metrics(stage_number, row)
                if checkpoint_id in checkpoint_metrics:
                    checkpoint_progress = checkpoint_metrics[checkpoint_id].get(
                        "checkpoint_progress"
                    )
                    if checkpoint_progress is not None:
                        metrics["checkpoint_progress"] = checkpoint_progress
                best_stage_metrics[stage_number] = metrics

        def checkpoint_jobs() -> list[dict]:
            jobs = []
            try:
                with open(stage_json, "r") as f:
                    current_stage_meta = json.load(f)
            except (OSError, json.JSONDecodeError):
                current_stage_meta = stage_dict
            current_num_experts_meta = current_stage_meta.get("num_experts", {})
            current_num_experts_to_add = list(
                current_stage_meta.get("num_experts_to_add", [])
            )
            for stage_number in range(1, max_stage + 1):
                checkpoint_dir = data_dir / f"stage_{stage_number}" / "checkpoints"
                if not checkpoint_dir.exists():
                    continue
                target_num_experts = _stage_num_experts_from_meta(
                    current_num_experts_meta,
                    stage_number,
                )
                for checkpoint_path in sorted(
                    checkpoint_dir.iterdir(),
                    key=lambda path: (
                        int(path.name[5:]) if path.name.startswith("base_") and path.name[5:].isdigit()
                        else int(path.name) if path.name.isdigit()
                        else -1,
                        1 if path.name.startswith("base_") else 0,
                    ),
                ):
                    if not checkpoint_path.is_dir() or not checkpoint_path.name.isdigit():
                        continue
                    marker = checkpoint_dir / f".{checkpoint_path.name}.complete"
                    if not marker.exists():
                        continue
                    checkpoint_id = f"{stage_number}:{checkpoint_path.name}"
                    if checkpoint_id in evaluated:
                        continue
                    jobs.append({
                        "checkpoint_id": checkpoint_id,
                        "ckpt_stage": stage_number,
                        "ckpt_path": str(checkpoint_path),
                        "tasks": [
                            self._resolve_env_task_name(task)
                            for task in task_names
                        ],
                        "task_keys": task_names,
                        "checkpoint_kind": "student",
                        "checkpoint_progress": int(checkpoint_path.name),
                        "seed": self.seed,
                        "num_episodes": num_episodes,
                        "num_devices": max(1, min(jax.local_device_count(), 4)),
                        "target_num_experts": target_num_experts,
                        "num_experts_to_add": current_num_experts_to_add,
                    })
                if self._single_task_baselines_enabled():
                    baseline_tasks = list(stage_tasks.get(stage_number, []))
                    for checkpoint_path in self._stage_baseline_checkpoint_paths(stage_number):
                        checkpoint_id = f"{stage_number}:{checkpoint_path.name}"
                        if checkpoint_id in evaluated:
                            continue
                        progress = int(checkpoint_path.name.split("_", maxsplit=1)[1])
                        jobs.append({
                            "checkpoint_id": checkpoint_id,
                            "ckpt_stage": stage_number,
                            "ckpt_path": str(checkpoint_path),
                            "tasks": [
                                self._resolve_env_task_name(task)
                                for task in baseline_tasks
                            ],
                            "task_keys": baseline_tasks,
                            "checkpoint_kind": "baseline",
                            "checkpoint_progress": progress,
                            "seed": self.seed,
                            "num_episodes": num_episodes,
                            "num_devices": max(1, min(jax.local_device_count(), 4)),
                            "target_num_experts": 1,
                            "num_experts_to_add": [],
                        })
            return jobs

        def save_progress() -> None:
            refresh_best_stage_metrics()
            eval_stage_meta.update(
                {
                    "tasks": task_names,
                    "task_instance_to_env_name": self.task_instance_to_env_name or {},
                    "stage_tasks": {
                        f"stage{stage}": tasks
                        for stage, tasks in sorted(stage_tasks.items())
                    },
                    "teacher_num_episodes": int(num_episodes),
                    "teacher_success_rates": teacher_success_rates,
                    "checkpoint_eval_success": matrix_to_json(matrix),
                    "evaluated_checkpoints": sorted(evaluated),
                    "best_scores": {
                        str(key): value
                        for key, value in best_scores.items()
                    },
                    "best_checkpoints": {
                        str(key): value
                        for key, value in best_checkpoints.items()
                    },
                    "best_stage_metrics": {
                        str(key): value
                        for key, value in best_stage_metrics.items()
                    },
                    "checkpoint_metrics": checkpoint_metrics,
                    "checkpoint_task_success": checkpoint_task_success,
                    "baseline_checkpoint_task_success": baseline_checkpoint_task_success,
                    "baseline_checkpoint_metrics": baseline_checkpoint_metrics,
                    "checkpoint_progress_target": self._stage_progress_target(),
                    "eval_best_wandb_next_stage": eval_best_wandb_next_stage,
                    "updated_at": time.strftime(
                        "%Y-%m-%d %H:%M:%S",
                        time.localtime(),
                    ),
                }
            )
            eval_tmp_path = eval_stage_meta_path.with_suffix(".tmp")
            with open(eval_tmp_path, "w") as f:
                json.dump(eval_stage_meta, f, indent=4)
            os.replace(eval_tmp_path, eval_stage_meta_path)

        def apply_result(job: dict, result: tuple[int, list[float]]) -> None:
            stage_number, task_successes = result
            evaluated.add(job["checkpoint_id"])
            row = np.asarray(task_successes, dtype=np.float32)
            if job.get("checkpoint_kind", "student") == "baseline":
                task = job["tasks"][0]
                baseline_checkpoint_task_success[job["checkpoint_id"]] = {
                    task: float(row[0]) if row.size else 0.0,
                }
                baseline_checkpoint_metrics[job["checkpoint_id"]] = {
                    "stage": stage_number,
                    "task": task,
                    "success": float(row[0]) if row.size else 0.0,
                    "checkpoint_progress": int(job["checkpoint_progress"]),
                    "relative_progress": float(job["checkpoint_progress"])
                    / max(1, self._stage_progress_target()),
                }
                print(
                    f"[TestWatcher] evaluated baseline {job['checkpoint_id']} "
                    f"task={task} success={float(row[0]) if row.size else 0.0:.4f}"
                )
                save_progress()
                return

            checkpoint_task_success[job["checkpoint_id"]] = [
                None if not np.isfinite(value) else float(value)
                for value in row
            ]
            trained_tasks = [
                task
                for index in range(1, stage_number + 1)
                for task in stage_tasks.get(index, [])
            ]
            task_indices = [task_names.index(task) for task in trained_tasks if task in task_names]
            score = float(np.mean(row[task_indices])) if task_indices else float(np.nanmean(row))
            metrics = compute_stage_metrics(stage_number, row)
            metrics["checkpoint_progress"] = int(job["checkpoint_progress"])
            metrics["relative_progress"] = float(job["checkpoint_progress"]) / max(
                1, self._stage_progress_target()
            )
            checkpoint_metrics[job["checkpoint_id"]] = metrics
            previous = best_scores.get(stage_number, -float("inf"))
            if score > previous:
                matrix[stage_number - 1] = row
                best_scores[stage_number] = score
                best_checkpoints[stage_number] = job["checkpoint_id"]
                best_stage_metrics[stage_number] = metrics
                print(
                    f"[TestWatcher] stage={stage_number} new best checkpoint="
                    f"{job['checkpoint_id']} trained_task_score={score:.4f}, "
                    f"total_score={metrics['total_score']:.4f}"
                )
                pending_wandb_stage_metrics[stage_number] = metrics
                flush_ordered_wandb_logs()
            else:
                print(
                    f"[TestWatcher] evaluated {job['checkpoint_id']} "
                    f"trained_task_score={score:.4f}; kept "
                    f"{best_checkpoints.get(stage_number)}: {previous:.4f}"
                )
                flush_ordered_wandb_logs()
            save_progress()

        eval_context = _serialize_eval_value({
            "use_expand": self.use_expand,
            "central_algorithm_config": self.central_algorithm_config,
            "baseline_algorithm_config": self._single_task_baseline_config(),
            "env_config": self.env,
            "eval_terminate_on_success": self.eval_terminate_on_success,
            "num_experts": stage_dict.get("num_experts", {}),
            "num_experts_to_add": stage_dict.get("num_experts_to_add", []),
            "num_devices": max(1, min(jax.local_device_count(), 4)),
        })
        num_eval_devices = max(1, min(jax.local_device_count(), 4))
        workers_per_device = max(1, int(os.environ.get("SLCPD_EVAL_WORKERS_PER_DEVICE", "1")))
        print(
            f"[TestWatcher] watching {data_dir}; up to {max_stage} stages, "
            f"{len(task_names)} tasks, {num_episodes} episodes/checkpoint."
        )

        try:
            while True:
                jobs = checkpoint_jobs()
                max_workers = min(len(jobs), num_eval_devices * workers_per_device)
                if jobs:
                    print(
                        f"[TestWatcher] found {len(jobs)} new checkpoint(s); "
                        f"evaluating with {max_workers} process(es)."
                    )
                    if max_workers <= 1:
                        _init_eval_worker(eval_context)
                        for job in jobs:
                            apply_result(job, _evaluate_single_checkpoint_all_tasks(job))
                    else:
                        with ProcessPoolExecutor(
                            max_workers=max_workers,
                            mp_context=mp.get_context("spawn"),
                            initializer=_init_eval_worker,
                            initargs=(eval_context,),
                        ) as executor:
                            future_jobs = {
                                executor.submit(_evaluate_single_checkpoint_all_tasks, job): job
                                for job in jobs
                            }
                            for future in as_completed(future_jobs):
                                apply_result(future_jobs[future], future.result())
                complete = all_stage_evals_complete()
                if complete and not jobs:
                    print(
                        f"[TestWatcher] all checkpoints for {max_stage} "
                        "stage(s) have been evaluated."
                    )
                    break
                if not wait_for_training:
                    break
                print(
                    f"[TestWatcher] no more ready checkpoints; waiting {poll_interval}s..."
                )
                time.sleep(max(1, int(poll_interval)))
        finally:
            flush_ordered_wandb_logs()
            save_progress()

        if self._wandb_enabled:
            flush_ordered_wandb_logs()



def _evaluate_single_checkpoint_all_tasks(args: dict) -> tuple[int, list[float]]:
    ckpt_stage = args["ckpt_stage"]
    tasks = args["tasks"]
    task_keys = args.get("task_keys", tasks)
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
    checkpoint_kind = args.get("checkpoint_kind", "student")
    central_algorithm_config = (
        _EVAL_CONTEXT.get("baseline_algorithm_config")
        if checkpoint_kind == "baseline"
        else _EVAL_CONTEXT["central_algorithm_config"]
    )
    env_config_base = _EVAL_CONTEXT["env_config"]
    num_experts_to_add = args.get(
        "num_experts_to_add",
        _EVAL_CONTEXT.get("num_experts_to_add", []),
    )
    stage_num_experts = {} if checkpoint_kind == "baseline" else _EVAL_CONTEXT.get("num_experts", {})

    device_context = (
        jax.default_device(device)
        if device is not None
        else contextlib.nullcontext()
    )
    with device_context:
        loaded_params = PyTreeCheckpointer().restore(ckpt_path.absolute())
        algorithm_cls = get_algorithm_for_config(central_algorithm_config)
        central_model = algorithm_cls.initialize(
            central_algorithm_config,
            env_config_base,
            seed=seed,
        )
        initial_num_experts = int(getattr(central_model, "num_experts", 1))
        target_num_experts = 1 if checkpoint_kind == "baseline" else _target_num_experts_for_eval(
            ckpt_stage=ckpt_stage,
            central_algorithm_config=central_algorithm_config,
            loaded_params=loaded_params,
            stage_num_experts=stage_num_experts,
            num_experts_to_add=num_experts_to_add,
            job_target_num_experts=args.get("target_num_experts"),
        )
        experts_to_add = max(0, int(target_num_experts) - initial_num_experts)
        if experts_to_add > 0:
            if not use_expand:
                print(
                    f"\033[1;33m[SingleCkptEval] Checkpoint requires "
                    f"{target_num_experts} experts although use_expand=False; "
                    "expanding eval model to match checkpoint shape.\033[0m"
                )
            central_model = central_model.expand_experts(experts_to_add)
            print(
                f"\033[1;34m[SingleCkptEval] Expanded eval model "
                f"{initial_num_experts}->{central_model.num_experts} experts "
                f"for stage {ckpt_stage} checkpoint.\033[0m"
            )

        loaded_params = jax.device_put(loaded_params, device) if device is not None else loaded_params
        central_model = central_model.replace(
            policy=central_model.policy.replace(params=loaded_params)
        )

        local_time = time.localtime()
        formatted_start_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        make_task_list_config = getattr(
            env_config_base,
            "make_task_list_config",
            None,
        )
        if callable(make_task_list_config):
            try:
                eval_env_config = make_task_list_config(
                    tasks,
                    terminate_on_success=_EVAL_CONTEXT.get(
                        "eval_terminate_on_success",
                        False,
                    ),
                    task_keys=task_keys,
                )
            except TypeError:
                eval_env_config = make_task_list_config(
                    tasks,
                    terminate_on_success=_EVAL_CONTEXT.get(
                        "eval_terminate_on_success",
                        False,
                    ),
                )
        else:
            if MetaworldConfig is None:
                raise RuntimeError(
                    "MetaworldConfig is unavailable in this environment and "
                    "the active EnvConfig does not provide make_task_list_config()."
                )
            eval_env_config = MetaworldConfig(
                env_id="custom-mt-envs",
                terminate_on_success=_EVAL_CONTEXT.get("eval_terminate_on_success", False),
                use_one_hot=env_config_base.use_one_hot,
                envs_list=tasks,
            )
        env = eval_env_config.spawn(seed=seed + ckpt_stage * 100)
        if hasattr(central_model, "stats"):
            stats = dict(central_model.stats)
            stats["current_test_envs"] = len(tasks)
            eval_model = central_model.replace(stats=stats)
        else:
            eval_model = central_model
        mean_success_rate, _, mean_per_task = eval_env_config.evaluate(
            env,
            eval_model,
            num_episodes=num_episodes,
        )
        env.close()
        del env, eval_model, central_model, loaded_params
        gc.collect()
        if hasattr(jax, "clear_caches"):
            jax.clear_caches()

        local_time = time.localtime()
        formatted_end_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(
            f"\033[1;32m[SingleCkptEval] kind={checkpoint_kind} ckpt={ckpt_stage}, "
            f"{len(tasks)} tasks success={mean_success_rate:.4f}, "
            f"start={formatted_start_time}, end={formatted_end_time}\033[0m"
        )

    task_successes = [
        float(mean_per_task.get(task_key, 0.0))
        for task_key in task_keys
    ]
    return ckpt_stage, task_successes

TRAIN_ENV_LIST_40 = [
    'reach-v3', 'reach-wall-v3', 'push-v3', 'push-wall-v3', 'hammer-v3',
    'button-press-v3', 'button-press-topdown-v3', 'button-press-wall-v3', 'button-press-topdown-wall-v3', 'push-back-v3',
    'drawer-open-v3', 'drawer-close-v3', 'window-open-v3', 'window-close-v3', 'door-open-v3',
    'door-close-v3', 'door-lock-v3', 'door-unlock-v3', 'faucet-open-v3', 'faucet-close-v3',
    'handle-press-v3', 'handle-press-side-v3', 'handle-pull-v3', 'handle-pull-side-v3', 'dial-turn-v3',
    'plate-slide-v3', 'plate-slide-side-v3', 'plate-slide-back-v3', 'plate-slide-back-side-v3', 'soccer-v3',
    'stick-push-v3', 'stick-pull-v3', 'lever-pull-v3', 'sweep-v3', 'coffee-button-v3',
    'pick-out-of-hole-v3', 'peg-insert-side-v3', 'peg-unplug-side-v3', 'bin-picking-v3', 'shelf-place-v3',
]


TRAIN_ENV_LIST = [
    'assembly-v3', 'basketball-v3', 'bin-picking-v3', 'box-close-v3', 'button-press-topdown-v3', 
    'button-press-topdown-wall-v3', 'button-press-v3', 'button-press-wall-v3', 'coffee-button-v3', 'coffee-pull-v3', 
    'coffee-push-v3', 'dial-turn-v3', 'disassemble-v3', 'door-close-v3', 'door-lock-v3', 
    'door-open-v3', 'door-unlock-v3', 'drawer-close-v3', 'drawer-open-v3', 'faucet-close-v3', 
    'faucet-open-v3', 'hammer-v3', 'hand-insert-v3', 'handle-press-side-v3', 'handle-press-v3', 
    'handle-pull-v3', 'handle-pull-side-v3', 'peg-insert-side-v3', 'lever-pull-v3', 'peg-unplug-side-v3', 
    'pick-out-of-hole-v3', 'pick-place-v3', 'pick-place-wall-v3', 'plate-slide-back-side-v3', 'plate-slide-back-v3', 
    'plate-slide-side-v3', 'plate-slide-v3', 'reach-v3', 'reach-wall-v3', 'push-back-v3', 
    'push-v3', 'push-wall-v3', 'shelf-place-v3', 'soccer-v3', 'stick-pull-v3', 
    'stick-push-v3', 'sweep-into-v3', 'sweep-v3', 'window-close-v3', 'window-open-v3'
]
