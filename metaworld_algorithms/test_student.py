"""
This script is used for testing distillation.
If you save workers' params, then you can use this to directly distill a central model.
"""
import jax
import re
import json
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
from orbax.checkpoint import PyTreeCheckpointer
from jaxtyping import Array
from dataclasses import dataclass
from typing import List, Optional, Tuple, Self
from queue import PriorityQueue
from collections import defaultdict
from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.envs import MetaworldConfig
from gymnasium.vector.vector_env import AutoresetMode
from gymnasium.wrappers import RecordVideo
from metaworld_algorithms.config.rl import AlgorithmConfig
from metaworld_algorithms.types import CheckpointMetadata, GymVectorEnv, METAWORLD_ENV_NAMES
from metaworld_algorithms.rl.algorithms import (
    get_algorithm_for_config, 
    Algorithm, 
    CPD, CPDConfig,
    WorkerPPO, WorkerPPOConfig,
    TE, TEConfig,
)
from metaworld_algorithms.types import ENCODERS,ENVLIST
from .distribute_run import Worker, WorkerStatus

@dataclass
class Run:
    run_name: str
    seed: int
    data_dir: pathlib.Path

    env: EnvConfig
    central_algorithm_config: AlgorithmConfig

    load_pretrained: bool = False      # FIXME: no use
    load_cm_path: Optional[pathlib.Path] = None

    use_te: bool = False

    # expand expert params
    use_expand: bool = True
    num_experts_to_add: int = 2

    # test central model config
    num_episodes: int = 100       # test times for each task
    completed_stages: int = 10    # number of stages already completed, related to settings in {data_dir}/stages_meta.json
    test_save_video: bool = False # whether to save videos during testing
    camera_name: str = "corner"   # one of: ['corner', 'corner2', 'corner3', 'corner4', 'topview', 'behindGripper', 'gripperPOV']
    test_task_mixture: str = None # about tasks to test(e.g. 10 for MT50), related to settings in {data_dir}/stages_meta.json

    
    def __post_init__(self) -> None:
        self._timestamp = str(int(time.time()))
        self._wandb_enabled = False
        # assert isinstance(self.central_algorithm_config, CPDConfig) # only support CPD

    def _get_data_dir(self) -> pathlib.Path:
        return self.data_dir.absolute() / self.run_name

    def _init_central_model(self) -> Algorithm:
        algorithm_cls = get_algorithm_for_config(self.central_algorithm_config)
        central_model = algorithm_cls.initialize(
            self.central_algorithm_config, self.env, seed=self.seed
        )
        # NOTE: only test, no need to load pretrained checkpoint.(But we will load it later in `start()`)
        # if self.load_pretrained:
        #     assert self.load_cm_path is not None
        #     checkpointer = PyTreeCheckpointer()
        #     load_path = self._get_data_dir() / self.load_cm_path
        #     cm_params = checkpointer.restore(load_path)
        #     central_model = central_model.replace(policy=central_model.policy.replace(params=cm_params))
        print("initialized central model")
        return central_model

    def enable_wandb(self, project: str, entity: str, **wandb_kwargs) -> None:
        self._wandb_enabled = True
        self._wandb_project = project
        self._wandb_entity = entity

        run_id = f"{self._timestamp}_{self.run_name}_{self.seed}"

        self._wandb_run_id = run_id
        wandb.init(
            dir=str(self._get_data_dir()), 
            project=project,
            entity=entity,
            name=self._wandb_run_id,
            **wandb_kwargs
        )

    def _save_params(self, save_name: str) -> None:
        """保存当前中心模型参数到指定目录"""
        save_path = self._get_data_dir() / save_name
        if save_path.exists():
            shutil.rmtree(save_path)  
        PyTreeCheckpointer().save(save_path.absolute(), self.central_model.policy.params)
        print(f"\033[1;34m[Checkpoint] Saved model to {save_name}\033[0m")

    def _load_params(self, save_name: str) -> None:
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


    def start(self):
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError("No accelerator found, aborting. Devices: %s" % jax.devices())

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
        assert self.load_cm_path is not None, "Please specify load_cm_path to load central model checkpoint for testing."
        if self.use_expand and self.completed_stages > 0:
            additions = stage_dict.get("num_experts_to_add", [])
            total_to_add = (
                sum(additions[: self.completed_stages - 1])
                if additions
                else (self.completed_stages - 1) * self.num_experts_to_add
            )
            self.central_model = self.central_model.expand_experts(total_to_add)
        self._load_params(self.load_cm_path)

        if getattr(self.central_algorithm_config, "use_task_one_hot", False):
            ordered_tasks = []
            for stage_idx in range(1, len(stage_dict["stage_tasks"]) + 1):
                ordered_tasks.extend(stage_dict["stage_tasks"][f"stage{stage_idx}"])
            if len(ordered_tasks) != self.central_algorithm_config.task_one_hot_dim:
                raise ValueError(
                    "Checkpoint task count does not match task_one_hot_dim: "
                    f"{len(ordered_tasks)} != "
                    f"{self.central_algorithm_config.task_one_hot_dim}"
                )
            identity = jnp.eye(len(ordered_tasks), dtype=jnp.float32)
            self.task_embed = {
                task_name: identity[task_id]
                for task_id, task_name in enumerate(ordered_tasks)
            }
        elif self.use_te:
            self.task_embed = stage_dict['task_embed']

        # ==========================================================
        # baseline
        # ==========================================================
        baseline_success = stage_dict['success_rates']

        # ==========================================================
        # test config & start test
        # ==========================================================
        all_stages = stage_dict['stage_tasks']
        if self.test_task_mixture is not None and self.test_task_mixture in all_stages.keys():
            test_tasks = all_stages[self.test_task_mixture]
            print(f"Testing on task mixture: {test_tasks}")
        else:
            raise ValueError(f"Invalid test_task_mixture: {self.test_task_mixture}. Available mixtures: {list(all_stages.keys())}")
        
        mean_per_task = {}
        mean_success_rate = []
        if self.test_save_video:
            stats = dict(self.central_model.stats)
            stats["current_test_envs"] = 1
            self.central_model = self.central_model.replace(stats=stats)

            save_frequency = max(1, self.num_episodes // 10)  # save 10 videos evenly during the test

            for task in test_tasks:
                print(f"Test on task {task}...")
                task_embed_list = [self.task_embed.get(task)]
                self.central_model = self.central_model.replace(task_embed=task_embed_list)
                
                env_config = MetaworldConfig(
                    env_id="MT1",
                    env_name=task,
                    terminate_on_success=False,
                    use_one_hot=False,
                )
                env = env_config.spawn(
                    seed=self.seed + 42, 
                    render_mode="rgb_array", 
                    vector_strategy="sync", 
                    camera_name=self.camera_name
                )
                if env.autoreset_mode != AutoresetMode.SAME_STEP:
                    env.autoreset_mode = AutoresetMode.SAME_STEP
                video_path = f"{self._get_data_dir()}/test_videos/{task}"
                if self.test_save_video:
                    env.envs[0] = RecordVideo(
                        env.envs[0],
                        video_path,
                        episode_trigger=lambda x: x % save_frequency == 0,
                        disable_logger=True,
                    )
                
                # start test...
                success_rate, _, _ = env_config.evaluate(env, self.central_model, num_episodes=self.num_episodes)
                env.close()

                mean_per_task[task] = success_rate
                mean_success_rate.append(success_rate)

            mean_success_rate = np.mean(mean_success_rate)

        else:
            stats = dict(self.central_model.stats)
            stats["current_test_envs"] = len(test_tasks)
            task_embed_list = [self.task_embed.get(task) for task in test_tasks]
            self.central_model = self.central_model.replace(task_embed=task_embed_list, stats=stats)

            print(f"Testing on tasks {test_tasks}...")
            env_config = MetaworldConfig(
                env_id="custom-mt-envs",
                terminate_on_success=False,
                use_one_hot=self.env.use_one_hot,
                envs_list=test_tasks,
            )
            env = env_config.spawn(seed=self.seed)

            mean_success_rate, _, mean_per_task = env_config.evaluate(
                env, self.central_model, num_episodes=self.num_episodes
            )
            env.close()


        # analysis
        print(f"Test completed. Mean Success Rate: {mean_success_rate:.4f}")
        for task, success in mean_per_task.items():
            print(f"  Task: {task}, Success Rate: {success:.4f}, Baseline: {baseline_success.get(task, 'N/A'):.4f}")
        print(f"\033[1;32mOver!\033[0m")


    @staticmethod
    def split_into_trajectories(dataset):
        dones = np.array(dataset['dones'])
        done_indices = np.where(dones)[0]
        trajs = []
        start = 0
        for done_idx in done_indices:
            end = done_idx 
            # print(end,end+1)
            if start == 0:
                end = done_idx + 1
            traj = {k: v[start:end] for k, v in dataset.items()}
            # print(start,end)
            trajs.append(traj)
            start = end
        # 若最后一段没done也保存
        if start < len(dones):
            traj = {k: v[start:] for k, v in dataset.items()}
            # trajs.append(traj)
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
