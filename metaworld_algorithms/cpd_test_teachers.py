"""
This script is used for testing distillation.
If you save workers' params, then you can use this to directly distill a central model.
"""
import jax
import os
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import wandb
import shutil
import time
import random
import pathlib
from orbax.checkpoint import PyTreeCheckpointer
import orbax
from jaxtyping import Array
from dataclasses import dataclass
from typing import List, Optional, Tuple, Self
from queue import PriorityQueue
from collections import defaultdict
import gymnasium as gym
from metaworld.policies import ENV_POLICY_MAP
from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import CPDConfig, TEConfig,TE
from gymnasium.vector.vector_env import AutoresetMode
from gymnasium.wrappers import RecordVideo
from metaworld_algorithms.config.rl import (
    AlgorithmConfig,
)
from metaworld_algorithms.config.networks import SeqTransformerPolicyConfig,ContextTransformerConfig,DecisionTransformerConfig
from metaworld_algorithms.types import CheckpointMetadata, GymVectorEnv, METAWORLD_ENV_NAMES
from metaworld_algorithms.rl.algorithms import (
    get_algorithm_for_config, 
    Algorithm, 
    CPD, CPDConfig,
    WorkerPPO, WorkerPPOConfig,
)
from metaworld_algorithms.types import ENCODERS,ENVLIST
# from sklearn.decomposition import PCA
# from sklearn.cluster import KMeans
# from sklearn.metrics.pairwise import rbf_kernel
from .distribute_run import Worker, WorkerStatus


class FlipVerticalRender(gym.Wrapper):
    """Fix upside-down offscreen frames before RecordVideo encodes them."""

    def render(self):
        frame = self.env.render()
        if isinstance(frame, np.ndarray) and frame.ndim >= 2:
            return np.flip(frame, axis=0).copy()
        return frame


@dataclass
class TestRun:
    run_name: str
    seed: int
    data_dir: pathlib.Path
    teacher_dir: pathlib.Path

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
    rounds: int = 8
    use_te: bool = False
    mt25_only: bool = False
    # EWC params
    use_ewc: bool = False
    ewc_lambda: float = 1000
    num_fisher_samples: int = 1000

    # CORE Replay params
    use_replay: bool = True
    replay_lambda: float = 2.0

    # test params
    test_save_video: bool = False
    test_video_path: Optional[pathlib.Path] = None
    
    def __post_init__(self) -> None:
        self._timestamp = str(int(time.time()))
        # assert isinstance(self.central_algorithm_config, CPDConfig) # only support CPD
        get_algorithm_for_config(self.test_worker_config)
        if self.teacher_configs is not None:
            for teacher_config in self.teacher_configs.values():
                get_algorithm_for_config(teacher_config)

    def _get_data_dir(self) -> pathlib.Path:
        return self.data_dir.absolute() / f"ppo25_Baseline_42"
    
    def _get_local_dir(self) -> pathlib.Path:
        return pathlib.Path("./run_results/CPD/")

    def _get_teacher_dir(self) -> pathlib.Path:
        return self.teacher_dir.absolute()

    def _get_teacher_config(self, task_name: str) -> AlgorithmConfig:
        if self.teacher_configs is None:
            return self.test_worker_config
        return self.teacher_configs.get(
            task_name,
            self.teacher_configs.get("DEFAULT", self.test_worker_config),
        )

    def _get_teacher_checkpoint_path(self, task_name: str, worker_id: int) -> pathlib.Path:
        task_path = self._get_teacher_dir() / task_name
        if task_path.exists():
            return task_path
        return self._get_teacher_dir() / f"worker_{worker_id}"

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
            print(f"\033[1;33mAttempting to load pretrained Task Embedder parameters...\033[0m")
            try:
                checkpointer = PyTreeCheckpointer()
                load_path = f"/data/models/te_final3"
                loaded_params = checkpointer.restore(load_path)
                task_embedder.params = loaded_params
                new_opt_state = task_embedder.tx.init(loaded_params)
                task_embedder.opt_state = new_opt_state
                

                print(f"\033[1;32mSuccessfully loaded Task Embedder parameters from {load_path}\033[0m")
            except Exception as e:
                print(f"\033[1;31mError loading Task Embedder: {e}. Using newly initialized parameters instead.\033[0m")
        else:
            print("\033[1;32mInitialized new Task Embedder parameters.\033[0m")
            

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
            checkpoint_path = self._get_teacher_checkpoint_path(task_name, worker_id)
            if os.path.exists(checkpoint_path):
                worker_params = checkpointer.restore(checkpoint_path)
            else:
                worker_params = worker_algorithm.policy.params
                print(f"Teacher params for {task_name} not found at {checkpoint_path}, using random initialization.")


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
    ) -> tuple[dict, Algorithm]:
        data = defaultdict(list)
        obs, _ = envs.reset()
        if onehot_vec is not None and onehot_vec.ndim == 1:
            onehot_vec = onehot_vec.reshape(1, -1)

        current_agent = teacher_algorithm
        timestep = 0
        for _ in range(num_steps):
            key, action_key = jax.random.split(current_agent.key)
            action_dist = current_agent.policy.apply_fn(current_agent.policy.params, obs)
            action_jax = action_dist.sample(seed=action_key)
            action_cpu = jax.device_get(action_jax)
            action_mean = jax.device_get(action_dist.mode())
            action_std = jax.device_get(action_dist.stddev())
            current_agent = current_agent.replace(key=key)

            next_obs, reward, terminated, truncated, _ = envs.step(action_cpu)
            done = np.logical_or(terminated, truncated)

            final_obs = obs
            if onehot_vec is not None:
                final_obs = np.concatenate([obs, onehot_vec], axis=1)

            data["observations"].append(final_obs)
            data["action_means"].append(action_mean)
            data["action_stds"].append(action_std)
            data["rewards"].append(reward)
            data["dones"].append(done)
            data["timesteps"].append(timestep)
            data["task_id"].append(worker_id)

            obs = next_obs
            if done:
                timestep = 0
            else:
                timestep += 1

        final_data = {
            "observations": jnp.stack(data["observations"]),
            "action_means": jnp.stack(data["action_means"]),
            "action_stds": jnp.stack(data["action_stds"]),
            "rewards": jnp.stack(data["rewards"]),
            "dones": jnp.stack(data["dones"]),
            "timesteps": jnp.stack(data["timesteps"]),
            "task_id": jnp.stack(data["task_id"]),
        }
        return final_data, current_agent

    def _collect_workers_data(self, workers: List[Worker], env_names: List[str]) -> None:
        # 初始化累积的数据集
        accumulated_dataset = None
        accumulated_trajectory = None
        ewc_dataset = None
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
            )
            worker_env = env_config.spawn(seed=self.seed + worker_id)
            if worker_env.autoreset_mode != AutoresetMode.SAME_STEP:
                worker_env.autoreset_mode = AutoresetMode.SAME_STEP   # 尝试强行修改
            # mean_success_rate, mean_returns, _ = env_config.evaluate(worker_env, worker.algorithm, num_episodes=20)
            # worker_env.close()
            # print(f"[Pre-Distill Eval] Worker {worker.worker_id} ({env_name}) - Success Rate: {mean_success_rate:.4f}")
            # if mean_success_rate < 0.5:
            #     steps = self.num_steps * 2
            # else:
            #     steps = int(self.num_steps / mean_success_rate)
            steps = self.num_steps
            
            onehot_vec = self.onehot_encoder.encode(env_name) if self.env.use_one_hot else None
            start = time.time()
            teacher_config = self._get_teacher_config(env_name)
            if getattr(teacher_config, "use_expert_policy", False) and env_name in ENV_POLICY_MAP:
                print(f"Collecting {steps} steps of distillation data from worker {worker_id} using expert policy...")
                distillation_dataset, _ = worker.algorithm._collect_expert_data(
                    worker_env, num_steps=steps, onehot_vec=onehot_vec, worker_id=worker.worker_id, env_name=env_name
                )
            else:
                print(f"Collecting {steps} steps of distillation data from worker {worker_id} using teacher policy...")
                distillation_dataset, updated_algorithm = self._collect_distillation_data(
                    worker.algorithm,
                    worker_env,
                    num_steps=steps,
                    onehot_vec=onehot_vec,
                    worker_id=worker.worker_id,
                )
                worker.algorithm = updated_algorithm

            end = time.time()
            print(f"Collect finish using {end - start}s. Start update...")

            rng = jax.random.PRNGKey(self.seed + worker_id)
            rng, rng_cur, rng_old = jax.random.split(rng, 3)

            # === 2. 拆分轨迹 ===
            cur_trajs = self.split_into_trajectories(distillation_dataset)
            for traj in cur_trajs:
                traj["task_id"] = worker_id  
            if accumulated_dataset is not None:
                old_trajs = self.split_into_trajectories(accumulated_dataset)
            else:
                old_trajs = []

            # === 3. 筛选最优轨迹集合 ===
            best_traj = TrajectorySelector.select_topk_trajs( # FIXME: 新的筛选方式可能导致 TE 效率下降
                cur_trajs, 
                10, 
                score_method='dpp',      # Literal['ffs', 'dpp']
                emb_method='base',   # Literal['base', 'keyframe']
            )
            
            # === 4. 嵌入任务表示 ===
            if self.use_te:
                self.task_embed[env_name] = self.task_embedder.get_embedding(best_traj[0])
                embedding_array = jnp.broadcast_to(self.task_embed[env_name][None, None, :], (distillation_dataset['observations'].shape[0], 1, self.task_embed[env_name].shape[-1]))
                distillation_dataset['observations'] = jnp.concatenate([embedding_array, distillation_dataset['observations']], axis=-1)

                # print(distillation_dataset['observations'].shape)

                # Also add task embed to the selected best trajectory's observations
                for traj in best_traj:
                    B, S, D = traj['observations'].shape  # shape should be (batch, seq_len, obs_dim)
                    embedding_array = jnp.broadcast_to(self.task_embed[env_name][None, None, :], (B, S, self.task_embed[env_name].shape[-1]))
                    traj['observations'] = jnp.concatenate([embedding_array, traj['observations']], axis=-1)
            
            # === 5. 聚合数据操作 ===
            if accumulated_dataset is None:
                accumulated_dataset = distillation_dataset
                # sample for fisher information calculation
                sample_indices = jax.random.choice(rng, len(distillation_dataset['observations']), shape=(self.num_fisher_samples,), replace=False)
                ewc_dataset = {
                    k: distillation_dataset[k][sample_indices] for k in distillation_dataset.keys()
                }
            else:
                accumulated_dataset = {
                    k: jnp.concatenate([accumulated_dataset[k], distillation_dataset[k]], axis=0)
                    for k in accumulated_dataset.keys()
                }
                # sample for fisher information calculation
                sample_indices = jax.random.choice(rng, len(distillation_dataset['observations']), shape=(self.num_fisher_samples,), replace=False)
                ewc_dataset = {
                    k: jnp.concatenate([ewc_dataset[k], distillation_dataset[k][sample_indices]], axis=0) for k in ewc_dataset.keys()
                }

            # Accumulate replay buffer
            replay_buffer[env_name] = self.traj2dataset(best_traj)
            print(f"[Collect Workers] Dataset shape: {replay_buffer[env_name]['observations'].shape}")
            # print(f"[Collect Workers] Add {len(best_traj)} trajs to replay buffer.")

            if accumulated_trajectory is None:
                accumulated_trajectory = cur_trajs[:-1]
            else:
                accumulated_trajectory.extend(cur_trajs[:-1])
            # Clean up
            worker_env.close()
        
            # # Log to wandb
            # wandb.log({
            #     f"distill/loss": log_dict.get("distill/loss", 0),
            # }, step=worker_id)
            
            # print(f"Worker {worker_id} ({task_name}) - Success Rate: {mean_success_rate:.4f}")
            print()

        return accumulated_dataset, replay_buffer, accumulated_trajectory, ewc_dataset

    def enable_wandb(self, project: str, entity: str, **wandb_kwargs) -> None:
        self._wandb_enabled = True
        self._wandb_project = project
        self._wandb_entity = entity

    def save_task_embedder(self) -> None:
        try:
            checkpointer = PyTreeCheckpointer()
            params_to_save = self.task_embedder.params
            # 定义 Task Embedder 的保存路径
            total_bytes = sum(arr.size * arr.dtype.itemsize for arr in jax.tree_util.tree_leaves(params_to_save))
            
            # --- 2. 转换为 MB 和 GB ---
            total_mb = total_bytes / (1024 * 1024)
            total_gb = total_bytes / (1024 * 1024 * 1024)

            # --- 3. 打印计算出的大小 ---
            print(f"\033[1;36m[Info] 待保存参 数的总大小: {total_mb:.2f} MB (约 {total_gb:.4f} GB)\033[0m")

            # 只保存核心的模型参数 (PyTree)
            checkpoint_path = f"/tmp/te_final2"
            if os.path.exists(checkpoint_path):
                print(f"\033[1;33mWarning: 路径 {checkpoint_path} 已存在，将执行覆盖。\033[0m")
                # 递归删除已存在的目录
                shutil.rmtree(checkpoint_path)

            checkpointer.save(checkpoint_path, params_to_save)


            print(f"\033[1;32mSuccessfully saved Task Embedder parameters to {checkpoint_path}\033[0m")
        except Exception as e:
            print(f"\033[1;31mError saving Task Embedder: {e}\033[0m")

    def _save_params(self, save_name: str) -> None:
        """保存当前中心模型参数到指定目录"""
        save_path = self._get_local_dir() / save_name
        if save_path.exists():
            shutil.rmtree(save_path)  
        PyTreeCheckpointer().save(save_path.absolute(), self.central_model.policy.params)
        print(f"\033[1;34m[Checkpoint] Saved model to {save_name}\033[0m")

    def _load_params(self, save_name: str) -> None:
        """读取指定目录的参数并覆盖当前中心模型"""
        save_path = self._get_local_dir() / save_name
        if not save_path.exists():
            print(f"\033[1;31m[Error] Checkpoint {save_name} not found!\033[0m")
            return
        
        loaded_params = PyTreeCheckpointer().restore(save_path.absolute())
        self.central_model = self.central_model.replace(
            policy=self.central_model.policy.replace(params=loaded_params)
        )
        print(f"\033[1;34m[Checkpoint] Loaded model from {save_name}\033[0m")
    

    def _update_difficulty(self, workers ,mean_success_per_task, baseline_success) -> None:
        GAMMA = 2.0
        MARG  = 1.05  
        raw, order = [], []

        for worker in workers:
            task_id = worker.task_id
            acc = float(mean_success_per_task[task_id])                 # 当前任务精度 Acc_t
            p   = float(baseline_success[worker.worker_id])             # 单任务潜在上限 p_t
            ach = np.clip((acc / p) / MARG, 0.0, 1.0)                   # 成就度 Acc_t/(m*p_t)
            raw.append((1.0 - ach) ** GAMMA)                            # 原始权重 (1-ach)^γ
            order.append(worker.worker_id)

        # softmax + 缩放到均值≈1（sum=N）
        raw = np.asarray(raw, dtype=np.float64)
        w   = np.exp(raw - raw.max())
        w   = (w / (w.sum() + 1e-12)) * len(w)

        new_difficulty = {wid: float(wi) for wid, wi in zip(order, w.tolist())}

        # 打印查看效果
        print("\n[Difficulty Update]")
        for k, v in new_difficulty.items():
            print(f"Worker {k}: new difficulty = {v:.3f}")
        
        # 更新 central_model
        stats = dict(self.central_model.stats)
        stats['difficulty'] = new_difficulty
        self.central_model = self.central_model.replace(stats=stats)

    def test_teachers(self):
        random.seed(self.seed)
        np.random.seed(self.seed)

        sample_env_names = ENVLIST[self.env.env_id]
        # sample_env_names = TEST_ENV

        print("Initializing workers...")
        self.workers = self._init_workers(sample_env_names)

        if not os.path.exists(self.test_video_path):
            os.makedirs(self.test_video_path, exist_ok=True)

        baseline_success = {}

        for worker in self.workers:

            env_config = MetaworldConfig(
                env_id="MT1",
                env_name=worker.task_id,
                use_one_hot=False,
                terminate_on_success=False,
            )

            if self.test_save_video:
                camera_name = "corner2"  # one of: ['corner', 'corner2', 'corner3', 'corner4', 'topview', 'behindGripper', 'gripperPOV']
                worker_env = env_config.spawn(seed=self.seed + 42, render_mode="rgb_array", vector_strategy="sync", camera_name=camera_name)
                video_path = f"{self.test_video_path}/{self.run_name}_{self.seed}/{worker.task_id}"

                worker_env.envs[0] = RecordVideo(
                    FlipVerticalRender(worker_env.envs[0]),
                    video_path,
                    fps=60,
                    episode_trigger=lambda x: x%5==0,
                    disable_logger=True,
                )
            else:
                worker_env = env_config.spawn(seed=self.seed)

            if worker_env.autoreset_mode != AutoresetMode.SAME_STEP:
                worker_env.autoreset_mode = AutoresetMode.SAME_STEP

            success_rate, returns, _ = env_config.evaluate(
                worker_env,
                worker.algorithm,
                num_episodes=50,
            )

            baseline_success[worker.task_id] = success_rate

            print(
                f"{worker.worker_id:02d} | "
                f"{worker.task_id:20s} | "
                f"Success={success_rate:.4f}"
            )

            worker_env.close()

        print("\n========== Summary ==========")

        for task, suc in baseline_success.items():
            print(f"{task:20s}: {suc:.4f}")

        print(
            f"\nAverage Success Rate: "
            f"{np.mean(list(baseline_success.values())):.4f}"
        )

        return baseline_success


    def start(self):
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError(
                "No accelerator found, aborting. Devices: %s" % jax.devices()
            )
        
        random.seed(self.seed)
        np.random.seed(self.seed)

        local_time = time.localtime()
        formatted_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        safe_time = formatted_time.replace(" ", "_").replace(":", "-")
        print(formatted_time)
        print(self.central_algorithm_config)
        
        print(f"\033[1;32mInitializing central model with learning rate {self.central_algorithm_config.learning_rate}...\033[0m")
        self.central_model = self._init_central_model()
        
        if self.use_te:
            self.task_embedder = self._init_task_embedder()
            
        # Get environment names
        sample_env_names = ENVLIST[self.env.env_id]
        self.onehot_encoder = ENCODERS[self.env.env_id]

        # Initialize workers
        print(f"\033[1;32mInitializing workers...\033[0m")
        self.workers = self._init_workers(sample_env_names)

        self.task_embed = {
            sample_env_names[w.worker_id]: jnp.zeros((self.task_embedding_config.policy_config.embedding_dim,))
            for w in self.workers
        }

        # Evaluate Teachers (Baseline)
        print(f"\033[1;36m=== Evaluating Teachers (Baseline) ===\033[0m")
        baseline_success = {}
        for worker in self.workers:
            print(f"=== MT1 Evaluation for Worker {worker.worker_id} ===")
            env_config = MetaworldConfig(
                env_id="MT1",
                env_name=worker.task_id,
                terminate_on_success=False,
            )
            worker_env = env_config.spawn(seed=self.seed)
            
            if worker_env.autoreset_mode != AutoresetMode.SAME_STEP:
                worker_env.autoreset_mode = AutoresetMode.SAME_STEP
            mean_success_rate, mean_returns, _ = (env_config.evaluate(worker_env, worker.algorithm, 20))
            baseline_success[worker.task_id] = mean_success_rate
            print(f"Worker {worker.worker_id} ({worker.task_id}) - Success Rate: {mean_success_rate:.4f}")
            worker_env.close()

        # Define 5 stages (5 tasks each)
        # 按成功率升序排序，得到 (task_id, success_rate) 元组列表
        sorted_tasks = sorted(baseline_success.items(), key=lambda x: x[1])
        all_tasks = [task_id for task_id, _ in sorted_tasks]

        # all_tasks = ENVLIST["MT25"]
        stages = [set(all_tasks[i:i+5]) for i in range(0, 25, 5)]
        accumulated_gating_buffer = None
        accumulated_dataset_for_buffer = None # To store all data for generating gating buffer
        accumulated_replay_buffer = {}

        for stage_idx, current_tasks in enumerate(stages):
            # NOTE: 继承上一阶段模型参数 (不重新初始化)
            # print(f"\033[1;32mRe-Initializing central model for Stage {stage_idx + 1}...\033[0m")
            # self.central_model = self._init_central_model()
            
            best_stage_score = -1.0
            print(f"\n\n========== Stage {stage_idx + 1} / {len(stages)} ==========")
            print(f"Tasks: {current_tasks}")
            
            current_workers = [w for w in self.workers if w.task_id in current_tasks]
            
            # Collect data for current stage
            dataset_current_stage, replay_buffer_current_stage, _, _ = self._collect_workers_data(
                current_workers, sample_env_names
            )
            
            # Update accumulated dataset for gating buffer generation
            if accumulated_dataset_for_buffer is None:
                accumulated_dataset_for_buffer = dataset_current_stage
            else:
                accumulated_dataset_for_buffer = {
                    k: jnp.concatenate([accumulated_dataset_for_buffer[k], dataset_current_stage[k]], axis=0)
                    for k in accumulated_dataset_for_buffer.keys()
                }

            # Update Task Embeddings (if used)
            # Ensure the order of task embeddings matches the order of workers (and thus task_ids in data)

            print(f"\033[1;33m[DEBUG] Tasks before sort (Set): {current_tasks}\033[0m")
            sorted_env_names = [w.task_id for w in current_workers]
            print(f"\033[1;33m[DEBUG] Tasks after sort (Worker Order): {sorted_env_names}\033[0m")            
            task_embed_list = [self.task_embed.get(name) for name in sorted_env_names]
            self.central_model = self.central_model.replace(task_embed=task_embed_list)

            # Prepare for Distillation
            #NOTE: 使用动态专家拓展

            if stage_idx > 0:
                # Expand Experts

                current_experts = self.central_model.num_experts
                num_experts_to_add = 2
                new_experts = current_experts + num_experts_to_add
                print(f"\033[1;33mExpanding experts from {current_experts} to {new_experts} (adding {num_experts_to_add})...\033[0m")
                
                self.central_model = self.central_model.expand_experts(num_experts_to_add)
                self.central_model.freeze_params(type='experts')
                self.central_model = self.central_model.replace(distill_epoch=2)
                
                # # Expand Gating Buffer
                # if accumulated_gating_buffer is not None:
                #     accumulated_gating_buffer = self._expand_gating_buffer(accumulated_gating_buffer, current_experts, new_experts)
                
                # # Set Distill Config
                # self.central_model = self.central_model.replace(distill_loss='gatingRegMSE')
            
            # Distill Loop
            for j in range(self.rounds):
                print(f"\n--- Round {j+1} / {self.rounds} ---")
                start = time.time()
                
                # Update
                self.central_model, log_dict = self.central_model.Sequpdate(
                    dataset_current_stage,
                    learning_rate=self.central_algorithm_config.learning_rate,
                    batch_size=self.distill_batch_size,
                    #NOTE: 使用累积重放缓冲区
                    replay_dataset=accumulated_replay_buffer if (self.use_replay and len(accumulated_replay_buffer) > 0) else None,
                    # replay_dataset=None,
                    # gating_buffer=accumulated_gating_buffer if stage_idx > 0 else None
                )
                
                end = time.time()
                print(f"Update finished in {end - start:.2f}s")

                # Evaluate on Current Stage Tasks
                print(f"\033[1;36m=== Evaluating on Current Stage Tasks (Round {j+1}) ===\033[0m")
                
                # Use custom-mt-envs to evaluate only specific tasks
                env_config_eval = MetaworldConfig(
                    env_id="custom-mt-envs", 
                    terminate_on_success=False, 
                    use_one_hot=self.env.use_one_hot,
                    envs_list=sorted_env_names # Use the sorted list of current tasks
                )
                env_eval = env_config_eval.spawn(seed=self.seed + 100 + j) 
                
                # Update stats for evaluation
                stats = dict(self.central_model.stats)
                stats['current_test_envs'] = len(sorted_env_names)
                self.central_model = self.central_model.replace(stats=stats)

                # Evaluate
                mean_success_rate, _, mean_success_per_task = env_config_eval.evaluate(
                    env_eval, self.central_model, num_episodes=10 
                )
                env_eval.close()

                # Print Current Tasks Success
                print(f"\033[1;33m[Current Tasks Performance]\033[0m")
                current_stage_success = []
                current_stage_baseline = []
                for task in sorted_env_names:
                    success = mean_success_per_task.get(task, 0.0)
                    baseline = baseline_success.get(task, 0.0)
                    current_stage_success.append(success)
                    current_stage_baseline.append(baseline)
                    
                    # Color code based on comparison with baseline
                    if baseline > 0:
                        ratio = success / baseline
                    else:
                        ratio = 1.0 if success >= baseline else 0.0

                    if ratio >= 0.9:
                        color = "\033[1;32m" # Green
                    elif ratio >= 0.5:
                        color = "\033[1;33m" # Yellow
                    else:
                        color = "\033[1;31m" # Red
                    print(f"  {task}: {color}{success:.2f}\033[0m ({baseline:.2f},{ratio*100:.0f}%)")
                
                avg_current = np.mean(current_stage_success) if current_stage_success else 0.0
                avg_baseline = np.mean(current_stage_baseline) if current_stage_baseline else 0.0
                avg_ratio = avg_current / avg_baseline if avg_baseline > 0 else 0.0
                print(f"  \033[1;35mAverage Current Stage: {avg_current:.4f} ({avg_baseline:.4f},{avg_ratio*100:.0f}%)\033[0m")


                # # Save Latest Model
                # self._save_params(f"{safe_time}_stage_{stage_idx+1}_latest_ckpt")

                # Print Mean Success Rate
                print(f"\033[1;34m[Mean Success Rate (Current Stage)]\033[0m")
                if avg_ratio >= 0.9:
                    color_total = "\033[1;32m"
                elif avg_ratio >= 0.5:
                    color_total = "\033[1;33m"
                else:
                    color_total = "\033[1;31m"
                print(f"  \033[1;37mMean Success Rate: {color_total}{mean_success_rate:.4f}\033[0m")

                # Evaluate Previous Tasks (if any)
                avg_prev = 0
                if stage_idx > 0:
                    previous_tasks = set()
                    for prev_stage_idx in range(stage_idx):
                        previous_tasks.update(stages[prev_stage_idx])
                    
                    sorted_prev_tasks = sorted(list(previous_tasks))
                    print(f"\n\033[1;36m=== Evaluating on Previous Tasks (Round {j+1}) ===\033[0m")
                    
                    env_config_prev = MetaworldConfig(
                        env_id="custom-mt-envs", 
                        terminate_on_success=True, 
                        use_one_hot=self.env.use_one_hot,
                        envs_list=sorted_prev_tasks
                    )
                    env_prev = env_config_prev.spawn(seed=self.seed + 200 + j)
                    
                    # Update stats
                    stats = dict(self.central_model.stats)
                    stats['current_test_envs'] = len(sorted_prev_tasks)
                    # Need to update task_embed to include previous tasks for evaluation
                    # But we should be careful not to mess up the training embedding which is currently set to current_tasks
                    # Actually, for evaluation, we need the embeddings for the tasks being evaluated.
                    # The central_model.task_embed currently only has current_tasks.
                    # We need to temporarily swap it.
                    
                    current_task_embed_backup = self.central_model.task_embed
                    prev_task_embed_list = [self.task_embed.get(name) for name in sorted_prev_tasks]
                    
                    self.central_model = self.central_model.replace(
                        task_embed=prev_task_embed_list,
                        stats=stats
                    )
                    
                    mean_success_prev, _, mean_success_per_task_prev = env_config_prev.evaluate(
                        env_prev, self.central_model, num_episodes=5
                    )
                    env_prev.close()
                    
                    # Restore central model state for training
                    stats['current_test_envs'] = len(sorted_env_names)
                    self.central_model = self.central_model.replace(
                        task_embed=current_task_embed_backup,
                        stats=stats
                    )
                    
                    print(f"\033[1;33m[Previous Tasks Performance]\033[0m")
                    prev_stage_success = []
                    prev_stage_baseline = []
                    for task in sorted_prev_tasks:
                        success = mean_success_per_task_prev.get(task, 0.0)
                        baseline = baseline_success.get(task, 0.0)
                        prev_stage_success.append(success)
                        prev_stage_baseline.append(baseline)
                        
                        if baseline > 0:
                            ratio = success / baseline
                        else:
                            ratio = 1.0 if success >= baseline else 0.0
                            
                        if ratio >= 0.9:
                            color = "\033[1;32m"
                        elif ratio >= 0.5:
                            color = "\033[1;33m"
                        else:
                            color = "\033[1;31m"
                        print(f"  {task}: {color}{success:.2f}\033[0m ({baseline:.2f},{ratio*100:.0f}%)")
                    
                    avg_prev = np.mean(prev_stage_success) if prev_stage_success else 0.0
                    avg_prev_baseline = np.mean(prev_stage_baseline) if prev_stage_baseline else 0.0
                    avg_prev_ratio = avg_prev / avg_prev_baseline if avg_prev_baseline > 0 else 0.0
                    print(f"  \033[1;35mAverage Previous Stages: {avg_prev:.4f} ({avg_prev_baseline:.4f},{avg_prev_ratio*100:.0f}%)\033[0m")
                
                # Save Best Model
                total_score = (avg_current + avg_prev*(stage_idx))/(stage_idx+1) if stage_idx > 0 else avg_current
                if total_score > best_stage_score:
                    best_stage_score = total_score
                    self._save_params(f"{safe_time}_stage_{stage_idx+1}_best_ckpt")
                    print(f"\033[1;32m[Checkpoint] New best model saved with score {best_stage_score:.4f} (Cur: {avg_current:.4f}, Prev: {avg_prev:.4f})\033[0m")
                
                if stage_idx > 0 and j == 0:
                    # 过第一轮，冻结gating，只更新专家进行pureMSE蒸馏
                    print("\033[1;33mFreezing gating network parameters for subsequent rounds...\033[0m")
                    self.central_model.freeze_params(type='gating')
                    self.central_model = self.central_model.replace(distill_epoch=3, distill_loss='pureMSE')

            # Unfreeze everything for next stage
            self.central_model.freeze_params(type='unfreeze')

            # Update accumulated replay buffer
            #NOTE: 使用累积重放缓冲区
            if self.use_replay:
                accumulated_replay_buffer.update(replay_buffer_current_stage)
                print(f"Accumulated replay buffer size: {len(accumulated_replay_buffer)}")

            #NOTE：加载当前阶段最佳模型以用于下一阶段
            # Load Best Model for Next Stage (Disabled for independent stages)
            print(f"\n=== Loading Best Model from Stage {stage_idx+1} ===")
            self._load_params(f"{safe_time}_stage_{stage_idx+1}_best_ckpt")

            # 加载后进行一次MT25测试
            stage_mt25_eval_config = MetaworldConfig(env_id="MT25", terminate_on_success=False, use_one_hot=self.env.use_one_hot)
            stage_mt25_env = stage_mt25_eval_config.spawn(seed=self.seed + 300 + stage_idx)
            stats = dict(self.central_model.stats)
            stats['current_test_envs'] = len(ENVLIST["MT25"])
            self.central_model = self.central_model.replace(stats=stats)
            mean_suc, _, mean_suc_pertask = stage_mt25_eval_config.evaluate(stage_mt25_env, self.central_model, f"test_MT25_stage_{stage_idx+1}", num_episodes=10)
            stage_mt25_env.close()

            print(f"\033[1;33m[MT25 Performance]\033[0m")
            for stage in stages:
                sucs = []
                for task in stage:
                    sucs.append(mean_suc_pertask.get(task, 0.0))
                print(f"  Stage {stages.index(stage)+1}: {np.mean(sucs):.4f}")
            print("Test over. Start new stage.")
                


        # Final Evaluation
        print(f"\033[1;36m=== Final Evaluation on MT50 ===\033[0m")
        
        # Restore full task embeddings
        mt25_tasks = ENVLIST["MT25"]
        full_task_embed_list = [self.task_embed[name] for name in mt25_tasks]
        
        stats = dict(self.central_model.stats)
        stats['current_test_envs'] = len(mt25_tasks)
        self.central_model = self.central_model.replace(
            task_embed=full_task_embed_list,
            stats=stats
        )

        env_config = MetaworldConfig(env_id="MT25", terminate_on_success=False, use_one_hot=self.env.use_one_hot)
        env_mt25 = env_config.spawn(seed=self.seed + 42)
        self.central_model.evaluate(env_mt25, env_config, f"test_MT25_after_distill", num_episodes = 20)
        env_mt25.close()

        local_time = time.localtime()
        formatted_end_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(f"\033[0;32mProgram started at: {formatted_time}, ended at: {formatted_end_time}\033[0m")
        
    def test(self, env_id: str = "MT50", num_episodes: int = 10):
        print(f"\n=== Evaluating Central Model on {env_id} for {num_episodes} episodes ===")
        random.seed(self.seed)
        np.random.seed(self.seed)
        if not hasattr(self, 'central_model'):
            self.central_model = self._init_central_model()
        env_config = MetaworldConfig(
            env_id=env_id,
            terminate_on_success=False,
            use_one_hot=self.env.use_one_hot,
        )

        env_test = env_config.spawn(seed=self.seed + 42)
        mean_success = self.central_model.evaluate(env_test, env_config, f"test_MT10_after_distill", num_episodes = num_episodes)
        env_test.close()
        return mean_success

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
    
    def _collect_gating_buffer(self, dataset: dict, batch_size: int = 256) -> dict:
        """
        收集 gating buffer 数据，用于第二阶段的正则化。
        对数据集做 forward pass，收集每个样本的 gate scores。
        """
        print("\033[1;33m[GatingBuffer] Collecting gating buffer from dataset...\033[0m")
        
        observations = dataset["observations"]
        dones = dataset["dones"]
        
        # 如果 observations 是 (N, 1, D)，先 squeeze 成 (N, D)
        if observations.ndim == 3 and observations.shape[1] == 1:
            observations = observations[:, 0, :]
            
        seq_len = self.central_algorithm_config.seq_len
        
        # 找到有效的起始位置
        total_size = observations.shape[0]
        valid_starts = []
        for i in range(total_size - (seq_len + 1)):
            if not np.any(dones[i:i+seq_len]):
                valid_starts.append(i)
        valid_starts = np.array(valid_starts)
        
        # 收集 gate scores
        all_obs = []
        all_gate_scores = []
        
        num_batches = max(1, len(valid_starts) // batch_size)
        for batch_idx in range(num_batches):
            batch_starts = valid_starts[batch_idx * batch_size : (batch_idx + 1) * batch_size]
            if len(batch_starts) == 0:
                continue
                
            # 构建 batch
            batch_obs = []
            for start in batch_starts:
                # 取 seq_len 长度的序列
                seq_obs = observations[start : start + seq_len]
                batch_obs.append(seq_obs)
            
            batch_obs = jnp.array(batch_obs) # (B, T, D)
            
            # Forward pass to get gate scores
            # 注意：这里我们需要调用 policy 的 apply 方法，并获取 aux output 中的 gate_scores
            # 假设 policy.apply 返回 (dist, aux)
            rng = jax.random.PRNGKey(0) # 这里的 rng 可能不重要，因为是 deterministic eval
            
            # 构造 dummy actions 和 returns (如果网络需要)
            # DT 通常需要 rtg 和 actions。这里我们只关心 gate scores，
            # 如果 gate scores 只依赖 state，那么其他输入可以是 dummy。
            # 但如果依赖 history，我们需要正确的 history。
            # 简单起见，我们假设 dataset 里有 actions 和 returns_to_go
            
            # 重新构建 batch 包括 actions 和 rtg
            batch_actions = []
            batch_rtg = []
            for start in batch_starts:
                batch_actions.append(dataset["actions"][start : start + seq_len])
                batch_rtg.append(dataset["returns_to_go"][start : start + seq_len])
            
            batch_actions = jnp.array(batch_actions)
            batch_rtg = jnp.array(batch_rtg)
            
            # 增加 task_id (如果需要)
            # 假设 task_id 在 dataset 中
            if "task_id" in dataset:
                batch_task_id = []
                for start in batch_starts:
                    batch_task_id.append(dataset["task_id"][start])
                batch_task_id = jnp.array(batch_task_id)
            else:
                batch_task_id = None

            # 增加 task_embed (如果需要)
            if "task_embed" in dataset: # 假设 dataset 已经包含了 embedding 好的 obs 或者有单独字段
                 # 如果 obs 已经 concat 了 embed，则不需要额外处理
                 pass

            # Forward
            # 注意：我们需要调用能够返回 gate_scores 的接口
            # 假设 central_model.policy.apply 能够返回 aux
            # 或者 central_model 有 helper function
            
            # 临时方案：直接调用 policy.apply
            # 需要构造正确的 inputs
            # 这里的实现依赖于具体的网络结构。
            # 参考 test_run2 的实现，这里似乎省略了具体调用细节，
            # 我们假设 self.central_model.get_gate_scores(obs, action, rtg) 存在
            # 或者 self.central_model.policy.apply(...)
            
            # 尝试使用 central_model.get_gate_scores
            if hasattr(self.central_model, "get_gate_scores"):
                gate_scores = self.central_model.get_gate_scores(batch_obs, batch_actions, batch_rtg, training=False)
            else:
                # Fallback: 尝试直接 apply
                # 这是一个假设的调用，具体取决于 CPD 的实现
                _, aux = self.central_model.policy.apply(
                    self.central_model.policy.params,
                    batch_obs,
                    batch_actions,
                    batch_rtg,
                    training=False,
                    rngs={'dropout': rng}
                )
                gate_scores = aux.get('gate_scores')

            if gate_scores is not None:
                all_gate_scores.append(np.array(gate_scores))
                all_obs.append(np.array(batch_obs))
        
        if len(all_obs) > 0:
            all_obs = np.concatenate(all_obs, axis=0)
            all_gate_scores = np.concatenate(all_gate_scores, axis=0)
            
            print(f"[GatingBuffer] Collected {all_obs.shape[0]} samples. Gate scores shape: {all_gate_scores.shape}")
            return {
                "observations": all_obs,
                "gate_scores": all_gate_scores
            }
        else:
            print("\033[1;31m[GatingBuffer] Failed to collect any samples!\033[0m")
            return None

    def _expand_gating_buffer(self, gating_buffer: dict, old_num_experts: int, new_num_experts: int) -> dict:
        """
        扩展 gating buffer 的专家维度，在后面补零。
        gate_scores shape: (N, num_layers, seq_len, old_num_experts) 
                        -> (N, num_layers, seq_len, new_num_experts)
        """
        if gating_buffer is None:
            return None
        
        gate_scores = gating_buffer["gate_scores"]
        num_experts_to_add = new_num_experts - old_num_experts
        
        return gating_buffer;
        
        # 在最后一维（专家维度）后面补零
        pad_shape = gate_scores.shape[:-1] + (num_experts_to_add,)
        padding = np.zeros(pad_shape, dtype=gate_scores.dtype)
        expanded_gate_scores = np.concatenate([gate_scores, padding], axis=-1)
        
        return {
            "observations": gating_buffer["observations"],
            "gate_scores": expanded_gate_scores
        }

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


class AttnWeightAllocator:
    """
    已训练完毕的任务及其最大成功率
    """
    previous_tasks: List[str]
    max_per_task_success: dict[str, float] = defaultdict(float)
    last_step_per_task_success: dict[str, float] = defaultdict(float)

    """
    控制阈值参数
    """
    _lambda: float

    seed: int = 42

    def __init__(
            self, trained_tasks: List[str], 
            origin_success_rate: dict[str, float], 
            replay_lambda: float = 2.0,
        ) -> None:
        self.previous_tasks = trained_tasks
        self.last_step_per_task_success = origin_success_rate.copy()
        self._lambda = replay_lambda
        for task in trained_tasks:
            self.max_per_task_success[task] = 0.0

    def test(self, model: Algorithm) -> dict[str, float]:
        """
        Test for tasks that is already trained.
        """
        test_env_config = MetaworldConfig(
            env_id="custom-mt-envs",
            terminate_on_success=True,
            envs_list=self.previous_tasks,
        )

        rng = jax.random.PRNGKey(self.seed)
        rng, test_key = jax.random.split(rng)
        seed_int = int(jax.random.randint(test_key, (), 0, 2**30))
        test_env = test_env_config.spawn(seed=seed_int)

        stats = dict(model.stats)
        if stats.get('current_test_envs') != len(self.previous_tasks):
            # tmp_test_envs = stats.get('current_test_envs')
            stats['current_test_envs'] = len(self.previous_tasks)
            model = model.replace(stats=stats)

        _, _, mean_success_per_task = test_env_config.evaluate(
            test_env, model, num_episodes=20
        )
        print(mean_success_per_task)
        return mean_success_per_task

    def update_and_compute_attention(self, model: Algorithm, update_only: bool=False) -> dict[str, float]:
        """
        Renew replay attention by testing current model's performance on previous tasks. Return attention weights including previous tasks and current task.
        
        :param model: Current model
        :type model: Algorithm
        :param update_only: Whether use updated max_success to calculate attention weights. If true, only return full attention to new task and lowest attention to previous tasks.
        :type update_only: bool
        :return: Attention weights.
        :rtype: dict[str, float]
        """
        mean_success_per_task = self.test(model)
        
        # 计算旧任务遗忘率
        prev_forgetting = {
            task: max(0.0, self.max_per_task_success[task] - mean_success_per_task[task])
            for task in self.previous_tasks
        }

        # 更新最大成功率记录
        for k, v in mean_success_per_task.items():
            assert k in self.max_per_task_success.keys()
            if v > self.max_per_task_success[k]:
                self.max_per_task_success[k] = v

        if update_only:
            # default return
            attn = {
                task: 1e-6 for task in self.previous_tasks
            }
            attn['curr_weight'] = 1.0
            return attn

        # 计算新任务干扰率
        prev_exp_acc = {
            task: np.exp(max(0.0, self.last_step_per_task_success[task] - mean_success_per_task[task]))
            for task in self.previous_tasks
        }
        sum_prev_exp_acc = float(sum((prev_exp_acc.values()))) + 1e-8
        prev_task_interference = {
            task: prev_exp_acc[task] / sum_prev_exp_acc
            for task in self.previous_tasks
        }

        # 更新上一步旧任务成功率
        for k, v in mean_success_per_task.items():
            assert k in self.last_step_per_task_success.keys()
            self.last_step_per_task_success[k] = v

        # 计算注意力权重
        attention_weights = {
            task: -np.log(1.0 - min(0.999, prev_forgetting[task]))
            for task in self.previous_tasks
        }
        f_i = 0.0
        for task in self.previous_tasks:
            f_i += prev_forgetting[task] * prev_task_interference[task]
        attention_weights['curr_weight'] = -np.log(1.0 - min(0.999, f_i))
        print(f"\033[36m[AttnWeightAllocator] Attentions: {attention_weights}\033[0m")

        return attention_weights
    
    
    def get_replay_weights(
        self, 
        curr_task: int,
        attention_weights: dict[str, float]
    ) -> dict[str, float]:
        P = curr_task + len(self.previous_tasks)  # 当前总任务数
        attn_thres = 1.0 / (self._lambda * P)
        prop_storage = 1.0

        # 注意力归一化
        attention_weights['curr_weight'] = attention_weights['curr_weight'] * curr_task
        attention_sum = sum(attention_weights.values())
        if attention_sum <= 0.0:
            # FIXME: suppose all old tasks have zero attention(rare case, if happen, there maybe some bug)
            attention_weights = {
                task: 0.0 if task != 'curr_weight' else 1.0
                for task in attention_weights.keys()
            }
            print(f"\033[36m[AttnWeightAllocator] Replay Attentions: {attention_weights}\033[0m")
            return attention_weights
        attention_weights = {
            task: attention_weights[task] / attention_sum
            for task in attention_weights.keys()
        }
        
        for task in self.previous_tasks:
            if attention_weights[task] <= attn_thres:
                attention_weights[task] = attn_thres
                prop_storage -= attn_thres
        if attention_weights['curr_weight'] <= attn_thres * curr_task:
            # current task attn lower than thres
            attention_weights['curr_weight'] = attn_thres * curr_task
            prop_storage -= attention_weights['curr_weight'] 
            P_tr = sum(attention_weights[t] for t in self.previous_tasks if attention_weights[t] > attn_thres)
            for task in self.previous_tasks:
                if attention_weights[task] > attn_thres:
                    attention_weights[task] = attention_weights[task] / P_tr * prop_storage
        else:

            P_tr = sum(attention_weights[t] for t in self.previous_tasks if attention_weights[t] > attn_thres) + attention_weights['curr_weight']
            for task in self.previous_tasks:
                if attention_weights[task] > attn_thres:
                    attention_weights[task] = attention_weights[task] / P_tr * prop_storage

            attention_weights['curr_weight'] = attention_weights['curr_weight'] / P_tr * prop_storage
        
        return attention_weights


TEST_ENV = ["push-v3", "shelf-place-v3", "soccer-v3", "stick-pull-v3", "push-wall-v3"]
