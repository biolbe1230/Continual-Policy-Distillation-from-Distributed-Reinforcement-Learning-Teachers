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
from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import DTKWConfig, TEConfig,TE
from gymnasium.vector.vector_env import AutoresetMode
from metaworld_algorithms.config.rl import (
    AlgorithmConfig,
)
from metaworld_algorithms.config.networks import SeqTransformerPolicyConfig,ContextTransformerConfig,DecisionTransformerConfig
from metaworld_algorithms.types import CheckpointMetadata, GymVectorEnv, METAWORLD_ENV_NAMES
from metaworld_algorithms.rl.algorithms import (
    get_algorithm_for_config, 
    Algorithm, 
    DTKW, DTKWConfig,
    WorkerPPO, WorkerPPOConfig,
)
from metaworld_algorithms.types import ENCODERS,ENVLIST
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel
from .distribute_run import Worker, WorkerStatus

@dataclass
class TestRun:
    run_name: str
    seed: int
    data_dir: pathlib.Path

    env: EnvConfig
    central_algorithm_config: AlgorithmConfig
    test_worker_config : AlgorithmConfig
    task_embedding_config: TEConfig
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
    
    def __post_init__(self) -> None:
        self._timestamp = str(int(time.time()))
        # assert isinstance(self.central_algorithm_config, DTKWConfig) # only support DTKW
        assert isinstance(self.test_worker_config, WorkerPPOConfig) # only support WorkerPPO

    def _get_data_dir(self) -> pathlib.Path:
        return self.data_dir.absolute() / f"{self.run_name}_{self.seed}"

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
                load_path = f"/tmp/te_final2"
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
        for worker_id in range(len(sample_env)):
            algorithm_cls = get_algorithm_for_config(self.test_worker_config)
            worker_env = MetaworldConfig(
                env_id="MT1",
                env_name=sample_env[worker_id % len(sample_env)],
                terminate_on_success=True,
            )
            worker_algorithm = algorithm_cls.initialize(
                self.test_worker_config, worker_env, seed=self.seed + worker_id
            )
            # file addr refer to distribute_run.py
            worker_params = checkpointer.restore(self.data_dir.absolute() / f"{self.run_name}_42" / f"worker_{worker_id}")  

            worker = Worker(
                worker_id=worker_id,
                algorithm=worker_algorithm.replace(policy=worker_algorithm.policy.replace(params=worker_params)),
                task_id=sample_env[worker_id % len(sample_env)],
                env_config=self.env,
                status=WorkerStatus.IDLE,
            )
            workers.append(worker)
        return workers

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
            print(f"Collecting {steps} steps of distillation data from worker {worker_id}...")
            start = time.time()
            distillation_dataset, _ = worker.algorithm._collect_distillation_data(
                worker_env, num_steps=steps, onehot_vec=onehot_vec, worker_id=worker.worker_id  # 采样步数可配置
            )
            end = time.time()
            print(f"Collect finish using {end - start}s. Start update...")

            current_ratio = 0.6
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
            best_traj = TrajectorySelector.select_topk_trajs(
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
            print(f"[Collect Workers] Add {len(best_traj)} trajs to replay buffer.")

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
        save_path = self._get_data_dir() / save_name
        if save_path.exists():
            shutil.rmtree(save_path)  
        PyTreeCheckpointer().save(save_path.absolute(), self.central_model.policy.params)
        print(f"\033[1;34m[Checkpoint] Saved model to {save_path}\033[0m")

    def _load_params(self, save_name: str) -> None:
        """读取指定目录的参数并覆盖当前中心模型"""
        save_path = self._get_data_dir() / save_name
        if not save_path.exists():
            print(f"\033[1;31m[Error] Checkpoint {save_path} not found!\033[0m")
            return
        
        loaded_params = PyTreeCheckpointer().restore(save_path.absolute())
        self.central_model = self.central_model.replace(
            policy=self.central_model.policy.replace(params=loaded_params)
        )
        print(f"\033[1;34m[Checkpoint] Loaded model from {save_path}\033[0m")
    
    def _save_params_tmp(self, save_name: str) -> None:
        """保存当前中心模型参数到指定目录"""
        save_path = pathlib.Path("/tmp") / save_name
        if save_path.exists():
            shutil.rmtree(save_path)  
        PyTreeCheckpointer().save(save_path.absolute(), self.central_model.policy.params)
        print(f"\033[1;34m[Checkpoint] Saved model to {save_path}\033[0m")

    def _load_params_tmp(self, save_name: str) -> None:
        """读取指定目录的参数并覆盖当前中心模型"""
        save_path = pathlib.Path("/tmp") / save_name
        if not save_path.exists():
            print(f"\033[1;31m[Error] Checkpoint {save_path} not found!\033[0m")
            return
        
        loaded_params = PyTreeCheckpointer().restore(save_path.absolute())
        self.central_model = self.central_model.replace(
            policy=self.central_model.policy.replace(params=loaded_params)
        )
        print(f"\033[1;34m[Checkpoint] Loaded model from {save_path}\033[0m")
    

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
            observations = observations.squeeze(axis=1)
            
        seq_len = self.central_algorithm_config.seq_len
        
        # 找到有效的起始位置
        total_size = observations.shape[0]
        valid_starts = []
        for i in range(total_size - (seq_len + 1)):
            if not dones[i:i + seq_len + 1].any():
                valid_starts.append(i)
        valid_starts = np.array(valid_starts)
        
        # 收集 gate scores
        all_obs = []
        all_gate_scores = []
        
        num_batches = max(1, len(valid_starts) // batch_size)
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(valid_starts))
            batch_indices = valid_starts[start_idx:end_idx]
            
            # 构建 batch
            batch_obs = np.stack([observations[i:i + seq_len] for i in batch_indices])
            
            # Forward pass 获取 gate scores
            _, aux_info = self.central_model.policy.apply_fn(
                self.central_model.policy.params, 
                jnp.array(batch_obs), 
                deterministic=True
            )
            
            # expert_weights shape: (num_layers, batch, seq_len, topk)
            # 我们需要把它转换为完整的 gate scores
            expert_weights = aux_info.get("expert_weights", None)
            expert_assignments = aux_info.get("expert_assignments", None)
            
            if expert_weights is not None and expert_assignments is not None:
                num_layers = expert_weights.shape[0]
                batch_sz = expert_weights.shape[1]
                seq_l = expert_weights.shape[2]
                num_experts = self.central_algorithm_config.policy_config.network_config.num_experts
                
                # 构建完整的 gate scores: (batch, num_layers, seq_len, num_experts)
                full_gate_scores = np.zeros((batch_sz, num_layers, seq_l, num_experts))
                
                for layer_idx in range(num_layers):
                    layer_weights = np.array(expert_weights[layer_idx])  # (batch, seq_len, topk)
                    layer_indices = np.array(expert_assignments[layer_idx])  # (batch, seq_len, topk)
                    
                    # 将 topk weights 放到对应的 expert 位置
                    # 使用高级索引一次性赋值，避免三层循环
                    # layer_indices: (batch, seq_len, topk) -> 对应 full_gate_scores 的最后一维索引
                    # 我们需要构造前三个维度的索引网格
                    
                    # b_idx: (batch, 1, 1) -> (batch, seq_len, topk)
                    b_idx = np.arange(batch_sz)[:, None, None]
                    # s_idx: (1, seq_len, 1) -> (batch, seq_len, topk)
                    s_idx = np.arange(seq_l)[None, :, None]
                    # k_idx: (1, 1, topk) -> (batch, seq_len, topk) (实际上不需要k_idx，因为我们是对最后一维赋值)
                    
                    # 直接赋值
                    full_gate_scores[:, layer_idx, :, :][b_idx, s_idx, layer_indices] = layer_weights
                
                # # 打印前几个样本的 gate scores
                # if batch_idx == 0:
                #     print(f"\033[1;36m[GatingBuffer] Sample gate scores (Layer 0, Batch 0, Step 0): {full_gate_scores[0, 0, 0, :]}\033[0m")
                #     print(f"\033[1;36m[GatingBuffer] Sample gate scores (Layer 0, Batch 0, Step 1): {full_gate_scores[0, 0, 1, :]}\033[0m")

                all_obs.append(batch_obs)
                all_gate_scores.append(full_gate_scores)
        
        if len(all_obs) > 0:
            gating_buffer = {
                "observations": np.concatenate(all_obs, axis=0),
                "gate_scores": np.concatenate(all_gate_scores, axis=0)
            }
            print(f"\033[1;32m[GatingBuffer] Collected {gating_buffer['observations'].shape[0]} samples\033[0m")
            return gating_buffer
        else:
            print("\033[1;31m[GatingBuffer] No valid samples collected!\033[0m")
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
        
        if num_experts_to_add <= 0:
            return gating_buffer
        
        # 在最后一维（专家维度）后面补零
        pad_shape = gate_scores.shape[:-1] + (num_experts_to_add,)
        padding = np.zeros(pad_shape, dtype=gate_scores.dtype)
        expanded_gate_scores = np.concatenate([gate_scores, padding], axis=-1)
        
        return {
            "observations": gating_buffer["observations"],
            "gate_scores": expanded_gate_scores
        }


    def start(self):
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError(
                "No accelerator found, aborting. Devices: %s" % jax.devices()
            )
        
        random.seed(self.seed)
        np.random.seed(self.seed)

        # wandb.init(
        #     # dir=str(self._get_data_dir()),
        #     project=self._wandb_project,
        #     entity=self._wandb_entity,
        #     name=f"Test_{self.seed}",
        #     config={
        #         "run_name": self.run_name,
        #         "seed": self.seed,
        #         "env": self.env.env_id,
        #         "train": self.central_algorithm_config
        #     }
        # )

        local_time = time.localtime()
        formatted_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(formatted_time)
        print(self.central_algorithm_config)
        # init cm & trained workers
        print(f"\033[1;32mInitializing central model with learning rate {self.central_algorithm_config.learning_rate}...\033[0m")
        self.central_model = self._init_central_model()
        
        
        if self.use_te:
            self.task_embedder = self._init_task_embedder()
        # Get environment names
        sample_env_names = ENVLIST[self.env.env_id]
        self.onehot_encoder = ENCODERS[self.env.env_id]

        # Initialize workers
        # Here we assume that the number of sample_env_names equals to the number of trained workers
        print(f"\033[1;32mInitializing workers...\033[0m")
        self.workers = self._init_workers(sample_env_names)

        # Separate workers into MT10 and non-MT10 groups
        mt10_env_names = set(ENVLIST["MT10"])
        mt10_workers = [w for w in self.workers if w.task_id in mt10_env_names]
        other_workers = [w for w in self.workers if w.task_id not in mt10_env_names]
        
        # set distilled workers in round 1/2
        workers_round1 = mt10_workers
        workers_round2 = other_workers

        print(f"\033[1;32mSeparated workers: {len(mt10_workers)} MT10 workers and {len(other_workers)} other workers.\033[0m")

        difficulty =   {}
        baseline_success = {}

        ###########################
        #  First Distill process  #
        ###########################
        # use a dict keyed by task/env name
        self.task_embed = {
            sample_env_names[w.worker_id]: jnp.zeros((self.task_embedding_config.policy_config.embedding_dim,))
            for w in self.workers
        }

        # if self.use_te:
        #     for i in range(self.rounds):
        #         print(f"\n=== Task Embedding Update Round {i+1}/{self.rounds} ===")
        #         self.task_embedder, log_dict = self.task_embedder.update(
        #             accumulated_trajectory,
        #         )

        # ====== Fist Stage，Learn 10 workers =======
        best_mt10_score = -1.0

        # FIXME: 改动
        prev_task_names = [w.task_id for w in workers_round1]

        if self.mt25_only == False:
            accumulated_dataset, replay_buffer, accumulated_trajectory, ewc_dataset = self._collect_workers_data(
                workers_round1, sample_env_names  # FIXME: 改动
            )
            # Use the first 10 embeddings (preserving the insertion order from self.workers) as a list
            task_embed_list = list(self.task_embed.values())[:10]  # FIXME: 改动
            self.central_model = self.central_model.replace(task_embed=task_embed_list)


            for i in range(self.rounds):
                print(f"\n=== MT10 Distillation Update Round {i+1} ===")
                start = time.time()
                self.central_model, log_dict = self.central_model.Sequpdate(
                    accumulated_dataset,  # distillation_dataset,
                    learning_rate=self.central_algorithm_config.learning_rate,
                    batch_size=self.distill_batch_size,
                )

                mean_success_per_task = self.test(env_id="custom-mt-envs", num_episodes=10, envs_list=prev_task_names)
                # Saving    
                current_avg_score = np.mean(list(mean_success_per_task.values()))
                if current_avg_score > best_mt10_score:
                    best_mt10_score = current_avg_score
                    self._save_params(f"best_mt10_ckpt_{self.seed}")

                if current_avg_score > 0.84:
                    print(f"\033[0;32mEarly stopping as average MT10 success {current_avg_score:.4f} > 0.84\033[0m")
                    break

                print(f"\nUpdate finish using {time.time() - start}s.")
                print()

            print("\n=== Loading Best MT10 Model for Stage 2 ===")
            self._load_params(f"best_mt10_ckpt_{self.seed}")
            self.test(env_id="custom-mt-envs", num_episodes=10, envs_list=prev_task_names)

            # 蒸馏后计算fisher矩阵
            ewc_params = None
            if self.use_ewc:
                assert isinstance(self.central_model, DTKW)

                # 平铺replay_dataset
                replay_observations = jnp.concatenate([d['observations'] for d in replay_buffer.values()], axis=0)
                replay_action_means = jnp.concatenate([d['action_means'] for d in replay_buffer.values()], axis=0)
                replay_dones = jnp.concatenate([d['dones'] for d in replay_buffer.values()], axis=0)

                ewc_dataset = {
                    'observations': replay_observations,
                    'action_means': replay_action_means,
                    'dones': replay_dones,
                }

                start = time.time()
                fisher_matrix = self.central_model.compute_fisher_diagonal(
                    ewc_dataset, batch_size=64
                )
                print(f"Fisher information computed using {time.time() - start}s.")
                old_params = self.central_model.policy.params
                ewc_params = {
                    'estimated_fisher': fisher_matrix,      # 来自前10个任务
                    'lambda': self.ewc_lambda               # EWC正则化系数
                }

        # 替换第一轮蒸馏配置并收集上一轮数据的 gating buffer
        self.central_model = self.central_model.replace(distill_epoch=2, distill_loss='gatingRegMSE')
        if self.mt25_only == False and self.central_model.distill_loss == "gatingRegMSE":
            print("\n=== Collecting Gating Buffer from MT10 dataset ===")
            gating_buffer = self._collect_gating_buffer(accumulated_dataset, batch_size=self.distill_batch_size)
        else:
            gating_buffer = None


        # 扩展专家数量
        old_params = self.central_model.policy.params
        old_num_experts = self.central_model.num_experts
        self.central_model = self.central_model.expand_experts(8)
        self.central_model.freeze_params(type='experts')
        self.test(env_id="custom-mt-envs", num_episodes=20, envs_list=prev_task_names)

        if gating_buffer is not None:
            gating_buffer = self._expand_gating_buffer(gating_buffer, old_num_experts, self.central_model.num_experts)


        # # 初始化注意力分配器
        # # per_task_success = self.test("MT10", 10)
        # per_task_success = self.test(env_id="custom-mt-envs", num_episodes=10, envs_list=prev_task_names)
        # attn_alloc = AttnWeightAllocator(prev_task_names, per_task_success, self.replay_lambda)

        # # 按 test_env_names 的顺序从 self.task_embed 中取值，然后转为 list
        # task_embed_list = [
        #     self.task_embed.get(name)
        #     for name in prev_task_names
        # ]
        # stats = dict(self.central_model.stats)
        # # 此外因为没有调用dtkw的evaluate，所以需要手动调整测试环境数量
        # stats['current_test_envs'] = len(prev_task_names)
        # self.central_model = self.central_model.replace(task_embed=task_embed_list,stats=stats)
        # # attn_alloc.test(self.central_model)
        # prev_task_attn = attn_alloc.update_and_compute_attention(self.central_model, update_only=True) # 需要提前更新最大测试结果


        ###########################
        #  Second Distill process #
        ###########################
        stats = dict(self.central_model.stats)
        stats['round_step'] = 0
        self.central_model = self.central_model.replace(stats=stats)
        curr_task_names = [w.task_id for w in workers_round2]

        # 收集第二轮任务的数据
        if self.mt25_only:
            accumulated_dataset, replay_buffer2, accumulated_trajectory, _ = self._collect_workers_data(self.workers, sample_env_names)
            task_embed_list = list(self.task_embed.values())[:25]
            self.central_model = self.central_model.replace(task_embed=task_embed_list)
        else:
            accumulated_dataset, replay_buffer2, accumulated_trajectory, _ = self._collect_workers_data(workers_round2, sample_env_names)  # FIXME: 改动
            task_embed_list = list(self.task_embed.values())[:25]  # FIXME: 改动
            self.central_model = self.central_model.replace(task_embed=task_embed_list)

        # if self.use_te:
        #     for i in range(self.rounds):
        #         print(f"\n=== Task Embedding Update Round {i+1}/{self.rounds} ===")
        #         self.task_embedder, log_dict = self.task_embedder.update(
        #             accumulated_trajectory,
        #         )
        # self.save_task_embedder()


        # ====== Second Stage，Learn 15 workers =======
        best_mt25_score = -1.0
        change_frozen = False  # 一次性修改冻结参数

        for i in range(self.rounds):
            print(f"\n=== MT25 Distillation Update Round {i+1} ===")
            start = time.time()
            # # 计算重放权重
            # if self.use_replay:
            #     if prev_task_attn is not None:
            #         attn_weights = attn_alloc.get_replay_weights(15, prev_task_attn)
            #     else:
            #         attn_weights = None
            # 更新
            self.central_model, log_dict = self.central_model.Sequpdate(
                accumulated_dataset, # distillation_dataset,
                learning_rate=self.central_algorithm_config.learning_rate,
                batch_size=self.distill_batch_size,
                # attn_weights=attn_weights,
                replay_dataset=replay_buffer if self.use_replay else None,
                old_params=old_params if self.use_ewc else None,
                ewc_params=ewc_params if self.use_ewc else None,
                gating_buffer=gating_buffer if self.central_model.distill_loss == "gatingRegMSE" else None,
            )
            # # 更新重放注意力
            # if self.use_replay:
            #     prev_task_attn = attn_alloc.update_and_compute_attention(self.central_model, update_only=False)

            mean_success_per_task = self.test(env_id="custom-mt-envs", num_episodes=10, envs_list=prev_task_names + curr_task_names)

            print(f"\nUpdate finish using {time.time() - start}s.")

            # 修改冻结参数
            if not change_frozen:
                assert isinstance(self.central_model, DTKW)
                self.central_model.freeze_params(type='gating')
                self.central_model = self.central_model.replace(
                    distill_epoch=self.central_algorithm_config.distill_num_epochs,
                    distill_loss=self.central_algorithm_config.distill_loss,
                )  # 后续轮次只蒸馏3个epoch
                change_frozen = True

            # Saving
            current_avg_score = np.mean(list(mean_success_per_task.values()))
            if current_avg_score > best_mt25_score:
                best_mt25_score = current_avg_score
                self._save_params(f"best_mt25_ckpt_{self.seed}")

        # 最后评估一次 MT10 来测试留存率
        self._load_params(f"best_mt25_ckpt_{self.seed}")
        print("\n===== Final test after all distillations =====")
        env_config = MetaworldConfig(env_id="custom-mt-envs", terminate_on_success=False, use_one_hot=self.env.use_one_hot, envs_list=prev_task_names)

        env_mt10 = env_config.spawn(seed=self.seed + 42)
        mt10_pertask_success = self.central_model.evaluate(env_mt10, env_config, f"test_MT10_after_distill", num_episodes = 20)
        env_mt10.close()


        # 最后评估一次 MT25 来测试整体性能
        env_config = MetaworldConfig(env_id="custom-mt-envs", terminate_on_success=False, use_one_hot=self.env.use_one_hot, envs_list=prev_task_names + curr_task_names)
        env_mt25 = env_config.spawn(seed=self.seed + 42)
        mt25_pertask_success = self.central_model.evaluate(env_mt25, env_config, f"test_MT25_after_distill", num_episodes = 20)
        env_mt25.close()

        # # require MT10 = 0.83±0.01, MT25 = 0.76±0.03
        # if np.mean(list(mt10_pertask_success.values())) > 0.82 and np.mean(list(mt25_pertask_success.values())) > 0.73:
        #     print(f"\033[0;32mCongratulations! Distillation succeeded!\033[0m")
        #     self._save_params("best_mt25_ckpt")
        #     # store final task embedder dict as well
        #     if self.use_te:
        #         save_path = self._get_data_dir() / "best_mt25_ckpt" / "task_embedder.npy"
        #         np.save(save_path, self.task_embed)
        #     print(f"\033[0;32mBest MT25 model and task embeddings save to 'best_mt25_ckpt'.\033[0m")
        # else:
        #     print(f"\033[0;31mDistillation failed to reach target performance.\033[0m")


        local_time = time.localtime()
        formatted_end_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(f"\033[0;32mProgram started at: {formatted_time}, ended at: {formatted_end_time}\033[0m")
        
    def test(self, env_id: str = "MT25", num_episodes: int = 10, envs_list: Optional[List[str]] = None) -> dict:
        print(f"\n=== Evaluating Central Model on {env_id} for {num_episodes} episodes ===")
        random.seed(self.seed)
        np.random.seed(self.seed)
        if not hasattr(self, 'central_model'):
            self.central_model = self._init_central_model()

        if env_id == "custom-mt-envs":
            assert envs_list is not None, "env_list must be provided for custom-mt-envs"
            env_config = MetaworldConfig(
                env_id=env_id,
                terminate_on_success=False,
                use_one_hot=self.env.use_one_hot,
                envs_list=envs_list,
            )
        else:
            env_config = MetaworldConfig(
                env_id=env_id,
                terminate_on_success=False,
                use_one_hot=self.env.use_one_hot,
            )

        env_test = env_config.spawn(seed=self.seed + 42)
        mean_success = self.central_model.evaluate(env_test, env_config, num_episodes = num_episodes)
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
    

@dataclass
class TrajectorySelector:
    def select_topk_trajs(input_trajs: List[dict], k: int, score_method: str="", emb_method: str="base") -> List[dict]:
        print(f"[EDER] Building features for {len(input_trajs)} trajectory...")
        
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
            P_tr = sum(attention_weights[t] for t in self.previous_tasks if attention_weights[t] > attn_thres) \
                + attention_weights['curr_weight']
            for task in self.previous_tasks:
                if attention_weights[task] > attn_thres:
                    attention_weights[task] = attention_weights[task] / P_tr * prop_storage

            attention_weights['curr_weight'] = attention_weights['curr_weight'] / P_tr * prop_storage
        
        return attention_weights


        
