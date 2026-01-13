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
    use_replay: bool = True
    replay_lambda: float = 2.0
    

    def __post_init__(self) -> None:
        self._timestamp = str(int(time.time()))
        # assert isinstance(self.central_algorithm_config, DTKWConfig) # only support DTKW
        assert isinstance(self.test_worker_config, WorkerPPOConfig) # only support WorkerPPO

    def _get_local_dir(self) -> pathlib.Path:
        return pathlib.Path("/tmp/metaworld_data/ppo50")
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
                load_path = f"/tmp/te_final3"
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
            # worker_params = checkpointer.restore(self._get_data_dir() / f"worker_{worker_id}")  

            if not load_path.exists():
                print(f"Warning: Worker checkpoint not found at {load_path}, using random init.")
                # worker_algorithm is already initialized with random params above
                worker_params = worker_algorithm.policy.params
            else:
                 worker_params = checkpointer.restore(self._get_data_dir() / f"worker_{worker_id}")
                 worker_algorithm = worker_algorithm.replace(policys=worker_algorithm.policy.replace(params=worker_params))


            worker = Worker(
                worker_id=worker_id,
                algorithm=worker_algorithm.replace(policy=worker_algorithm.policy.replace(params=worker_params)),
                task_id=sample_env[worker_id % len(sample_env)],
                env_config=self.env,
                status=WorkerStatus.IDLE,
            )
            workers.append(worker)
        return workers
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
    def _collect_workers_data(self, workers: List[Worker], env_names: List[str]) -> None:
        # 初始化累积的数据集
        accumulated_dataset = None
        accumulated_trajectory = None
        ewc_dataset = None
        demo_data = []
        for worker in workers:
            worker_id = worker.worker_id
            env_name = env_names[worker_id]
            print(f"=== Processing Worker {worker_id} with env {env_name} ===")
            
            # # 1. Create environment for this worker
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
            # 2. Collect distillation data from this worker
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

            # === 1. 拆分轨迹 ===
            cur_trajs = self.split_into_trajectories(distillation_dataset)
            for traj in cur_trajs:
                traj["task_id"] = worker_id  
            if accumulated_dataset is not None:
                old_trajs = self.split_into_trajectories(accumulated_dataset)
            else:
                old_trajs = []

            best_traj = TrajectorySelector.select_representative_trajectories(
                    cur_trajs, 
                    1, 
                    selection_strategy="topk_score"
                )
            # print(f"    被选中轨迹(best_traj[0])的obs形状: {best_traj[0]['observations'].shape}")
            if self.use_te:
                self.task_embed[worker_id] = self.task_embedder.get_embedding(best_traj[0])
            # print(f"Worker {worker_id} Task Embedding: {self.task_embed[worker_id]}")

            if self.use_te:
                embedding_array = jnp.broadcast_to(self.task_embed[worker_id][None, None, :], (distillation_dataset['observations'].shape[0], 1, self.task_embed[worker_id].shape[-1]))
                distillation_dataset['observations'] = jnp.concatenate([embedding_array, distillation_dataset['observations']], axis=-1)

                # print(distillation_dataset['observations'].shape)

                # Also add task embed to the selected best trajectory's observations
                bt_obs = best_traj[0]['observations']
                # print(bt_obs.shape)
                # handle both (T, 1, D) and (T, D) shapes
                emb_bt = jnp.broadcast_to(self.task_embed[worker_id][None, None, :], (bt_obs.shape[0], bt_obs.shape[1], self.task_embed[worker_id].shape[-1]))
                best_traj[0]['observations'] = jnp.concatenate([emb_bt, bt_obs], axis=-1)

            context_data = {
                'observations': best_traj[0]['observations'][:, :self.central_algorithm_config.seq_len],
                'actions': best_traj[0]['action_means'][:, :self.central_algorithm_config.seq_len]
            }


            demo_data.append(context_data)
            # === 2. 采样轨迹 ===
            # num_cur_traj = int(len(cur_trajs) * current_ratio)
            # num_old_traj = max(1, len(cur_trajs) - num_cur_traj)

            # cur_sampled_dataset = self.sample_trajectories(cur_trajs, num_cur_traj, rng_cur)
            # old_sampled_dataset = self.sample_trajectories(old_trajs, num_old_traj, rng_old) if old_trajs else cur_sampled_dataset

            # === 3. 拼接混合 ===
            # sampled_dataset = {
            #     k: jnp.concatenate([cur_sampled_dataset[k], old_sampled_dataset[k]], axis=0)
            #     for k in cur_sampled_dataset.keys()
            # }

            # === 4. 更新 buffer ===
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

        return accumulated_dataset, demo_data, accumulated_trajectory, ewc_dataset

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
        safe_time = formatted_time.replace(" ", "_").replace(":", "-")

        print(formatted_time)
        print(self.central_algorithm_config)
        # init cm & trained workers
        print(f"\033[1;32mInitializing central model with learning rate {self.central_algorithm_config.learning_rate}...\033[0m")
        self.central_model = self._init_central_model()
        # self.test("MT10", 10)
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
        print(f"\033[1;32mSeparated workers: {len(mt10_workers)} MT10 workers and {len(other_workers)} other workers.\033[0m")

        

        # baseline_success = {}
        # for worker in self.workers:
        #     print(f"=== MT1 Evaluation for Worker {worker.worker_id} ===")
        #     env_config = MetaworldConfig(
        #         env_id="MT1",
        #         env_name=worker.task_id,
        #         terminate_on_success=False,
        #     )
        #     worker_env = env_config.spawn(seed=self.seed)
            
        #     if worker_env.autoreset_mode != AutoresetMode.SAME_STEP:
        #         worker_env.autoreset_mode = AutoresetMode.SAME_STEP
        #     mean_success_rate, mean_returns, _ = (env_config.evaluate(worker_env, worker.algorithm,20))
        #     print(f"Worker {worker.worker_id} ({worker.task_id}) - Success Rate: {mean_success_rate:.4f}, Returns: {mean_returns:.4f}")

        ###########################
        #  First Distill process  #
        ###########################
        self.task_embed = [jnp.zeros((self.task_embedding_config.policy_config.embedding_dim,)) for _ in range(len(self.workers))]

        # if self.use_te:
        #     for i in range(self.rounds):
        #         print(f"\n=== Task Embedding Update Round {i+1}/{self.rounds} ===")
        #         self.task_embedder, log_dict = self.task_embedder.update(
        #             accumulated_trajectory,
        #         )

        # ====== Fist Stage，Learn 10 workers =======
        # self.test(self.env.env_id, 5) # FIXME: test before distill
        # self.test("MT10", 5)
        best_mt10_score = -1.0



        if self.mt25_only == False:
            accumulated_dataset, demo_data, accumulated_trajectory, ewc_dataset = self._collect_workers_data(
                self.workers, sample_env_names
            )
            self.central_model = self.central_model.replace(demo_data=demo_data,task_embed=self.task_embed[:10])

            print(self.task_embed)

            for i in range(self.rounds):
                print(f"\n=== MT10 Distillation Update Round {i+1} ===")
                
                start = time.time()
                if isinstance(self.central_algorithm_config.policy_config, ContextTransformerConfig):
                    self.central_model, log_dict = self.central_model.CTupdate(
                        accumulated_dataset, # distillation_dataset,
                        learning_rate=self.central_algorithm_config.learning_rate,
                        batch_size=self.distill_batch_size,
                    )
                elif isinstance(self.central_algorithm_config.policy_config, DecisionTransformerConfig):
                    self.central_model, log_dict = self.central_model.DTupdate(
                        accumulated_dataset, # distillation_dataset,
                        learning_rate=self.central_algorithm_config.learning_rate,
                        batch_size=self.distill_batch_size,
                    )
                else:
                    self.central_model, log_dict = self.central_model.Sequpdate(
                        accumulated_dataset,  # distillation_dataset,
                        learning_rate=self.central_algorithm_config.learning_rate,
                        batch_size=self.distill_batch_size,
                    )


                mean_success_per_task = self.test("MT10", 10)
                if self.central_algorithm_config.distill_loss == "weightedMSE":
                    self._update_difficulty(mt10_workers, mean_success_per_task, baseline_success)

                # Saving    
                current_avg_score = np.mean(list(mean_success_per_task.values()))
                if current_avg_score > best_mt10_score:
                    best_mt10_score = current_avg_score
                    self._save_params(f"{safe_time}_best_ckpt")

                print(f"\nUpdate finish using {time.time() - start}s.")
                print()

                if self.mt25_only == False:
                    print("\n=== Loading  MT10 Model===")
                    self._load_params(f"{safe_time}_best_ckpt")
                    self.test("MT10",10)

            if self.mt25_only == False:
                print("\n=== Loading Best MT10 Model for Stage 2 ===")
                # self._load_params(f"2025-12-28_12-35-30_best_ckpt")
                self._load_params(f"{safe_time}_best_ckpt")

                self.test("MT10",10)

        old_params = self.central_model.policy.params      
        old_apply_fn = self.central_model.policy.apply_fn  

        # 收集 gating buffer 用于第二阶段的 gatingRegMSE 正则化
        gating_buffer = None
        start_time = time.time()
        if self.mt25_only == False and self.central_algorithm_config.distill_loss == "gatingRegMSE":
            print("\n=== Collecting Gating Buffer from MT10 dataset ===")
            gating_buffer = self._collect_gating_buffer(accumulated_dataset, batch_size=self.distill_batch_size)
        end_time = time.time()
        print(f"Gating buffer collection took {end_time - start_time} seconds.")

        
        self.central_model = self.central_model.expand_experts(12)
        self.test("MT10", 10)

        if gating_buffer is not None:
            gating_buffer = self._expand_gating_buffer(gating_buffer, self.central_model.num_experts, self.central_model.num_experts+8)


        ###########################
        #  Second Distill process #
        ###########################
        stats = dict(self.central_model.stats)
        stats['round_step'] = 0
        self.central_model = self.central_model.replace(stats=stats)
        best_mt10_score = -1.0

        if self.mt25_only:
            accumulated_dataset, demo_data2, accumulated_trajectory, _ = self._collect_workers_data(other_workers, sample_env_names)
            self.central_model = self.central_model.replace(demo_data = demo_data2,task_embed=self.task_embed)
        else:
            accumulated_dataset, demo_data2, accumulated_trajectory, _ = self._collect_workers_data(other_workers, sample_env_names)
            self.central_model = self.central_model.replace(demo_data=demo_data+demo_data2,task_embed=self.task_embed)
            # accumulated_dataset, demo_data2, accumulated_trajectory, _ = self._collect_workers_data(self.workers, sample_env_names)
            # self.central_model = self.central_model.replace(demo_data = demo_data2,task_embed=self.task_embed)


        # if self.use_te:
        #     for i in range(self.rounds):
        #         print(f"\n=== Task Embedding Update Round {i+1}/{self.rounds} ===")
        #         self.task_embedder, log_dict = self.task_embedder.update(
        #             accumulated_trajectory,
        #         )
        # self.save_task_embedder()


        # ====== Second Stage，Learn 15 workers =======
        
        for i in range(self.rounds):
            print(f"\n=== MT25 Distillation Update Round {i+1} ===")
            start = time.time()
            if isinstance(self.central_algorithm_config.policy_config, ContextTransformerConfig):
                self.central_model, log_dict = self.central_model.CTupdate(
                    accumulated_dataset, # distillation_dataset,
                    learning_rate=self.central_algorithm_config.learning_rate,
                    batch_size=self.distill_batch_size,
                )
            elif isinstance(self.central_algorithm_config.policy_config, DecisionTransformerConfig):
                self.central_model, log_dict = self.central_model.DTupdate(
                    accumulated_dataset, # distillation_dataset,
                    learning_rate=self.central_algorithm_config.learning_rate,
                    batch_size=self.distill_batch_size,
                )
            else:
                ewc_to_pass = locals().get("ewc_params", None)
                self.central_model, log_dict = self.central_model.Sequpdate(
                        accumulated_dataset, # distillation_dataset,
                        learning_rate=self.central_algorithm_config.learning_rate,
                        batch_size=self.distill_batch_size,
                        old_params=old_params,
                        old_apply_fn=old_apply_fn,
                        gating_buffer=gating_buffer
                    )
            self.test("MT10", 10)
            mean_success_per_task = self.test("MT25", 10)
        
            # Saving    
            current_avg_score = np.mean(list(mean_success_per_task.values()))
            if current_avg_score > best_mt10_score:
                best_mt10_score = current_avg_score
                self._save_params(f"{safe_time}_best_mt25_ckpt")

            print(f"\nUpdate finish using {time.time() - start}s.")
            print()

            # print("\n=== Loading Best MT25 Model===")
            # self._load_params(f"{safe_time}_best_mt25_ckpt")
            # self.test("MT25",10)

   

            print(f"\nUpdate finish using {time.time() - start}s.")



        print("\n=== Loading Best MT25 Model===")
        self._load_params(f"{safe_time}_best_mt25_ckpt")
        self.test("MT25",10)

        # 最后评估一次 MT10 来测试留存率
        env_config = MetaworldConfig(env_id="MT10", terminate_on_success=False, use_one_hot=self.env.use_one_hot)

        env_mt10 = env_config.spawn(seed=self.seed + 42)
        self.central_model.evaluate(env_mt10, env_config, f"test_MT10_after_distill", num_episodes = 20)
        env_mt10.close()



        # 最后评估一次 MT25 来测试整体性能
        env_config = MetaworldConfig(env_id="MT25", terminate_on_success=False, use_one_hot=self.env.use_one_hot)
        env_mt25 = env_config.spawn(seed=self.seed + 42)
        self.central_model.evaluate(env_mt25, env_config, f"test_MT25_after_distill", num_episodes = 20)
        env_mt25.close()

        local_time = time.localtime()
        formatted_end_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(f"\033[0;32mProgram started at: {formatted_time}, ended at: {formatted_end_time}\033[0m")
        
    def test(self, env_id: str = "MT25", num_episodes: int = 10):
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
    

@dataclass
class TrajectorySelector:

    @staticmethod
    def select_representative_trajectories(
        trajectories: List[dict], 
        num_to_select: int,
        reference_states: jnp.array = None,
        selection_strategy: str = "topk_score"
    ) -> List[dict]:
        """
        选择代表性轨迹
        """
        if len(trajectories) <= num_to_select:
            print(f"\033[0;33mNotice: Provided trajectories {len(trajectories)} is less than {num_to_select}. Returning all.\033[0m")
            return trajectories

        if selection_strategy == "topk_score":
            return TrajectorySelector._topk_score(trajectories, num_to_select)
        else:
            return TrajectorySelector._topk_score(trajectories, num_to_select)


    @staticmethod
    def _topk_score(
        trajectories: List[dict], 
        top_k: int
    ) -> List[dict]:
        """
        根据轨迹得分选择前K个轨迹
        """
        scored_trajectories = []

        @jax.jit
        def _high_reward_score(traj: dict):
            return jnp.sum(traj['rewards']) / len(traj['rewards'])

        @jax.jit
        def _diversity_score(traj: dict):
            obs = traj['observations']
            if len(obs) < 2:
                return 0.0
            
            state_changes = jnp.diff(obs, axis=0)
            state_variance = jnp.var(state_changes, axis=0)
            avg_variance = jnp.mean(state_variance)

            return jnp.tanh(avg_variance * 10)  # Scale factor to adjust sensitivity

        @jax.jit
        def _learn_value_score(traj: dict):
            avg_std = jnp.mean(traj['action_stds'])
            learning_value = 1.0 - jnp.tanh(avg_std * 5)  # Scale factor to adjust sensitivity
            return learning_value


        for traj in trajectories:
            assert 'rewards' in traj, "Trajectory must contain 'rewards' key"
            assert 'action_stds' in traj, "Trajectory must contain 'action_stds' key"

            score = 1.0 * _high_reward_score(traj) # + 0.3 * _diversity_score(traj)
            scored_trajectories.append((score, traj))

        # 按评分降序排序
        scored_trajectories.sort(key=lambda x: x[0], reverse=True)
        return [traj for _, traj in scored_trajectories[:top_k]]
