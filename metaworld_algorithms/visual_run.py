"""
This script is used for testing distillation.
If you save workers' params, then you can use this to directly distill a central model.
"""
import sys
import os

import jax
os.environ["MUJOCO_GL"] = "egl"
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
from gymnasium.wrappers import RecordVideo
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
    
    def __post_init__(self) -> None:
        self._timestamp = str(int(time.time()))
        # assert isinstance(self.central_algorithm_config, DTKWConfig) # only support DTKW
        assert isinstance(self.test_worker_config, WorkerPPOConfig) # only support WorkerPPO

    def _get_data_dir(self) -> pathlib.Path:
        return self.data_dir.absolute() / f"{self.run_name}_42"
    def _get_local_dir(self) -> pathlib.Path:
        return pathlib.Path("/tmp/metaworld_algorithms_data") / f"{self.run_name}_42"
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
            worker_params = checkpointer.restore(self._get_data_dir() / f"worker_{worker_id}")  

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
        video_folder = f"/tmp/metaworld_videos/{self.env.env_id}/test_{self.seed}_{int(time.time())}"
        for worker in self.workers:
            env_name = worker.task_id
            test_env_config = MetaworldConfig(
                env_id="MT1",
                env_name=env_name,
                terminate_on_success=False,
            )
            camera_name = "topview"  # one of: ['corner', 'corner2', 'corner3', 'corner4', 'topview', 'behindGripper', 'gripperPOV']
            try:
                test_env = test_env_config.spawn(seed=self.seed + worker.worker_id,
                                                render_mode="rgb_array",
                                                vector_strategy="sync",
                                                camera_name=camera_name)
            except Exception as e:
                print(f"[Worker {worker.worker_id}] spawn env failed: {e}")
                continue

            # 如果是 vector env（通常有 .envs 列表），则逐个子环境包装 RecordVideo
            try:
                if hasattr(test_env, "envs") and isinstance(test_env.envs, list):
                    # 为每个子环境设置 name_prefix（避免重复）
                    try:
                        task_names = test_env.get_attr("task_name")
                    except Exception:
                        task_names = [env_name] * len(test_env.envs)

                    for i, sub_env in enumerate(test_env.envs):
                        safe_task_name = str(task_names[i]).replace(" ", "_").replace("/", "_")
                        try:
                            test_env.envs[i] = RecordVideo(
                                sub_env,
                                video_folder=video_folder,
                                episode_trigger=lambda ep, _i=i: ep < 5,  # 每个子环境前5个 ep 录制
                                disable_logger=True,
                                name_prefix=safe_task_name
                            )
                        except Exception as e:
                            print(f"[Worker {worker.worker_id}] failed to wrap sub_env {i} with RecordVideo: {e}")
                            # 若包装失败，继续但不会记录视频（可选：fallback 行为）
                else:
                    # 单环境情况：直接包装
                    safe_task_name = env_name.replace(" ", "_").replace("/", "_")
                    try:
                        wrapped = RecordVideo(
                            test_env,
                            video_folder=video_folder,
                            episode_trigger=lambda ep: ep < 5,
                            disable_logger=True,
                            name_prefix=safe_task_name
                        )
                        test_env = wrapped  # 用包装后的 env 替换
                    except Exception as e:
                        print(f"[Worker {worker.worker_id}] failed to wrap single env with RecordVideo: {e}")
                        # 如果需要，仍可继续但不会保存视频

                # 评估（evaluate 通常能接受 vector env）
                mean_success_rate, mean_returns, _ = test_env_config.evaluate(test_env, worker.algorithm, num_episodes=5)
                print(f"Worker {worker.worker_id} ({env_name}) - Success Rate: {mean_success_rate:.4f}")

            except Exception as e:
                print(f"[Worker {worker.worker_id}] evaluation failed: {e}")
            finally:
                try:
                    test_env.close()
                except Exception:
                    pass

        print(f"Videos (if any) saved to {video_folder}")
        print(f"Videos saved to {video_folder}")
        return



        # Separate workers into MT10 and non-MT10 groups
        mt10_env_names = set(ENVLIST["MT10"])
        mt10_workers = [w for w in self.workers if w.task_id in mt10_env_names]
        other_workers = [w for w in self.workers if w.task_id not in mt10_env_names]
        print(f"\033[1;32mSeparated workers: {len(mt10_workers)} MT10 workers and {len(other_workers)} other workers.\033[0m")

        

        ###########################
        #  First Distill process  #
        ###########################

        self.task_embed = [
        jnp.zeros((self.task_embedding_config.policy_config.embedding_dim,))
        for _ in range(len(self.workers))
        ]

        # accumulated_dataset, demo_data, accumulated_trajectory, ewc_dataset = self._collect_workers_data(
        #     self.workers, sample_env_names
        # )

        self._task_embed_dir = pathlib.Path("/tmp/task_embeds")
        self._task_embed_dir.mkdir(parents=True, exist_ok=True)
        self._task_embed_path = self._task_embed_dir / f"{self.run_name}_seed{self.seed}.npy"

        if self._task_embed_path.exists():
            loaded = np.load(self._task_embed_path)
            if loaded.shape[0] != len(self.workers):
                print("\033[1;33m[TaskEmbed] Saved embeddings count mismatch, reinitializing.\033[0m")
                loaded = None
            self.task_embed = [jnp.asarray(vec) for vec in loaded]
            print("\033[1;32m[TaskEmbed] Loaded existing embeddings.\033[0m")
        else:
            loaded = None

        if loaded is None:
            self.task_embed = [
            jnp.zeros((self.task_embedding_config.policy_config.embedding_dim,))
            for _ in range(len(self.workers))
            ]

        class _TaskEmbedStore(list):
            def __init__(self, initial, path):
                super().__init__(initial)
                self._path = path
                self._persist()

            def _persist(self):
                np.save(self._path, np.stack([np.asarray(v) for v in self], axis=0))

            def __setitem__(self, index, value):
                super().__setitem__(index, value)
                self._persist()


        # self.task_embed = _TaskEmbedStore(self.task_embed, self._task_embed_path)
        # print(f"\033[1;34m[TaskEmbed] Persisting embeddings at {self._task_embed_path}\033[0m")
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


        self.central_model = self.central_model.replace(task_embed=self.task_embed[:25])


        # for i in range(self.rounds):
        #     print(f"\n=== MT25 Distillation Update Round {i+1} ===")
            
        #     start = time.time()
        #     if isinstance(self.central_algorithm_config.policy_config, ContextTransformerConfig):
        #         self.central_model, log_dict = self.central_model.CTupdate(
        #             accumulated_dataset, # distillation_dataset,
        #             learning_rate=self.central_algorithm_config.learning_rate,
        #             batch_size=self.distill_batch_size,
        #         )
        #     elif isinstance(self.central_algorithm_config.policy_config, DecisionTransformerConfig):
        #         self.central_model, log_dict = self.central_model.DTupdate(
        #             accumulated_dataset, # distillation_dataset,
        #             learning_rate=self.central_algorithm_config.learning_rate,
        #             batch_size=self.distill_batch_size,
        #         )
        #     else:
        #         self.central_model, log_dict = self.central_model.Sequpdate(
        #             accumulated_dataset,  # distillation_dataset,
        #             learning_rate=self.central_algorithm_config.learning_rate,
        #             batch_size=self.distill_batch_size,
        #         )


        mean_success_per_task = self.test("MT25", 1)
        
        # # Saving    
        # current_avg_score = np.mean(list(mean_success_per_task.values()))
        # if current_avg_score > best_mt10_score:
        #     best_mt10_score = current_avg_score
        #     self._save_params(f"{safe_time}_best_ckpt")

        # print(f"\nUpdate finish using {time.time() - start}s.")
        # print()

        # print("\n=== Loading Best MT10 Model for Stage 2 ===")
        # self._load_params(f"{safe_time}_best_ckpt")
        # self.test("MT25",10)

   



        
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

        import inspect
        print(f"MetaworldConfig file: {inspect.getfile(MetaworldConfig)}")
        
        # Should now accept camera_name
        camera_name = "topview"  # one of: ['corner', 'corner2', 'corner3', 'corner4', 'topview', 'behindGripper', 'gripperPOV']
        env_test = env_config.spawn(seed=self.seed + 42, render_mode="rgb_array", vector_strategy="sync", camera_name=camera_name)
        
        video_folder = f"/tmp/metaworld_videos/{env_id}/test_{self.seed}_{int(time.time())}"
        if hasattr(env_test, "envs"):
            try:
                task_names = env_test.get_attr("task_name")
            except Exception as e:
                print(f"Warning: Could not get task names: {e}")
                task_names = [f"env_{i}" for i in range(len(env_test.envs))]

            for i, sub_env in enumerate(env_test.envs):
                task_name = task_names[i]
                # Sanitize task name
                safe_task_name = task_name.replace(" ", "_").replace("/", "_")
                
                env_test.envs[i] = RecordVideo(
                    sub_env,
                    video_folder=video_folder,
                    episode_trigger=lambda x: x < num_episodes,
                    disable_logger=True,
                    name_prefix=safe_task_name
                )
        else:
            print("Warning: Could not wrap env for video recording (not a SyncVectorEnv?)")

        mean_success = self.central_model.evaluate(env_test, env_config, f"test_MT25_after_distill", num_episodes = num_episodes)
        env_test.close()
        print(f"Videos saved to {video_folder}")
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
