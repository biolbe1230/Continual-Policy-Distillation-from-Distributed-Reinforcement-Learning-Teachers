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
from typing import List, Optional, Tuple
from typing_extensions import Self
from queue import PriorityQueue
from collections import defaultdict
from metaworld.policies import ENV_POLICY_MAP
from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import CPDConfig, TEConfig,TE
from gymnasium.vector.vector_env import AutoresetMode
from metaworld_algorithms.config.rl import (
    AlgorithmConfig,
)
from metaworld_algorithms.config.networks import SeqTransformerPolicyConfig
from metaworld_algorithms.types import CheckpointMetadata, GymVectorEnv, METAWORLD_ENV_NAMES
from metaworld_algorithms.rl.algorithms import (
    get_algorithm_for_config, 
    Algorithm, 
    CPD, CPDConfig,
    WorkerPPO, WorkerPPOConfig,
)
from metaworld_algorithms.types import ENCODERS,ENVLIST
from .distribute_run import Worker, WorkerStatus

@dataclass
class Run:
    run_name: str
    seed: int
    data_dir: pathlib.Path
    teacher_dir: pathlib.Path

    env: EnvConfig
    test_worker_config : AlgorithmConfig
    task_embedding_config: TEConfig
    teacher_configs: dict[str, AlgorithmConfig] | None = None

    load_pretrained: bool = False
    load_task_embedder: bool = False
    load_te_path: Optional[pathlib.Path] = None

    num_steps: int = 16384         # 每个worker收集的数据量
    rounds: int = 8

    def __post_init__(self) -> None:
        self._timestamp = str(int(time.time()))
        self._wandb_enabled = False
        get_algorithm_for_config(self.test_worker_config)
        if self.teacher_configs is not None:
            for teacher_config in self.teacher_configs.values():
                get_algorithm_for_config(teacher_config)

    def _get_data_dir(self) -> pathlib.Path:
        return self.data_dir.absolute() / self.run_name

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
    
    def _init_task_embedder(self) -> TE:
        task_embedder = TE(self.task_embedding_config,self.task_embedding_config.policy_config,seed=self.seed)

        if self.load_task_embedder:
            print(f"\033[33mAttempting to load pretrained Task Embedder parameters...\033[0m")
            assert self.load_te_path is not None, "load_te_path must be provided!"
            try:
                checkpointer = PyTreeCheckpointer()
                load_path = self._get_data_dir() / self.load_te_path
                loaded_params = checkpointer.restore(load_path)
                task_embedder.params = loaded_params
                new_opt_state = task_embedder.tx.init(loaded_params)
                task_embedder.opt_state = new_opt_state

                print(f"\033[32mSuccessfully loaded Task Embedder parameters from {load_path}\033[0m")
            except Exception as e:
                print(f"\033[31mError loading Task Embedder: {e}. Using newly initialized parameters instead.\033[0m")
        else:
            print("\033[32mInitialized new Task Embedder parameters.\033[0m")
            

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
            worker_params = checkpointer.restore(
                self._get_teacher_checkpoint_path(task_name, worker_id)
            )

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
        all_trajectories = []
        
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
                
            steps = self.num_steps

            # 2. Collect distillation data from this worker
            onehot_vec = self.onehot_encoder.encode(env_name) if self.env.use_one_hot else None
            start = time.time()

            teacher_config = self._get_teacher_config(env_name)
            if getattr(teacher_config, "use_expert_policy", False) and env_name in ENV_POLICY_MAP:
                print(f"Collecting {steps} steps of distillation data from worker {worker_id} using expert policy...")
                distillation_dataset, _ = worker.algorithm._collect_expert_data(
                    worker_env, num_steps=steps, worker_id=worker.worker_id, env_name = env_name
                )
            else:
                print(f"Collecting {steps} steps of distillation data from worker {worker_id} using teacher policy...")
                distillation_dataset, updated_algorithm = self._collect_distillation_data(
                    worker.algorithm,
                    worker_env,
                    num_steps=steps,
                    worker_id=worker.worker_id,
                    onehot_vec=onehot_vec,
                )
                worker.algorithm = updated_algorithm
            
            end = time.time()
            print(f"Collect finish using {end - start}s. Start update...")

            # 3. split to trajectories
            trajectories = self.split_into_trajectories(distillation_dataset)

            for traj in trajectories:
                traj["task_id"] = worker.worker_id

            all_trajectories.extend(trajectories)

            # 4. clean up
            worker_env.close()

        return all_trajectories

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
            print(f"\033[36m[Info] 待保存参数的总大小: {total_mb:.2f} MB (约 {total_gb:.4f} GB)\033[0m")

            # 只保存核心的模型参数 (PyTree)
            checkpoint_path = self._get_data_dir() / "task_embed"
            if os.path.exists(checkpoint_path):
                print(f"\033[33mWarning: 路径 {checkpoint_path} 已存在，将执行覆盖。\033[0m")
                # 递归删除已存在的目录
                shutil.rmtree(checkpoint_path)

            checkpointer.save(checkpoint_path, params_to_save)


            print(f"\033[32mSuccessfully saved Task Embedder parameters to {checkpoint_path}\033[0m")
        except Exception as e:
            print(f"\033[31mError saving Task Embedder: {e}\033[0m")


    def start(self):
        # ==================================================
        # Device Check
        # ==================================================
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError(f"No accelerator found. Devices: {jax.devices()}")

        random.seed(self.seed)
        np.random.seed(self.seed)

        print(f"{'='*20} Task Embedder Pretraining {'='*20}")

        # ==================================================
        # Init Task Embedder
        # ==================================================
        print("[1/5] Initializing Task Embedder...")

        self.task_embedder = self._init_task_embedder()

        # ==================================================
        # Prepare Environment List
        # ==================================================
        sample_env_names = ENVLIST[self.env.env_id]

        print(f"[2/5] Found {len(sample_env_names)} tasks from {self.env.env_id}")

        self.onehot_encoder = ENCODERS[self.env.env_id]

        # ==================================================
        # Load Teachers
        # ==================================================
        print("[3/5] Loading Teacher Policies...")

        self.workers = self._init_workers(sample_env_names)

        print(f"Loaded {len(self.workers)} teachers.")

        # ==================================================
        # Collect Trajectories
        # ==================================================
        print("[4/5] Collecting Teacher Trajectories...")

        accumulated_trajectory = self._collect_workers_data(self.workers, sample_env_names)

        print(f"Collected {len(accumulated_trajectory)} trajectories.")

        # ==================================================
        # Train Task Embedder
        # ==================================================
        print("[5/5] Training Task Embedder...\n")

        for epoch in range(self.rounds):

            start_time = time.time()

            self.task_embedder, log_dict = (
                self.task_embedder.update(accumulated_trajectory)
            )

            elapsed = time.time() - start_time

            print(f"[Epoch {epoch+1}/{self.rounds}] time={elapsed:.2f}s loss={log_dict.get('loss', 0):.4f}")

            if wandb.run is not None:
                wandb.log(
                    {
                        "task_embedder/loss":
                            log_dict.get("loss", 0),
                        "task_embedder/epoch":
                            epoch,
                    },
                    step=epoch
                )

        # ==================================================
        # Save Checkpoint
        # ==================================================
        print("Saving Task Embedder...")
        self.save_task_embedder()
        print(f"{'='*20} Task Embedder Training Finished {'='*20}")

        if self._wandb_enabled:
            wandb.finish()

    def test(self, use_umap: bool = False):
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm

        print("Loading Task Embedder...")
        self.task_embedder = self._init_task_embedder()

        sample_env_names = ENVLIST[self.env.env_id]
        self.workers = self._init_workers(sample_env_names)

        all_embeddings = []
        all_task_ids = []
        all_task_names = []
        
        # 1. get embedding from tasks
        for worker_idx, worker in enumerate(self.workers[:25]):
            env_name = worker.task_id
            env_config = MetaworldConfig(
                env_id="MT1",
                env_name=env_name,
                terminate_on_success=False,
            )
            env = env_config.spawn(seed=self.seed)

            teacher_config = self._get_teacher_config(env_name)
            if getattr(teacher_config, "use_expert_policy", False) and env_name in ENV_POLICY_MAP:
                dataset, _ = worker.algorithm._collect_expert_data(
                    env, num_steps=self.num_steps, env_name = env_name, worker_id=worker.worker_id
                )
            else:
                dataset, updated_algorithm = self._collect_distillation_data(
                    worker.algorithm,
                    env,
                    num_steps=self.num_steps,
                    worker_id=worker.worker_id,
                )
                worker.algorithm = updated_algorithm
            trajectories = self.split_into_trajectories(dataset)
            # trajectories = trajectories[:20]

            for traj in trajectories:
                emb = self.task_embedder.get_embedding(traj)
                all_embeddings.append(np.asarray(emb).squeeze())
                all_task_ids.append(worker_idx)
                all_task_names.append(env_name)

            env.close()

        embeddings = np.stack(all_embeddings)

        # 2. dimensionality reduction
        if use_umap:
            raise NotImplementedError("UMAP visualization is not implemented yet.")
            # import umap

            # reducer = umap.UMAP(
            #     n_components=2,
            #     n_neighbors=10,
            #     min_dist=0.1,
            #     metric="euclidean",
            #     random_state=self.seed,
            # )

            # embedding_2d = reducer.fit_transform(embeddings)
            # save_name = "task_embedding_umap.png"

        else:
            from sklearn.manifold import TSNE
            reducer = TSNE(
                n_components=2,
                perplexity=min(30, len(embeddings) - 1),
                init="pca",
                learning_rate="auto",
                random_state=self.seed,
            )
            embedding_2d = reducer.fit_transform(embeddings)
            save_name = "task_embedding_tsne.png"

        # 3. visualization
        num_tasks = len(set(all_task_ids))
        cmap = cm.get_cmap("tab20", num_tasks)
        plt.figure(figsize=(12, 10))

        for task_id in sorted(set(all_task_ids)):
            idx = np.array(all_task_ids) == task_id
            plt.scatter(
                embedding_2d[idx, 0],
                embedding_2d[idx, 1],
                s=60,
                alpha=0.8,
                color=cmap(task_id),
                label=all_task_names[np.where(idx)[0][0]],
            )
        plt.title(
            f"Task Embedding Visualization ({'UMAP' if use_umap else 'TSNE'})",
            fontsize=16,
        )

        plt.xlabel("Dimension 1")
        plt.ylabel("Dimension 2")
        plt.legend(
            bbox_to_anchor=(1.02, 1.0),
            loc="upper left",
            fontsize=8,
        )

        plt.tight_layout()
        save_path = self._get_data_dir() / save_name
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved visualization to {save_path}")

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
