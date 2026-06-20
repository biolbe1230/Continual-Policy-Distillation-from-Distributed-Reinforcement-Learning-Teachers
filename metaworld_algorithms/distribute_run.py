import pathlib
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple
import enum
import threading
import queue

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import wandb
import optax
from jaxtyping import Array
import shutil  # 导入 shutil 库

from metaworld_algorithms.checkpoint import (
    Checkpoint,
    get_checkpoint_restore_args,
    get_last_agent_checkpoint_save_args,
    get_metadata_only_restore_args,
    load_env_checkpoints,
)
from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.config.rl import (
    AlgorithmConfig,
    TrainingConfig,
)
from metaworld_algorithms.types import CheckpointMetadata, GymVectorEnv, METAWORLD_ENV_NAMES
from metaworld_algorithms.rl.algorithms import (
    get_algorithm_for_config, 
    Algorithm, 
    CPD,
    PPO,
    WorkerPPO,
)
from metaworld_algorithms.types import ENCODERS,ENVLIST

class WorkerStatus(enum.Enum):
    IDLE = 0
    TRAINING = 1
    READY_FOR_UPDATE = 2
    COMPLETED = 3


@dataclass
class Worker:
    """Worker 类，负责特定任务的训练"""
    worker_id: int
    algorithm: Algorithm
    env_config: EnvConfig
    task_id: str
    status: WorkerStatus = WorkerStatus.IDLE
    performance_score: float = 0.0
    last_update_time: float = time.time()
    wandb_run: wandb.sdk.wandb_run.Run | None = None


@dataclass
class DistributeRun:
    """
    class for distributing a run across multiple processes.
    """
    run_name: str
    seed: int
    data_dir: pathlib.Path

    # 主模型 & worker 超参数
    envs: List[EnvConfig] | None    # FIXME: 配置不同的环境任务?
    env: EnvConfig
    central_algorithm_config: AlgorithmConfig
    test_worker_config : AlgorithmConfig
    worker_algorithm_config: AlgorithmConfig
    worker_training_config: TrainingConfig
    worker_lock = threading.Lock()

    # 主模型参数更新队列
    update_queue: queue.PriorityQueue = queue.PriorityQueue()

    # 检查点超参数
    checkpoint: bool = True
    max_checkpoints_to_keep: int = 5
    best_checkpoint_metric: str = "mean_success_rate"
    resume: bool = False

    # 主模型 wandb-log
    use_sync_wandb: bool = True  # 是否启用同步日志，默认启用

    # 主模型保存
    load_pretrained: bool = False
    load_cm_path: Optional[pathlib.Path] = None
    save_trained: bool = True
    save_cm_path: Optional[pathlib.Path] = None
    
    # 添加 replay buffer 相关参数
    distill_buffer = {
        'observations': [],
        'action_means': [],
        'action_stds': []
    }
    buffer_max_size = 100000  # 设置 buffer 的最大容量
    distill_batch_size = 256  # 每次蒸馏的批次大小
    distill_num_epochs = 64   # 蒸馏的 epoch 数
    central_model_lock = threading.Lock()  # 用于保护中心模型的更新

    def __post_init__(self) -> None:
        self._wandb_enabled = False
        self._wandb_run_id: str | None = None
        self._timestamp = str(int(time.time()))
        self._wandb_worker_logs = queue.Queue()
        self._cm_wandb_logs = queue.PriorityQueue()

    def _get_data_dir(self) -> pathlib.Path:
        return f"/tmp/metaworld/{self.run_name}_{self.seed}"

    def _get_latest_checkpoint_metadata(self) -> CheckpointMetadata | None:
        checkpoint_manager = ocp.CheckpointManager(
            pathlib.Path(self._get_data_dir() / "checkpoints").absolute(),
            item_names=("metadata",),
            options=ocp.CheckpointManagerOptions(
                max_to_keep=self.max_checkpoints_to_keep,
                create=True,
                best_fn=lambda x: x[self.best_checkpoint_metric],
            ),
        )
        if checkpoint_manager.latest_step() is not None:
            ckpt: Checkpoint = checkpoint_manager.restore(  # pyright: ignore [reportAssignmentType]
                checkpoint_manager.latest_step(),
                args=get_metadata_only_restore_args(),
            )
            return ckpt["metadata"]
        else:
            return None

    def enable_wandb(self, project: str, entity: str, **wandb_kwargs) -> None:
        self._wandb_enabled = True
        self._wandb_project = project
        self._wandb_entity = entity


    def _initialize_central_model(self) -> Algorithm:
        """初始化中心模型"""
        algorithm_cls = get_algorithm_for_config(self.central_algorithm_config)
        central_model = algorithm_cls.initialize(
            self.central_algorithm_config, self.env, seed=self.seed
        )
        if self.load_pretrained:
            if self.load_cm_path is None:
                raise ValueError("load_cm_path must be provided when load_pretrained is True.")
            load_path = (self._get_data_dir() / self.load_cm_path).absolute()
            if not load_path.exists():
                raise ValueError(f"load path {load_path} does not exist.")
            from orbax.checkpoint import PyTreeCheckpointer
            checkpointer = PyTreeCheckpointer()
            pretrained_params = checkpointer.restore(load_path)
            central_model = central_model.replace(
                policy=central_model.policy.replace(params=pretrained_params)
            )
            print(f"\033[0;42;37mLoaded pretrained central model from {load_path}\033[0m")

        return central_model

    def _initialize_single_worker(self, worker_id: int, task_id: str, env_name: str) -> Worker:
        """
        初始化单个 worker
        """
        algorithm_cls = get_algorithm_for_config(self.worker_algorithm_config)

        env_config = MetaworldConfig(
            env_id="MT1",
            env_name=env_name,
            terminate_on_success=False,
        )

        worker_algorithm = algorithm_cls.initialize(
            self.worker_algorithm_config, env_config, seed=self.seed + worker_id
        )
        print(f"\033[92m[Worker Init]: task {task_id}, env {env_name}\033[0m")

        return Worker(
            worker_id=worker_id,
            algorithm=worker_algorithm,
            env_config=env_config,
            task_id=task_id,
            status=WorkerStatus.IDLE,
        )

    def _discover_tasks(self) -> int:
        self.onehot_encoder = ENCODERS[self.env.env_id]
        if self.env is None:
            raise ValueError("Env list is None, cannot discover tasks.")
        if hasattr(self.env, 'env_id'):
            if self.env.env_id.startswith("MT"):
                # 提取 "MT" 后面的部分
                number_part = self.env.env_id[2:]
                
                # 检查是否为数字
                if number_part.isdigit():
                    num_tasks = int(number_part)
                    
                    # 检查是否小于等于 50
                    if num_tasks <= 50:
                        print(f"Discovered {num_tasks} tasks.")
                        return num_tasks
                    else:
                        raise ValueError(f"Number of tasks ({num_tasks}) exceeds maximum allowed (50)")
                else:
                    raise ValueError(f"Invalid env_id format: {self.env.env_id}, should be MT<number>")
            else:
                return 1
        else:
            raise ValueError("Env does not have env_id attribute.")
    
    def wandb_log_loop(self) -> None:
        """
        Wandb 日志记录循环
        """
        while True:
            try:
                wandb_worker_log = self._wandb_worker_logs.get(timeout=1.0)
                if wandb_worker_log == ():
                    print(f"\033[1;33m[Wandb log] Received stop signal, exiting log loop.\033[0m")
                    break

                worker_id, task_id, env_name, start_timestamp, end_timestamp, log_infos = wandb_worker_log
                run_name = f"{self.run_name}_worker_{worker_id}"
                run_id = f"{start_timestamp}_{run_name}"

                wandb.init(
                    dir=str(self._get_data_dir()),
                    project=self._wandb_project,
                    entity=self._wandb_entity,
                    config={
                        "worker_id": worker_id,
                        "task_id": task_id,
                        "env_name": env_name,
                        "start": start_timestamp,
                        "end": end_timestamp
                    },
                    name=run_name,
                    id=run_id,
                    group=self.run_name,
                    settings=wandb.Settings(start_method="thread")
                )
                print(f"\033[1;35m[Wandb log] Logging data for worker {worker_id}, env {env_name}, total infos: {len(log_infos)}\033[0m")

                for log, step in log_infos:
                    try:
                        wandb.log(log, step=step)
                    except Exception as e:
                        print(f"\033[1;31m[Wandb log] Exception: {e}\033[0m")
                        print(f"In step {step}", type(log), len(log))
                        break
                wandb.finish()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"\033[1;31m[Wandb log] Exception: {e}\033[0m")
                if wandb.run is not None:
                    wandb.finish()
                    print(f"\033[1;31mForce stop a wandb run!!\033[0m")


    def central_model_update_loop(self) -> None:
        """
        中心模型更新循环
        """
        return

    def worker_training_loop(
            self, 
            worker: Worker, 
            kickstart_data: dict[str, Array],
            worker_envs: GymVectorEnv,
            episode_return: float,
            onehot_vec: Optional[np.ndarray] = None,
            checkpoint_manager: Optional[ocp.CheckpointManager] = None,
            checkpoint_metadata: Optional[CheckpointMetadata] = None,
            test: bool = False
        ) -> None:
        """
        这里需要实现完整的worker训练流程
        """
        # Wandb logging disabled

        start_training_time = self._timestamp

        assert isinstance(worker.algorithm, WorkerPPO)  # worker 目前只支持 PPO
        algorithm = worker.algorithm
        agent = algorithm
        final_return = 0.0  # 初始化 final_return
        worker.status = WorkerStatus.TRAINING
        try:
            # train worker: return type Algorithm
            agent, final_return = algorithm.train(
                config=self.worker_training_config,
                envs=worker_envs,
                env_config=worker.env_config,
                run_timestamp=self._timestamp,
                seed=self.seed + worker.worker_id,
                track=False, # Force track=False
                checkpoint_manager=checkpoint_manager,
                checkpoint_metadata=checkpoint_metadata,
                worker_id=worker.worker_id,
                kickstart_data=kickstart_data,
                onehot_vec=onehot_vec,
                return_final_return=True,
            )
        except Exception as e:
            print(f"Worker {worker.worker_id} encountered an error: {e}")
            import traceback
            traceback.print_exc()
            worker_envs.close()

            # 标记worker为完成状态
            worker.status = WorkerStatus.COMPLETED
            worker.performance_score = -1.0  # 错误标记
            
        # Loop for wandb removed
        
        # 计算knowledge_gain（暂时用随机数代替，后续需要实现具体计算逻辑）
        # XXX: 可以用kickstart的数据进行对比
        knowledge_gain = final_return - episode_return 
        print(f"Worker {worker.worker_id} - final_return: {final_return}, episode_return: {episode_return}")
        print(f"Worker {worker.worker_id} - Final Success Rate: {final_return}") # Assuming final_return is related to success rate
        
        def save_worker(worker:Worker, path: pathlib.Path):
            path = path.absolute()
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
            save_args = agent.policy.params
            from orbax.checkpoint import PyTreeCheckpointer
            checkpointer = PyTreeCheckpointer()
            checkpointer.save(path, save_args)
            print(f"\033[0;42;37mSaved worker {worker.worker_id} model to {path}\033[0m")

        if self.save_trained:
            # save_worker(worker, self._get_data_dir() / f"worker_{worker.worker_id}")
            save_worker(worker, pathlib.Path(f"/tmp/metaworld_data/ppo50_new/worker_{worker.worker_id}"))

        print(f"\033[1;94mWorker {worker.worker_id} completed training with performance {final_return}\033[0m")

    def add_to_distill_buffer(self, data: dict):
        """将蒸馏数据添加到 replay buffer"""
        with self.central_model_lock:
            for key in ['observations', 'action_means', 'action_stds']:
                # 将新数据添加到列表
                self.distill_buffer[key].append(data[key])
            
            # 检查 buffer 大小，如果超过最大容量，则删除最旧的数据
            total_size = sum(len(arr) for arr in self.distill_buffer['observations'])
            if total_size > self.buffer_max_size:
                # 计算需要删除的数据量
                to_remove = total_size - self.buffer_max_size
                # 从每个列表中删除最旧的数据
                for key in self.distill_buffer:
                    self.distill_buffer[key] = self.distill_buffer[key][to_remove:]

    def _save_central_model(self, save_path: pathlib.Path):
        """保存中心模型到指定路径"""
        if self.save_trained:
            from orbax.checkpoint import PyTreeCheckpointer
            save_path = save_path.absolute()
            if save_path.exists() and save_path.is_dir():
                print(f"Path {save_path} exists. Removing it before saving.")
                shutil.rmtree(save_path)

            save_path.parent.mkdir(parents=True, exist_ok=True)
            checkpointer = PyTreeCheckpointer()
            params = self.central_model.policy.params
            checkpointer.save(save_path, params)
            print(f"\033[0;42;37mSaved central model to {save_path}\033[0m")
        else:
            print(f"\033[0;43;30mNot saving central model as save_trained is False.\033[0m")


    def start(self) -> None:
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError(
                "No accelerator found, aborting. Devices: %s" % jax.devices()
            )
        
        random.seed(self.seed)
        np.random.seed(self.seed)

        # 1. 初始化配置中心模型 (Disabled)
        # self.central_model = self._initialize_central_model()
        # assert isinstance(self.central_model, CPD)   # 目前只支持CPD算法，否则无法调用 kickstart

        checkpoint_manager = None
        checkpoint_metadata = None
        envs_checkpoint = None

        # 2. 初始化环境。(Disabled CM thread)
        # update_thread = threading.Thread(target=self.central_model_update_loop)
        # update_thread.daemon = True
        # update_thread.start()

        # 3. 存档点 (Disabled if depends on central model)
        # if self.checkpoint:
        #     ...
        wandb.init(
            # dir=str(self._get_data_dir()),
            project=self._wandb_project,
            entity=self._wandb_entity,
            name=f"Test_{self.seed}",
            config={
                "run_name": self.run_name,
                "seed": self.seed,
                "env": self.env.env_id,
                "train": self.central_algorithm_config
            }
        )

        print("Starting Parallel PPO Training...")

        # try:
        num_tasks = self._discover_tasks()
        # 采样任务
        random.seed(self.seed)
        sample_env_names = ENVLIST[self.env.env_id]

        worker_threads = []                 # FIXME: unknown usage

        max_concurrent_workers = 25  # 限制并发 worker 数量以防 OOM / SegFault
        semaphore = threading.Semaphore(max_concurrent_workers)

        def run_worker_task(i, task_id, env_name):
            with semaphore:
                # print(f"Worker thread for Task {i} ({env_name}) acquired semaphore.")
                try:
                    worker = self._initialize_single_worker(i, task_id, env_name)
                    # Force use one-hot encoding if available
                    onehot_vec = self.onehot_encoder.encode(env_name)
                    print(f"Starting Task {i}: {env_name}, OneHot shape: {onehot_vec.shape}")
                    # 目前不考虑任务分配，只为每个新任务启动一个worker
                    worker_env = worker.env_config.spawn(seed=self.seed + i)

                    # print(f"DEBUG: VectorEnv type is: {type(worker_env)}")
                    # 获取 kickstart_data 和采样的平均回报
                    kickstart_data = None
                    episode_return = 0.0

                    self.worker_training_loop(
                        worker, kickstart_data, worker_env, episode_return, onehot_vec
                    )
                except Exception as e:
                    print(f"Error in task {i} ({env_name}): {e}")
                    import traceback
                    traceback.print_exc()
                finally:
                    # 确保环境被关闭 release memory
                    if 'worker_env' in locals():
                        try:
                            # print(f"Closing env for Task {i}")
                            worker_env.close()  # pyright: ignore
                        except:
                            pass

        for i in range(24, num_tasks):  # FIXME: 改成固定参数测试
            task_id = f"task_{i}"
            env_name = sample_env_names[i % len(sample_env_names)]
            
            thread = threading.Thread(
                target=run_worker_task,
                args=(i, task_id, env_name)
            )
            thread.daemon = True
            thread.start()
            
            worker_threads.append(thread)
            
        print("All workers launched in parallel. Waiting for completion...")
        for thread in worker_threads:
            thread.join()
        print("All workers completed.")
