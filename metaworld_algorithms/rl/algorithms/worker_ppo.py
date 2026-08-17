import wandb
from collections import defaultdict
from dataclasses import dataclass
from typing import Literal
from typing_extensions import Self
from typing_extensions import override
import time
import chex
import distrax
import wandb
import gymnasium as gym
import wandb
import jax
import jax.numpy as jnp
import jax.flatten_util
import numpy as np
import numpy.typing as npt
from flax import struct
from flax.core import FrozenDict
from flax.training.train_state import TrainState
from jaxtyping import Array, Float, PRNGKeyArray, PyTree
import optax 
from gymnasium.vector.vector_env import AutoresetMode
from metaworld_algorithms.checkpoint import get_checkpoint_save_args
from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    ValueFunctionConfig,
)
from metaworld_algorithms.config.rl import AlgorithmConfig, KickstartConfig
from metaworld_algorithms.monitoring.utils import (
    Histogram,
    get_logs,
    prefix_dict,
    pytree_histogram,
)
from metaworld_algorithms.rl.algorithms.utils import to_minibatch_iterator
from metaworld_algorithms.rl.networks import ContinuousActionPolicy, ValueFunction
from metaworld_algorithms.types import (
    Action,
    AuxPolicyOutputs,
    LogDict,
    LogProb,
    Observation,
    Rollout,
    Value,
)

from .utils import LinearFeatureBaseline, compute_gae, explained_variance
from .base import OnPolicyAlgorithm
from collections import deque
from typing import Deque, Optional
try:
    from metaworld.policies import ENV_POLICY_MAP
except ImportError:
    ENV_POLICY_MAP = {}

import orbax.checkpoint as ocp

# 3. 您项目内部的自定义类型和配置
from metaworld_algorithms.types import (
    GymVectorEnv, 
    CheckpointMetadata, 
    ReplayBufferCheckpoint,
)
from metaworld_algorithms.config.rl import OnPolicyTrainingConfig
from metaworld_algorithms.config.envs import EnvConfig

@jax.jit
def _sample_action(
    policy: TrainState, observation: Observation, key: PRNGKeyArray
) -> tuple[Float[Array, "... action_dim"], PRNGKeyArray]:
    key, action_key = jax.random.split(key)
    dist: distrax.Distribution
    dist = policy.apply_fn(policy.params, observation)
    action = dist.sample(seed=action_key)
    return action, key


@jax.jit
def _get_value(value_function: TrainState, observation: Observation) -> Value:
    return value_function.apply_fn(value_function.params, observation)


@jax.jit
def _eval_action(
    policy: TrainState, observation: Observation
) -> Float[Array, "... action_dim"]:
    dist: distrax.Distribution
    dist = policy.apply_fn(policy.params, observation)
    return dist.mode()


@jax.jit
def _sample_action_dist_and_value(
    policy: TrainState,
    value_function: TrainState,
    observation: Observation,
    key: PRNGKeyArray,
) -> tuple[
    Action,
    LogProb,
    Action,
    Action,
    Value,
    PRNGKeyArray,
]:
    dist: distrax.Distribution
    key, action_key = jax.random.split(key)
    dist = policy.apply_fn(policy.params, observation)
    action, action_log_prob = dist.sample_and_log_prob(seed=action_key)
    value = value_function.apply_fn(value_function.params, observation)
    return action, action_log_prob, dist.mode(), dist.stddev(), value, key  # pyright: ignore[reportReturnType]


@jax.jit
def _sample_action_dist(
    policy: TrainState,
    observation: Observation,
    key: PRNGKeyArray,
) -> tuple[
    Action,
    LogProb,
    Action,
    Action,
    PRNGKeyArray,
]:
    dist: distrax.Distribution
    key, action_key = jax.random.split(key)
    dist = policy.apply_fn(policy.params, observation)
    action, action_log_prob = dist.sample_and_log_prob(seed=action_key)
    return action, action_log_prob, dist.mode(), dist.stddev(), key  # pyright: ignore[reportReturnType]


@dataclass(frozen=True)
class WorkerPPOConfig(AlgorithmConfig):
    policy_config: ContinuousActionPolicyConfig = ContinuousActionPolicyConfig()
    vf_config: ValueFunctionConfig | None = ValueFunctionConfig()
    clip_eps: float = 0.1
    baseline_type: Literal["linear", "mlp"] = "mlp"
    clip_vf_loss: bool = True
    entropy_coefficient: float = 0.01
    vf_coefficient: float = 0.001
    normalize_advantages: bool = True
    gae_lambda: float = 0.97
    num_gradient_steps: int = 32
    num_epochs: int = 16
    target_kl: float | None = None
    kickstart_config : KickstartConfig = KickstartConfig()
    # kickstart 相关参数
    use_kickstart: bool = False  # 是否使用kickstart
    use_sync_wandb: bool = True  # 是否使用同步 wandb 日志
    # env config
    use_expert_policy: bool = False


class WorkerPPO(OnPolicyAlgorithm[WorkerPPOConfig]):
    policy: TrainState
    value_function: TrainState | None
    key: PRNGKeyArray
    gamma: float = struct.field(pytree_node=False)
    clip_eps: float = struct.field(pytree_node=False)
    baseline_type: Literal["linear", "mlp"] = struct.field(pytree_node=False)
    clip_vf_loss: bool = struct.field(pytree_node=False)
    entropy_coefficient: float = struct.field(pytree_node=False)
    vf_coefficient: float = struct.field(pytree_node=False)
    normalize_advantages: bool = struct.field(pytree_node=False)

    gae_lambda: float = struct.field(pytree_node=False)
    num_gradient_steps: int = struct.field(pytree_node=False)
    num_epochs: int = struct.field(pytree_node=False)
    target_kl: float | None = struct.field(pytree_node=False)

    # 添加kickstart相关属性
    use_kickstart: bool = struct.field(pytree_node=False)
    kickstart_decay_steps: int = struct.field(pytree_node=False)
    init_kickstart_weight: float = struct.field(pytree_node=False)
    current_kickstart_weight: float = struct.field(pytree_node=False)  # 当前kickstart权重
    kickstart_loss_cal: str = struct.field(pytree_node=False)  # kickstart损失计算方法
    global_step: int = struct.field(pytree_node=False)  # 全局训练步数

    use_sync_wandb: bool = struct.field(pytree_node=False)  # 是否使用同步 wandb 日志
    
    kickstart_data: dict | None = struct.field(pytree_node=False, default=None)

    # wandb 日志
    wandb_logdict: list[tuple[dict, int]] | None = struct.field(
        pytree_node=False, default=None
    )

    # env config
    env_name: str | None = struct.field(pytree_node=False, default=None)
    use_expert_policy: bool = struct.field(pytree_node=False, default=False)


    @override
    @staticmethod
    def initialize(config: WorkerPPOConfig, env_config: EnvConfig, seed: int = 1) -> "WorkerPPO":
        assert isinstance(env_config.action_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )
        assert isinstance(env_config.observation_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )

        master_key = jax.random.PRNGKey(seed)
        algorithm_key, actor_init_key, vf_init_key = jax.random.split(master_key, 3)
        dummy_obs = jnp.array(
            [env_config.observation_space.sample() for _ in range(config.num_tasks)]
        )

        policy_net = ContinuousActionPolicy(
            int(np.prod(env_config.action_space.shape)), config=config.policy_config
        )
        policy = TrainState.create(
            apply_fn=policy_net.apply,
            params=policy_net.init(actor_init_key, dummy_obs),
            tx=config.policy_config.network_config.optimizer.spawn(),
        )

        value_function = None
        if config.vf_config is not None:
            assert config.baseline_type == "mlp", (
                "MLP baseline must be specified if vf_config is provided"
            )
            vf_net = ValueFunction(config.vf_config)
            value_function = TrainState.create(
                apply_fn=vf_net.apply,
                params=vf_net.init(vf_init_key, dummy_obs),
                tx=config.vf_config.network_config.optimizer.spawn(),
            )
        ks_config = config.kickstart_config
        # print(f"\033[1;32mKickstart Config: use_kickstart={config.use_kickstart}, initial_weight={ks_config.ks_weight}, decay_steps={ks_config.ks_steps}, loss_method={ks_config.ks_loss_method}\033[0m")

        return WorkerPPO(
            num_tasks=config.num_tasks,
            policy=policy,
            value_function=value_function,
            key=algorithm_key,
            gamma=config.gamma,
            clip_eps=config.clip_eps,
            baseline_type=config.baseline_type,
            clip_vf_loss=config.clip_vf_loss,
            entropy_coefficient=config.entropy_coefficient,
            vf_coefficient=config.vf_coefficient,
            normalize_advantages=config.normalize_advantages,
            gae_lambda=config.gae_lambda,
            num_gradient_steps=config.num_gradient_steps,
            num_epochs=config.num_epochs,
            target_kl=config.target_kl,
            # 添加kickstart相关属性初始化
            use_kickstart=config.use_kickstart,
            kickstart_decay_steps=ks_config.ks_steps,
            init_kickstart_weight=ks_config.ks_weight,
            current_kickstart_weight=ks_config.ks_weight,
            kickstart_loss_cal=ks_config.ks_loss_method,
            global_step=0,
            # wandb-log
            use_sync_wandb=config.use_sync_wandb,
            wandb_logdict=[],
            # env name
            env_name=env_config.env_name if hasattr(env_config, "env_name") else None,
            use_expert_policy=config.use_expert_policy,
        )

    @override
    def get_num_params(self) -> dict[str, int]:
        ret = {
            "policy_num_params": sum(
                x.size for x in jax.tree.leaves(self.policy.params)
            ),
        }
        if self.baseline_type == "mlp":
            assert self.value_function is not None
            ret["vf_num_params"] = sum(
                x.size for x in jax.tree.leaves(self.value_function.params)
            )
        return ret


    def _process_logs_for_wandb(self, logs: LogDict) -> LogDict:
        """处理日志，将 Histogram 转换为 wandb.Histogram"""
        processed = {}
        for key, value in logs.items():
            if isinstance(value, Histogram):
                precomputed_histogram_tuple = value.np_histogram
                if precomputed_histogram_tuple is None:
                    continue
                counts = np.asarray(precomputed_histogram_tuple[0])
                bins = np.asarray(precomputed_histogram_tuple[1])
                processed[key] = wandb.Histogram(np_histogram=(counts, bins))
            else:
                processed[key] = value
        return processed

    @override
    def train(
        self,
        config: OnPolicyTrainingConfig,
        envs: GymVectorEnv,
        env_config: EnvConfig,
        run_timestamp: str | None = None,
        seed: int = 1,
        track: bool = True,
        checkpoint_manager: ocp.CheckpointManager | None = None,
        checkpoint_metadata: CheckpointMetadata | None = None,
        buffer_checkpoint: ReplayBufferCheckpoint | None = None,
        worker_id: str| None = None,
        kickstart_data: dict | None = None,
        onehot_vec: np.ndarray | None = None,
        return_final_return: bool = False,
    ) -> Self | tuple[Self, float]:
        rollout_steps = config.rollout_steps
        global_episodic_return: Deque[float] = deque([], maxlen=10 * self.num_tasks)
        global_episodic_length: Deque[int] = deque([], maxlen=10 * self.num_tasks)
        other_env = self.num_tasks
        if onehot_vec is not None:
            other_env = onehot_vec.size
        obs, _ = envs.reset()
        # print("obs type:", type(obs))
        # print("obs shape:", obs.shape)   # e.g. (1, 39)
        # print("obs ndim:", obs.ndim)        
        # print(f"环境的真实观测维度: {envs.observation_space.shape}\n总训练步数: {config.total_steps}") 

        # 强行修改 env 重置模式，确保最后一步的 infos 包含 final_info
        if envs.autoreset_mode != AutoresetMode.SAME_STEP:
            envs.autoreset_mode = AutoresetMode.SAME_STEP   # 尝试强行修改
        # print(f"环境自动重置类型: {envs.autoreset_mode}")
        
        episode_started = np.ones((envs.num_envs,))
        # print(episode_started)
        start_step, episodes_ended = 0, 0
        ifeval = 1
        if checkpoint_metadata is not None:
            start_step = checkpoint_metadata["step"]
            episodes_ended = checkpoint_metadata["episodes_ended"]
            # 设置global_step
            self = self.replace(global_step=start_step)
        if kickstart_data is not None:
            self = self.replace(kickstart_data=kickstart_data)
            print(f"Loaded kickstart data with {kickstart_data['observations'].shape[0]} samples.")

        rollout_buffer = self.spawn_rollout_buffer(env_config, config, seed)
        wandb_logdict: list[tuple[LogDict, int]] = [] # wandb_change

        start_time = time.time()
        no_improve_steps = 0 
        best_success_rate = -1.0
        best_agent = None

        for global_step in range(start_step, config.total_steps // envs.num_envs):
            total_steps = global_step * envs.num_envs

            self, actions, aux_policy_outs = self.sample_action_and_aux(obs)
            next_obs, rewards, terminations, truncations, infos = envs.step(actions)
            # if "final_info" in infos:
            #     print(f"final info: {infos['final_info'].keys()}")
            # elif "episode" in infos:
            #     print(f"episode: {infos['episode'].keys()}")

            rollout_buffer.add(
                obs,
                actions,
                rewards,
                episode_started,
                value=aux_policy_outs.get("value"),
                log_prob=aux_policy_outs.get("log_prob"),
                mean=aux_policy_outs.get("mean"),
                std=aux_policy_outs.get("std"),
            )
            
            episode_started = np.logical_or(terminations, truncations)
            obs = next_obs

            for i, env_ended in enumerate(episode_started):
                if env_ended:
                    # print(f"\033[1;33mInfos key:\033[0m {infos.keys()}", end="; ")
                    # if "final_info" in infos:
                    global_episodic_return.append(
                        infos["final_info"]["episode"]["r"][i]
                    )
                    global_episodic_length.append(
                        infos["final_info"]["episode"]["l"][i]
                    )
                    episodes_ended += 1

            if global_step % 10_000 == 0 and global_episodic_return:
                print(
                    f"[Worker {worker_id}] global_step={total_steps}, mean_episodic_return={np.mean(list(global_episodic_return))}"
                )
                if track:
                    origin_log = {
                        "charts/mean_episodic_return": np.mean(
                            list(global_episodic_return)
                        ),
                        "charts/mean_episodic_length": np.mean(
                            list(global_episodic_length)
                        ),
                    }
                    if self.use_sync_wandb:
                        wandb.log(origin_log, step=total_steps)
                    else:
                        processed_logs = self._process_logs_for_wandb(origin_log)  # 处理 logs
                        wandb_logdict.append((processed_logs, total_steps))  # wandb_change

            # Logging
            if global_step % 50_000 == 0:
                sps_steps = (global_step - start_step) * envs.num_envs
                sps = int(sps_steps / (time.time() - start_time))
                # print(f"[Worker {worker_id}] SPS: {sps}")

                if track:
                    if self.use_sync_wandb:
                        wandb.log({"charts/SPS": sps}, step=total_steps)
                    else:
                        wandb_logdict.append(({"charts/SPS": sps}, total_steps))  #wandb_change

            if rollout_buffer.ready:
                rollouts = rollout_buffer.get()
                # print(infos.keys())
                # print("Start worker policy update...")
                bootstrap_next_obs = next_obs
                if "final_obs" in infos and episode_started.any():
                    bootstrap_next_obs = np.array(
                        [
                            infos["final_obs"][i] if episode_started[i] else next_obs[i]
                            for i in range(envs.num_envs)
                        ]
                    )
                try:
                    self, logs = self.update(
                        rollout_steps,
                        rollouts,
                        dones=terminations,
                        next_obs=bootstrap_next_obs,
                        single_env= (onehot_vec is not None),
                        other_env=other_env,
                    )
                except Exception as e:
                    print(f"Error during policy update at step {total_steps}: {e}")
                    raise e
                
                # print(f"\033[1;32m[Worker {worker_id} Update] total_steps={total_steps}\033[0m")
                rollout_buffer.reset()

                if track:
                    processed_logs = {}
                    for key, value in logs.items():
                        if isinstance(value, Histogram):
                            precomputed_histogram_tuple = value.np_histogram
                            if precomputed_histogram_tuple is None:
                                continue 
                            # 2. 将元组中的 JAX 数组显式转换为 NumPy 数组
                            counts = np.asarray(precomputed_histogram_tuple[0])
                            bins = np.asarray(precomputed_histogram_tuple[1])
                            
                            processed_logs[key] = wandb.Histogram(np_histogram=(counts, bins))
                        else:
                            processed_logs[key] = value
                    
                    if self.use_sync_wandb:
                        wandb.log(processed_logs, step=total_steps)
                    else:
                        processed_logs = self._process_logs_for_wandb(logs)  # 处理 logs
                        wandb_logdict.append((processed_logs, total_steps)) # wandb_change

                    # check wandb config
                    if wandb.run is not None and worker_id is not None and self.use_sync_wandb:
                        run_id = wandb.run.id
                        # print(f"\033[1;34m[Wandb Check] Update {worker_id} for wandb run {run_id}\033[0m")

                # Evaluation
                # print(config.evaluation_frequency,episodes_ended,episode_started.any(),episode_started)

                if (
                    config.evaluation_frequency > 0
                    and episodes_ended % config.evaluation_frequency == 0
                    and episode_started.any()
                    # and global_step > 0
                ):
                    ifeval += 1
                    mean_success_rate, mean_returns, mean_success_per_task = (
                        env_config.evaluate(envs, self, 20)
                    )
                    eval_metrics = {
                        "charts/mean_success_rate": float(mean_success_rate),
                        "charts/mean_evaluation_return": float(mean_returns),
                    } | {
                        f"charts/{task_name}_success_rate": float(success_rate)
                        for task_name, success_rate in mean_success_per_task.items()
                    }
                    print(
                        f"[Worker {worker_id} Eval] total_steps={total_steps},"
                        + f" mean evaluation success rate: {mean_success_rate:.4f}, return: {mean_returns:.4f}"
                    )
                    
                    # Update best agent
                    if mean_success_rate >= best_success_rate: 
                        best_success_rate = mean_success_rate
                        best_agent = self
                        # print(f"New best model saved with success rate: {best_success_rate:.4f}")

                    if track:
                        if self.use_sync_wandb:
                            wandb.log(eval_metrics, step=total_steps)
                        else:
                            processed_eval_metrics = self._process_logs_for_wandb(eval_metrics)  # 处理 logs
                            wandb_logdict.append((processed_eval_metrics, total_steps)) # wandb_change

                    # Checkpointing
                    if checkpoint_manager is not None:
                        if not episode_started.all():
                            raise NotImplementedError(
                                "Checkpointing currently doesn't work for the case where evaluation is run before all envs have finished their episodes / are about to be reset."
                            )

                        checkpoint_manager.save(
                            total_steps,
                            args=get_checkpoint_save_args(
                                self,
                                envs,
                                global_step,
                                episodes_ended,
                                run_timestamp,
                            ),
                            metrics={
                                k.removeprefix("charts/"): v
                                for k, v in eval_metrics.items()
                            },
                        )

                    if mean_success_rate == 1.00:
                        print(f"✅ [Worker {worker_id}] Early stopping triggered!")
                        break
                    
                    if mean_success_rate >= 0.93:
                        no_improve_steps += 1
                        print(f"✅ [Worker {worker_id}] Success rate reached 93%!, current no_improve step: {no_improve_steps}")
                        if no_improve_steps >= 2:
                            print(f"✅ [Worker {worker_id}] Early stopping triggered!")
                            break
                    else:
                        no_improve_steps = 0

                    # Reset envs again to exit eval mode
                    obs, _ = envs.reset()
                    episode_started = np.ones((envs.num_envs,))
        final_mean_episodic_return = 0.0
        if global_episodic_return: # 检查 deque 是否为空
            final_mean_episodic_return = np.mean(list(global_episodic_return))
        
        # print(f"Training finished for worker {worker_id}. Final mean episodic return: {final_mean_episodic_return:.4f}")

        # Restore best agent
        if best_agent is not None:
            self = (
                best_agent.replace(wandb_logdict=wandb_logdict)
                if track and not self.use_sync_wandb
                else best_agent
            )
        elif track and not self.use_sync_wandb:
            self = self.replace(wandb_logdict=wandb_logdict)

        if return_final_return:
            return self, final_mean_episodic_return

        return self

    @override
    def sample_action(self, observation: Observation) -> tuple[Self, Action]:
        action, key = _sample_action(self.policy, observation, self.key)
        return self.replace(key=key), jax.device_get(action)

    @override
    def sample_action_and_aux(
        self, observation: Observation
    ) -> tuple[Self, Action, AuxPolicyOutputs]:
        if self.baseline_type == "mlp":
            action, log_prob, mean, std, value, key = _sample_action_dist_and_value(
                self.policy, self.value_function, observation, self.key
            )
            action, log_prob, mean, std, value = jax.device_get(
                (action, log_prob, mean, std, value)
            )
            aux_outputs = {
                "log_prob": log_prob,
                "mean": mean,
                "std": std,
                "value": value,
            }
        else:
            action, log_prob, mean, std, key = _sample_action_dist(
                self.policy, observation, self.key
            )
            action, log_prob, mean, std = jax.device_get((action, log_prob, mean, std))
            aux_outputs = {
                "log_prob": log_prob,
                "mean": mean,
                "std": std,
            }
        return (
            self.replace(key=key),
            action,
            aux_outputs,
        )

    @override
    def eval_action(self, observations: Observation) -> Action:
        if self.use_expert_policy and self.env_name and self.env_name in ENV_POLICY_MAP:
            # 使用专家策略
            expert_policy = ENV_POLICY_MAP[self.env_name]()
            actions = []
            for obs in observations:
                action = expert_policy.get_action(obs)
                actions.append(action)
            return np.array(actions)
        return jax.device_get(_eval_action(self.policy, observations))


    def update_policy(self, data: Rollout, kickstart_loss: Array| float, kickstart_weight) -> tuple[Self, LogDict]:
        assert data.advantages is not None

        if self.normalize_advantages:
            advantages = (
                data.advantages - data.advantages.mean(axis=0, keepdims=True)
            ) / (data.advantages.std(axis=0, keepdims=True) + 1e-8)
        else:
            advantages = data.advantages

        def policy_loss(params: FrozenDict) -> tuple[Float[Array, ""], LogDict]:
            action_dist: distrax.Distribution
            new_log_probs: Float[Array, " *batch"]
            assert data.log_probs is not None

            action_dist = self.policy.apply_fn(params, data.observations)
            new_log_probs = action_dist.log_prob(data.actions)  # pyright: ignore[reportAssignmentType]
            log_ratio = new_log_probs.reshape(data.log_probs.shape) - data.log_probs
            ratio = jnp.exp(log_ratio)

            # For logs
            approx_kl = jax.lax.stop_gradient(((ratio - 1) - log_ratio).mean())
            clip_fracs = jax.lax.stop_gradient(
                (jnp.abs(ratio - 1.0) > self.clip_eps).mean()
            )

            pg_loss1 = -advantages * ratio  # pyright: ignore[reportOptionalOperand]
            pg_loss2 = -advantages * jnp.clip(  # pyright: ignore[reportOptionalOperand]
                ratio, 1 - self.clip_eps, 1 + self.clip_eps
            )
            pg_loss = jnp.maximum(pg_loss1, pg_loss2).mean()

            entropy_loss = action_dist.entropy().mean()
            
            # 计算总损失（PPO损失 + kickstart损失）
            total_loss = (pg_loss - self.entropy_coefficient * entropy_loss) * (1 - kickstart_weight)
            total_loss = total_loss + kickstart_loss * kickstart_weight

            return total_loss, {
                "metrics/entropy_loss": entropy_loss,
                "metrics/policy_loss": pg_loss,
                "metrics/approx_kl": approx_kl,
                "metrics/clip_fracs": clip_fracs,
                "metrics/total_policy_loss": total_loss,
            }

        (_, logs), policy_grads = jax.value_and_grad(
            policy_loss, 
            has_aux=True
        )(self.policy.params)
        
        policy_grads_flat, _ = jax.flatten_util.ravel_pytree(policy_grads)
        grads_hist_dict = prefix_dict(
            "nn/policy_gradients", pytree_histogram(policy_grads["params"])
        )

        policy = self.policy.apply_gradients(grads=policy_grads)
        policy_params_flat, _ = jax.flatten_util.ravel_pytree(policy.params["params"])
        param_hist_dict = prefix_dict(
            "nn/policy_parameters", pytree_histogram(policy.params["params"])
        )

        return self.replace(
            policy=policy,
        ), logs | {
            "nn/policy_gradient_norm": jnp.linalg.norm(policy_grads_flat),
            "nn/policy_parameter_norm": jnp.linalg.norm(policy_params_flat),
            **grads_hist_dict,
            **param_hist_dict,
        }

    def update_value_function(self, data: Rollout) -> tuple[Self, LogDict]:
        assert self.value_function is not None

        def value_function_loss(params: FrozenDict, data:Rollout) -> tuple[Float[Array, ""], LogDict]:
            assert self.value_function is not None
            new_values: Float[Array, "*batch 1"]
            new_values = self.value_function.apply_fn(params, data.observations)
            chex.assert_equal_shape((new_values, data.returns))
            assert data.values is not None and data.returns is not None

            if self.clip_vf_loss:
                vf_loss_unclipped = (new_values - data.returns) ** 2
                v_clipped = data.values + jnp.clip(
                    new_values - data.values, -self.clip_eps, self.clip_eps
                )
                vf_loss_clipped = (v_clipped - data.returns) ** 2
                vf_loss = 0.5 * jnp.maximum(vf_loss_unclipped, vf_loss_clipped).mean()
            else:
                vf_loss = 0.5 * ((new_values - data.returns) ** 2).mean()

            return self.vf_coefficient * vf_loss, {
                "metrics/vf_loss": vf_loss,
                "metrics/values": new_values.mean(),
            }

        (_, logs), vf_grads = jax.value_and_grad(value_function_loss, has_aux=True)(
            self.value_function.params, data
        )
        vf_grads_flat, _ = jax.flatten_util.ravel_pytree(vf_grads)
        grads_hist_dict = prefix_dict(
            "nn/vf_gradients", pytree_histogram(vf_grads["params"])
        )

        value_function = self.value_function.apply_gradients(grads=vf_grads)
        vf_params_flat, _ = jax.flatten_util.ravel_pytree(value_function.params)
        param_hist_dict = prefix_dict(
            "nn/vf_parameters", pytree_histogram(value_function.params["params"])
        )

        return self.replace(value_function=value_function), logs | {
            "nn/vf_gradient_norm": jnp.linalg.norm(vf_grads_flat),
            "nn/vf_parameter_norm": jnp.linalg.norm(vf_params_flat),
            **grads_hist_dict,
            **param_hist_dict,
        }

    @jax.jit
    def _get_activations(
        self, data: Rollout
    ) -> tuple[PyTree[Array], PyTree[Array] | None]:
        _, policy_state = self.policy.apply_fn(
            self.policy.params, data.observations, mutable=["intermediates"]
        )
        policy_acts = policy_state["intermediates"]

        vf_acts = None
        if self.baseline_type == "mlp":
            assert self.value_function is not None
            _, vf_state = self.value_function.apply_fn(
                self.value_function.params, data.observations, mutable=["intermediates"]
            )
            vf_acts = vf_state["intermediates"]

        return policy_acts, vf_acts

    @jax.jit
    def _update_inner(self, data: Rollout, kickstart_loss: Array | float, kickstart_weight) -> tuple[Self, LogDict]:
        self, policy_logs = self.update_policy(data, kickstart_loss, kickstart_weight)

        vf_logs = {}
        if self.baseline_type == "mlp":
            self, vf_logs = self.update_value_function(data)

        return self, policy_logs | vf_logs

    @override
    def update(
        self,
        rollout_steps: int,
        data: Rollout,
        dones: Float[npt.NDArray, "task 1"],
        next_obs: Float[Observation, " task"] | None = None,
        single_env: bool = False,
        other_env: int = 0,
    ) -> tuple[Self, LogDict]:
        last_values = None
        if next_obs is not None and self.baseline_type == "mlp":
            last_values = _get_value(self.value_function, next_obs)

        if self.baseline_type == "linear":
            values, returns = LinearFeatureBaseline.get_baseline_values_and_returns(
                data, self.gamma, rollout_steps, onehot=other_env
            )
            # print(values,returns)
            data = data._replace(values=values, returns=returns)
            dones = np.ones(data.rewards.shape[1:], dtype=data.rewards.dtype)
        data = compute_gae(data, self.gamma, self.gae_lambda, last_values, dones)

        assert data.advantages is not None and data.returns is not None
        assert data.values is not None and data.stds is not None
        assert data.means is not None and data.log_probs is not None
        diagnostic_logs = prefix_dict(
            "data",
            {
                **get_logs("advantages", data.advantages),
                **get_logs("returns", data.returns),
                **get_logs("values", data.values),
                **get_logs("rewards", data.rewards),
                **get_logs("actions", data.actions),
                **get_logs(
                    "num_episodes", data.dones.sum(axis=1), hist=False, std=False
                ),
                "approx_entropy": np.mean(-data.log_probs),
            },
        )

        key, minibatch_iterator_key = jax.random.split(self.key)
        self = self.replace(key=key)
        seed = jax.random.randint(
            minibatch_iterator_key, (), minval=0, maxval=jnp.iinfo(jnp.int32).max
        ).item()
        minibatch_iterator = to_minibatch_iterator(
            data, self.num_gradient_steps, int(seed)
        )

        kickstart_batch = None
        update_logs = defaultdict(list)
        keep_training = True

        # 将kickstart权重更新移到循环外部
        current_kickstart_weight = self.current_kickstart_weight
        decay = self.init_kickstart_weight / self.kickstart_decay_steps  # 线性衰减，衰减值可以提前计算
        # print(f"\033[1;36mStart update with ks-weight {current_kickstart_weight}\033[0m")
        
        for epoch in range(self.num_epochs):
            # print(f"\033[33m[DEBUG] Starting epoch {epoch+1}/{self.num_epochs}\033[0m", end="; ")
            for step in range(self.num_gradient_steps):
                # print(f"[DEBUG] Starting step {step+1}/{self.num_gradient_steps}")
                try:
                    minibatch_rollout = next(minibatch_iterator)
                    kickstart_loss_val = 0.0
                    if self.use_kickstart and self.kickstart_data is not None and current_kickstart_weight > 0:
                        # 获取当前 PPO minibatch 的大小
                        ppo_batch_size = minibatch_rollout.observations.shape[0]
                        
                        # 从专家数据中随机采样一个同样大小的 minibatch
                        key, sample_key = jax.random.split(key)
                        total_ks_size = self.kickstart_data['observations'].shape[0]
                        indices = jax.random.randint(sample_key, (ppo_batch_size,), 0, total_ks_size)
                        
                        expert_minibatch = jax.tree_map(lambda x: x[indices], self.kickstart_data)
                        
                        if single_env:
                            obs_aug = expert_minibatch['observations']  # (batch, 39+n)
                            expert_minibatch['observations'] = obs_aug[:, :, :39]   # 去掉 onehot，只保留前 39

                        # 使用这个新鲜的 minibatch 来计算 kickstart loss
                        dist_student = self.policy.apply_fn(self.policy.params, expert_minibatch['observations'])
                        if self.kickstart_loss_cal == "MSE":
                            predicted_actions_mean = dist_student.mode()
                            kickstart_loss_val = jnp.mean((predicted_actions_mean - expert_minibatch['actions']) ** 2)
                        elif self.kickstart_loss_cal == "KL":
                            expert_dist = distrax.MultivariateNormalDiag(
                                loc=expert_minibatch['means'], 
                                scale_diag=expert_minibatch['stds'] 
                            )
                            kickstart_loss_val = expert_dist.kl_divergence(dist_student).mean()
                    
                    self, logs = self._update_inner(minibatch_rollout, kickstart_loss_val, current_kickstart_weight)
                
                    # 每次更新后更新当前kickstart权重
                    if self.use_kickstart and current_kickstart_weight > 0:
                        current_kickstart_weight = round(max(0.0, current_kickstart_weight - decay), 8)
                        logs["metrics/current_kickstart_weight"] = current_kickstart_weight
                        # print(current_kickstart_weight, end="; ")
                    
                    for k, v in logs.items():
                        update_logs[k].append(v)

                    # if self.target_kl and logs["metrics/approx_kl"] > 1.5 * self.target_kl:
                    #     print(
                    #         f"Stopped early at KL {logs['metrics/approx_kl']}, (epoch: {epoch}, steps: {step})"
                    #     )
                    #     keep_training = False
                    #     break
                except Exception as e:
                    print(f"[ERROR] Exception in epoch {epoch}, step {step}: {e}")
                    import traceback
                    traceback.print_exc()
                    raise e

            if not keep_training:
                break
        # 更新最终的kickstart权重
        self = self.replace(key=key,current_kickstart_weight=current_kickstart_weight)

        # Finalize logs
        final_logs: dict = {
            "metrics/explained_variance": explained_variance(
                data.values.reshape(-1), data.returns.reshape(-1)
            )
        }
        for k, v in update_logs.items():
            if not isinstance(v[0], Histogram):
                final_logs[k] = np.mean(v)
            else:
                # TODO: should probably not be just the last histogram
                final_logs[k] = v[-1]

        # log activations
        # print(f"\033[1;36mGetting activations...\033[0m")
        policy_acts, vf_acts = self._get_activations(next(minibatch_iterator))
        final_logs.update(prefix_dict("nn/activations", pytree_histogram(policy_acts)))
        if vf_acts is not None:
            final_logs.update(prefix_dict("nn/vf_activations", pytree_histogram(vf_acts)))

        return self, diagnostic_logs | final_logs

    def kick_start(
        self,
        expert_data: dict[str, Array],
        num_epochs: int = 50,
        batch_size: int = 256,
        learning_rate: float = 3e-4,
    ) -> tuple[Self, LogDict]:
        """
        通过行为克隆 (Behavioral Cloning) 对策略网络进行预训练。

        Args:
            expert_data (dict): 一个包含 'observations' 和 'actions' 的字典。
            num_epochs (int): 预训练的周期数。
            batch_size (int): 每个批次的大小。
            learning_rate (float): 预训练期间使用的学习率。

        Returns:
            tuple[Self, LogDict]: 更新后的 PPO 实例和包含损失信息的日志字典。
        """
        print("--- Starting Policy Kick-Start (Behavioral Cloning) ---")

        # 1. 为 BC 训练创建一个临时的优化器和训练状态
        # 这不会影响 PPO 主训练的优化器状态
        bc_optimizer = optax.adam(learning_rate)
        bc_policy_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params=self.policy.params, # 从当前策略开始
            tx=bc_optimizer,
        )

        @jax.jit
        def bc_update_step(
            state: TrainState, batch: dict[str, Array]
        ) -> tuple[TrainState, Float[Array, ""]]:
            """定义单步的 BC 更新逻辑"""
            expert_obs = batch["observations"]
            expert_actions = batch["actions"]

            def bc_loss_fn(params: FrozenDict) -> Float[Array, ""]:
                # 行为克隆的损失函数：均方误差 (MSE)
                # 模型输出的动作均值应尽可能接近专家的动作
                dist: distrax.Distribution = state.apply_fn(params, expert_obs)
                predicted_actions_mean = dist.mode() #分布的均值
                loss = jnp.mean((predicted_actions_mean - expert_actions) ** 2)
                return loss

            loss, grads = jax.value_and_grad(bc_loss_fn)(state.params)
            print("bc_loss:",loss)
            state = state.apply_gradients(grads=grads)
            return state, loss

        # 2. 准备数据加载器
        total_size = expert_data["observations"].shape[0]
        steps_per_epoch = total_size // batch_size
        
        
        # 3. 训练循环
        key, shuffle_key = jax.random.split(self.key)
        for epoch in range(num_epochs):
            indices = jax.random.permutation(shuffle_key, total_size)
            shuffled_obs = expert_data["observations"][indices]
            if "actions" in expert_data:
                shuffled_actions = expert_data["actions"][indices]
            elif "mean" in expert_data and "stddev" in expert_data:
                # 从高斯分布中采样动作
                key, sample_key = jax.random.split(self.key)
                # 从高斯分布中采样动作
                shuffled_actions = jax.random.normal(
                    sample_key,
                    shape=expert_data["mean"].shape
                ) * expert_data["stddev"] + expert_data["mean"]
                # 更新随机键
                self = self.replace(key=key)
            else:
                raise ValueError("[worker kickstart] Invalid components in expert_data.")
            
            epoch_loss = 0.0
            for i in range(steps_per_epoch):
                start = i * batch_size
                end = start + batch_size
                batch = {
                    "observations": shuffled_obs[start:end],
                    "actions": shuffled_actions[start:end],
                }
                bc_policy_state, loss = bc_update_step(bc_policy_state, batch)
                epoch_loss += loss.item()

            # print(f"avg-loss: {epoch_loss}/{steps_per_epoch}")
            avg_loss = epoch_loss / steps_per_epoch
            if (epoch + 1) % 10 == 0:
                print(f"BC Epoch {epoch+1}/{num_epochs}, Avg Loss: {avg_loss:.6f}")
        
        print("--- Kick-Start Training Finished ---")

        # 4. 用预训练好的参数更新原始的 PPO 实例
        updated_self = self.replace(policy=self.policy.replace(params=bc_policy_state.params), key=key)
        
        logs = {"kick_start/bc_loss": avg_loss}

        return updated_self, logs
    
    def _collect_expert_data(
        self, envs: GymVectorEnv, num_steps: int, worker_id : int, env_name: str, onehot_vec: np.ndarray | None = None
    ) -> tuple[dict, Self]:
        """
        获取专家策略的数据（不是教师模型，而是Metaworld自带专家）
        """
        # print(f"Collecting {num_steps} steps of distillation data...")
        
        # Load official policy
        if env_name not in ENV_POLICY_MAP:
            raise ValueError(f"Environment {env_name} not found in ENV_POLICY_MAP")
        expert_policy = ENV_POLICY_MAP[env_name]()
        # print(f"Loaded expert policy for {env_name}: {expert_policy}")


        data = defaultdict(list)
        obs, _ = envs.reset()
        if onehot_vec is not None:
            if onehot_vec.ndim == 1:
                onehot_vec = onehot_vec.reshape(1, -1) 
        current_agent = self
        timestep = 0  
        success_count = 0
        success_flag = 0
        total_episode = 0
        for i in range(num_steps):
            # Using expert policy for actions
            # obs is (num_envs, obs_dim). For worker PPO, num_envs is typically 1 (MT1)
            # But we handle batch properly.
            actions = []
            for j in range(obs.shape[0]):
                single_obs = obs[j] # e.g. (39,)
                # official policy .get_action returns a single action array
                action = expert_policy.get_action(single_obs)
                actions.append(action)
            action_cpu = np.stack(actions)

            # current_agent, action_jax, aux_outputs = current_agent.sample_action_and_aux(obs)
            # action_cpu = jax.device_get(action_jax)
            
            next_obs, reward, terminated, truncated, info = envs.step(action_cpu)
            ddone = np.logical_or(terminated, truncated)
            
            # Check success
            if info.get('success', 0.0) == 1.0 and success_flag == 0:
                success_count += 1
                success_flag = 1
            
            if info.get('success', 0.0) != 1.0 and success_flag == 1:
                success_flag = 0

            final_obs = obs
            if onehot_vec is not None:
                final_obs = np.concatenate([obs, onehot_vec], axis=1)
            data['observations'].append(final_obs)
            
            # Use expert action as mean, and 0 for std
            data['action_means'].append(action_cpu)
            data['action_stds'].append(np.zeros_like(action_cpu))
            
            data['rewards'].append(reward)
            data['dones'].append(ddone)
            data['timesteps'].append(timestep)
            data['task_id'].append(worker_id)
            obs = next_obs

            if ddone:
                timestep = 0 
                total_episode+=1
            else:
                timestep += 1

            # if (i + 1) % (num_steps // 4) == 0:
            #     print(f"  ...collected {i + 1}/{num_steps} steps.")

        final_data = {
            'observations': jnp.stack(data['observations']), 
            'action_means': jnp.stack(data['action_means']),
            'action_stds': jnp.stack(data['action_stds']),
            'rewards': jnp.stack(data['rewards']),
            'dones': jnp.stack(data['dones']),
            'timesteps': jnp.stack(data['timesteps']),
            'task_id': jnp.stack(data['task_id']),
        }
        # print(f"final data shape: {final_data['observations'].shape}")
        # print("total episodes",total_episode, "success rounds",success_count)
        return final_data, current_agent
    
    def _get_distillation_batches(self, data: dict, batch_size: int):
        """
        从收集好的数据中生成训练批次。
        """
        total_size = len(data['states'])
        indices = np.arange(total_size)
        np.random.shuffle(indices)
        
        for i in range(0, total_size, batch_size):
            batch_indices = indices[i:i + batch_size]
            batch = {
                'states': data['states'][batch_indices],
                'teacher_means': data['teacher_means'][batch_indices]
            }
            yield batch

    def _collect_distillation_data(
        self, envs: GymVectorEnv, num_steps: int, worker_id : int, onehot_vec: np.ndarray | None = None, env_name : str = ""
    ) -> tuple[dict, Self]:
        """
        获取教师模型的数据
        """
        # print(f"Collecting {num_steps} steps of distillation data...")
        
        data = defaultdict(list)
        obs, _ = envs.reset()
        if onehot_vec is not None:
            if onehot_vec.ndim == 1:
                onehot_vec = onehot_vec.reshape(1, -1) 
        current_agent = self
        timestep = 0  
        for i in range(num_steps):
            current_agent, action_jax, aux_outputs = current_agent.sample_action_and_aux(obs)
            
            action_cpu = jax.device_get(action_jax)
            
            next_obs, reward, terminated, truncated, _ = envs.step(action_cpu)
           
            final_obs = obs
            if onehot_vec is not None:
                final_obs = np.concatenate([obs, onehot_vec], axis=1)
            data['observations'].append(final_obs)
            data['action_means'].append(aux_outputs['mean'])
            data['action_stds'].append(aux_outputs['std'])
            data['rewards'].append(reward)
            data['dones'].append(np.logical_or(terminated, truncated))
            data['timesteps'].append(timestep)
            data['task_id'].append(worker_id)
            obs = next_obs

            if terminated or truncated:
                timestep = 0 
            else:
                timestep += 1

            # if (i + 1) % (num_steps // 4) == 0:
            #     print(f"  ...collected {i + 1}/{num_steps} steps.")

        final_data = {
            'observations': jnp.stack(data['observations']), 
            'action_means': jnp.stack(data['action_means']),
            'action_stds': jnp.stack(data['action_stds']),
            'rewards': jnp.stack(data['rewards']),
            'dones': jnp.stack(data['dones']),
            'timesteps': jnp.stack(data['timesteps']),
            'task_id': jnp.stack(data['task_id']),
        }
        # print(f"final data shape: {final_data['observations'].shape}")

        return final_data, current_agent
