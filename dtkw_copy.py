"""
Distillation Transformer with Kickstarting Workers(DTKW) Algorithm
"""
from collections import defaultdict
from dataclasses import dataclass,field
from typing import Literal, Self, override, List
from jax.debug import print as jprint
import jax
import jax.numpy as jnp
import jax.flatten_util
import distrax
import optax
import gymnasium as gym
from jaxtyping import Array, Float
from collections import deque
from functools import partial
import re

import numpy as np
import numpy.typing as npt
from flax import struct
from flax.core import FrozenDict
from flax.training.train_state import TrainState
from jaxtyping import Array, Float, PRNGKeyArray, PyTree
import time
import wandb
from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.config.networks import (
    DistillTransformerPolicyConfig,
    SeqTransformerPolicyConfig,
    ContinuousActionPolicyConfig,
    ContextTransformerConfig,
)
from metaworld_algorithms.config.rl import AlgorithmConfig
from metaworld_algorithms.rl.networks import (
    DistillTransformerPolicy, 
    SeqTransformerPolicy,
    ContinuousActionPolicy,
    ContextTransformer,
)
from metaworld_algorithms.types import (
    Action,
    AuxPolicyOutputs,
    GymVectorEnv,
    LogDict,
    LogProb,
    Observation,
    Rollout,
    Value,
)
from .base import OnPolicyAlgorithm


@jax.jit
def _sample_action(
    policy: TrainState, obs: Observation, key: PRNGKeyArray
) -> tuple[Float[Array, "... action_dim"], PRNGKeyArray]:
    dist: distrax.Distribution
    dist = policy.apply_fn(policy.params, obs)
    key, action_key = jax.random.split(key)
    action = dist.sample(seed=action_key)
    return action, key

@jax.jit
def _eval_action(
    policy: TrainState, observation: Observation
) -> Float[Array, "... action_dim"]:
    dist: distrax.Distribution
    dist,_ = policy.apply_fn(policy.params, observation)
    # print(f"[DTKW eval_action] actions: {dist.mode().shape}")

    return dist.mode()
@jax.jit
def _eval_dt_action(
    policy: TrainState,
    timesteps: Array,
    states: Array,
    actions: Array,
    returns_to_go: Array,
) -> Float[Array, "... action_dim"]:
    """
    Evaluate a Decision Transformer policy.
    Returns the predicted action at the last timestep.
    """

    rng = jax.random.PRNGKey(0)
    _, action_preds, _ = policy.apply_fn(
        {"params": policy.params},
        timesteps=timesteps,
        states=states,
        actions=actions,
        returns_to_go=returns_to_go,
        rngs={"dropout": rng},
    )

    # 取最后一个时间步的动作预测
    return action_preds[:, -1]
    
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


            
@dataclass(frozen=True)
class DTKWConfig(AlgorithmConfig):
    """
    初始化参数
    """
    policy_config: DistillTransformerPolicyConfig | ContinuousActionPolicyConfig = DistillTransformerPolicyConfig()
    normalize_advantages: bool = True
    num_tasks: int = 1
    target_kl: float | None = None
    learning_rate: float =  3e-4
    distill_loss: Literal["MSE", "KL"] = "MSE" # MSE or KL
    distill_num_epochs: int = 64
    hidden_size: int = 128
    seq_len: int = 0
    test_envs: int = 0
    use_one_hot: bool = True
    use_demo: bool = False
    use_action: bool = False
    # TODO: other configs


class DTKW(OnPolicyAlgorithm[DTKWConfig]):
    """
    参数
    """
    policy: TrainState
    key: PRNGKeyArray
    num_tasks: int = struct.field(pytree_node=False)
    gamma: float = struct.field(pytree_node=False)
    normalize_advantages: bool = struct.field(pytree_node=False)
    target_kl: float | None = struct.field(pytree_node=False)
    distill_loss: Literal["MSE", "KL"] = struct.field(pytree_node=False) # MSE or KL
    distill_epoch: int = struct.field(pytree_node=False)
    seq_len: int = struct.field(pytree_node=False)
    policy_kind: str = struct.field(pytree_node=False)
    histories: List[deque] = struct.field(pytree_node=False)
    action_histories: List[deque] = struct.field(pytree_node=False)
    state_histories: List[deque] = struct.field(pytree_node=False)
    reward_histories: List[deque] = struct.field(pytree_node=False)
    demo_data: List[dict] = struct.field(pytree_node=False)
    test_envs: int = struct.field(pytree_node=False)
    use_one_hot: bool = struct.field(pytree_node=False)
    use_action: bool =struct.field(pytree_node=False)
    use_demo : bool = struct.field(pytree_node=False)
    stats: dict = field(default_factory=lambda: {'count': 0})
    # TODO: other fields

    """
    初始化
    """
    @override
    @staticmethod
    def initialize(config: DTKWConfig, env_config: EnvConfig, seed: int = 42) -> "DTKW":
        assert isinstance(env_config.action_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )
        assert isinstance(env_config.observation_space, gym.spaces.Box), (
            "Non-box spaces currently not supported."
        )

        if config.use_demo:
            print("\033[33m[DTKW init] Using demo.\033[0m")
        else:
            print("\033[33m[DTKW init] Not using demo.\033[0m")

        master_key = jax.random.PRNGKey(seed)
        algorithm_key, policy_init_key = jax.random.split(master_key, 2)
        dummy_obs = jnp.array(
            [env_config.observation_space.sample() for _ in range(config.num_tasks)]
        )
        dummy_action = jnp.array(
            [env_config.action_space.sample() for _ in range(config.num_tasks)]
        )
        if isinstance(config.policy_config, DistillTransformerPolicyConfig):
            policy_net = DistillTransformerPolicy(
                action_dim=env_config.action_space.shape[0], 
                config = config.policy_config, 
                hidden_dim=config.hidden_size
            )
        elif isinstance(config.policy_config, ContinuousActionPolicyConfig):
            policy_net = ContinuousActionPolicy(
                action_dim=env_config.action_space.shape[0],
                config=config.policy_config,
            )
        elif isinstance(config.policy_config, SeqTransformerPolicyConfig):
            policy_net = SeqTransformerPolicy(
                action_dim=env_config.action_space.shape[0],
                config = config.policy_config,
                hidden_dim=config.hidden_size,
                seq_len = config.seq_len,
            )
            # if config.use_one_hot == False:
            #     dummy_obs = dummy_obs[:, :-config.test_envs]
            print(dummy_obs.shape)
            if config.use_action == True:
                dummy_obs = jnp.concatenate([dummy_obs, dummy_action], axis=-1)
        elif isinstance(config.policy_config, ContextTransformerConfig):
            policy_net = ContextTransformer(
                state_dim=env_config.observation_space.shape[0],
                act_dim=env_config.action_space.shape[0],
                config = config.policy_config,
            )
            batch_size = config.num_tasks
            context_len = config.policy_config.context_len
            if config.use_one_hot:
                state_dim = env_config.observation_space.shape[0] -config.test_envs
            else:
                state_dim = env_config.observation_space.shape[0]
            act_dim = env_config.action_space.shape[0]
            dummy_states = jnp.zeros((batch_size, context_len, state_dim), dtype=jnp.float32)
            dummy_actions = jnp.zeros((batch_size, context_len, act_dim), dtype=jnp.float32)
            dummy_returns_to_go = jnp.zeros((batch_size, context_len, 1), dtype=jnp.float32)
            dummy_timesteps = jnp.zeros((batch_size, context_len), dtype=jnp.int32)
            params = policy_net.init(
                policy_init_key,
                timesteps=dummy_timesteps,
                states=dummy_states,
                actions=dummy_actions,
                returns_to_go=dummy_returns_to_go
            )['params']
            policy = TrainState.create(
                apply_fn=policy_net.apply,
                params=params,
                tx=optax.adam(learning_rate=config.learning_rate),
            )
            print("here")
        else:
            raise ValueError("Unsupported policy config type.")

        if not isinstance(config.policy_config, ContextTransformerConfig):
            policy = TrainState.create(
                apply_fn=policy_net.apply,
                params=policy_net.init(policy_init_key, dummy_obs),
                tx=optax.adam(learning_rate=config.learning_rate),
            )        

        histories = [deque(maxlen=config.seq_len) for _ in range(config.test_envs)]
        action_histories = [deque(maxlen=config.seq_len) for _ in range(config.test_envs)]
        state_histories = [deque(maxlen=config.seq_len) for _ in range(config.test_envs)]
        reward_histories = [deque(maxlen=config.seq_len) for _ in range(config.test_envs)]
    
        return DTKW(
            policy=policy,
            key=algorithm_key,
            normalize_advantages=config.normalize_advantages,
            target_kl=config.target_kl,
            num_tasks = config.num_tasks,
            gamma = config.gamma,
            distill_loss = config.distill_loss,
            distill_epoch = config.distill_num_epochs,
            seq_len = config.seq_len,
            histories = histories,
            action_histories = action_histories,
            state_histories = state_histories,
            reward_histories = reward_histories,
            test_envs = config.test_envs,
            use_one_hot = config.use_one_hot,
            use_action = config.use_action,
            use_demo = config.use_demo,
            policy_kind = type(policy_net).__name__,
            demo_data = None,
        )

    @override
    def sample_action(self, observation: Observation) -> tuple[Self, Action]:
            action, key = _sample_action(self.policy, observation, self.key)
            return self.replace(key=key), jax.device_get(action)

    def reset(self, dones: np.ndarray):
        for i, done in enumerate(dones):
            if done:
                # print("[Reset] env",i,"done, clear history")
                self.histories[i].clear()
                self.reward_histories[i].clear()
                self.action_histories[i].clear()
                self.state_histories[i].clear()

    # @override
    # def eval_action(self, observations: Observation) -> Action:
    #     # print(f"[DTKW eval_action] observations shape: {observations.shape}")
    #     return jax.device_get(_eval_action(self.policy, observations))
    
    @override
    def eval_action(self, observations: Observation) -> Action:

        if self.policy_kind == "ContextTransformer":
            num_envs = self.stats['current_test_envs']
            seq_len = self.seq_len
            act_dim = 4
            # print("obs",observations.shape)
            # print("state_dim",observations.shape[-1] - self.stats['current_test_envs'])
            if self.use_one_hot:
                state_dim = observations.shape[-1] - self.stats['current_test_envs']
                observations = observations[:,:-self.stats['current_test_envs']]
            else:
                state_dim = observations.shape[-1]
            self.stats['count'] += 1
            # if self.stats['count'] %100 == 0:
            #     print("Has eval for",self.stats['count'] ,"steps")

            # 默认初始 action 为 0
            if 'last_action' not in self.stats:
                self.stats['last_action'] = np.zeros((num_envs, act_dim))
                print("Initialized dummy last_action for DT eval")

            # 1️⃣ 先把当前 observation 存进去
            for i in range(num_envs):
                self.state_histories[i].append(observations[i])
                self.action_histories[i].append(self.stats['last_action'][i])
                self.reward_histories[i].append(0.0)  # 可在下一步更新真实 reward

            # 2️⃣ 构造输入 batch
            states = np.zeros((num_envs, seq_len, state_dim))
            actions = np.zeros((num_envs, seq_len, act_dim))
            rewards = np.zeros((num_envs, seq_len, 1))
            timesteps = np.zeros((num_envs, seq_len), dtype=np.int32)
            rtg = np.zeros((num_envs, seq_len, 1))

            for i in range(num_envs):
                s_hist = list(self.state_histories[i])
                a_hist = list(self.action_histories[i])
                r_hist = list(self.reward_histories[i])

                pad_s = seq_len - len(s_hist)
                pad_a = seq_len - len(a_hist)
                pad_r = seq_len - len(r_hist)

                states[i] = np.concatenate([np.zeros((pad_s, state_dim)), np.array(s_hist)], axis=0)
                actions[i] = np.concatenate([np.zeros((pad_a, act_dim)), np.array(a_hist)], axis=0)
                rewards[i] = np.concatenate([np.zeros((pad_r, 1)), np.array(r_hist).reshape(-1, 1)], axis=0)
                timesteps[i] = np.arange(seq_len, dtype=np.int32)
                # 计算 RTG：反向累加未来奖励（这里只是示例，通常 eval 时用固定目标 RTG）
                rtg[i, -len(r_hist):, 0] = np.cumsum(r_hist[::-1])[::-1]

            # 3️⃣ 调用模型预测
            pred_action = np.asarray(
                _eval_dt_action(
                    self.policy,
                    timesteps=jnp.asarray(timesteps),
                    states=jnp.asarray(states),
                    actions=jnp.asarray(actions),
                    returns_to_go=jnp.asarray(rtg),
                )
            )

            # 4️⃣ 更新 last_action
            self.stats['last_action'] = pred_action
            return pred_action

        elif self.policy_kind != "SeqTransformerPolicy":
            # print("isn't a sequential model, use normal eval")
            return jax.device_get(_eval_action(self.policy, observations))
        

        self.stats['count'] += 1

        if self.use_one_hot:
            zero = np.zeros((observations.shape[0], int(self.test_envs) - int(self.stats['current_test_envs'])), dtype=observations.dtype)
            observations = jnp.concatenate([observations, zero], axis=-1)

        if self.use_action:
            if 'last_action' not in self.stats:
                action_dim = 4 
                dummy_action = np.zeros((self.stats['current_test_envs'], action_dim))
                self.stats['last_action'] = dummy_action
                print("Initialized dummy actions for first eval step")
            
            # 在observations后面拼接last_action
            observations_with_action = np.concatenate([
                observations, 
                self.stats['last_action']
            ], axis=-1)
            
            # 使用拼接后的observations
            observations = observations_with_action

        # print("Current eval observations shape:", observations.shape)

        
        # observations 的形状是 (num_envs, obs_dim)
        # 1. 更新所有环境的历史记录
        for i in range(self.stats['current_test_envs']): 
            
            if len(self.histories[i]) == 0 and self.use_demo:
                demo_obs = np.array(self.demo_data[i]['observations'])
                demo_obs = np.squeeze(demo_obs, axis=1) if demo_obs.ndim == 3 else np.squeeze(demo_obs)
                # if self.use_one_hot == False:
                #     demo_obs = demo_obs[:,:-self.test_envs]
                self.histories[i].extend(demo_obs.tolist())
            self.histories[i].append(observations[i])

        # 2. 为所有环境准备模型输入 (包括 padding)
        batch_input = []

        # 3. 循环遍历所有环境
        for i in range(self.stats['current_test_envs']):
            if self.use_demo:
                batch_input.append(np.array(self.histories[i]))
            else:
                history_i = list(self.histories[i])
                current_len = len(history_i)
                
                
                pad_width = self.seq_len - current_len
                obs_dim = observations.shape[-1]
                padding = np.zeros((pad_width, obs_dim))
                
                sequence = np.concatenate([padding, np.array(history_i)], axis=0)
                
                batch_input.append(sequence)
        
        model_input = jnp.stack(batch_input, axis=0)

        # 5. 执行预测
        actions = _eval_action(self.policy, model_input)

        # if self.stats['count'] %1000 == 0:
        #     print("Has eval for",self.stats['count'] ,"steps")
        actions_np = jax.device_get(actions)
        self.stats['last_action'] = actions_np

        return actions_np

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
    def get_num_params(self) -> dict[str, int]:
        return {
            key: sum(x.size for x in jax.tree_util.tree_leaves(p))
            for key, p in self.params.items()
        }
        
    @override
    def update(
        self,
        distillation_dataset: dict[str, Array],
        learning_rate: float = 3e-4,
        batch_size: int = 256,
    ) -> tuple[Self, LogDict]:
        observations = distillation_dataset["observations"]
        teacher_means = distillation_dataset["action_means"] 
        teacher_stds = distillation_dataset["action_stds"]

        distill_optimizer = optax.adam(learning_rate)
        distill_policy_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params=self.policy.params,
            tx=distill_optimizer,
        )

        @jax.jit
        def distill_loss_fn(center_params: FrozenDict, batch: dict) -> tuple[Float[Array, ""], dict]:
            # Teacher's data
            obs_batch = batch["observations"]
            teacher_means_batch = batch["action_means"]
            teacher_stds_batch = batch["action_stds"]
            # use squeeze when env_num is 1 (or seq_len is 1)
            # Notice that some nn only accept 2D inputs(e.g. MOORE)
            obs_batch = jnp.squeeze(obs_batch, axis=1)   # [batch_size, obs_dim]
            teacher_means_batch = jnp.squeeze(teacher_means_batch, axis=1)
            teacher_stds_batch = jnp.squeeze(teacher_stds_batch, axis=1)

            # Student's data
            center_dist = distill_policy_state.apply_fn(center_params, obs_batch)

            print(f"[DEBUG-Distill Loss] Teacher means shape: {teacher_means_batch.shape}")
            print(f"[DEBUG-Distill Loss] Center dist mean shape: {center_dist.mean().shape}")
            if self.distill_loss == "KL":
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc=teacher_means_batch, scale_diag=teacher_stds_batch
                )
                kl_loss = distrax.Distribution.kl_divergence(teacher_dist, center_dist).mean()
                loss = kl_loss
                return loss, {"losses/distill_kl_loss": kl_loss}
            elif self.distill_loss == "MSE":
                student_means = center_dist.mean()
                loss = jnp.mean((student_means - teacher_means_batch) ** 2)
                return loss, {"losses/distill_mse_loss": loss}

        @jax.jit
        def distill_update_step(
            state: TrainState, batch: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            state = state.apply_gradients(grads=grads)
            return state, loss, aux_info

        total_size = observations.shape[0]
        steps_per_epoch = total_size // batch_size
        if steps_per_epoch == 0:
            steps_per_epoch = 1  # 至少一个步骤
        
        logs = defaultdict(list)

        for epoch in range(self.distill_epoch):
            epoch_loss = 0.0
            for step in range(steps_per_epoch):
                start = step * batch_size
                end = start + batch_size
                if end > total_size:
                    end = total_size
                batch = {
                    "observations": observations[start:end],
                    "action_means": teacher_means[start:end],
                    "action_stds": teacher_stds[start:end]
                }
                distill_policy_state, loss, aux_info = distill_update_step(
                    distill_policy_state, batch
                )
                epoch_loss += loss.item()
                for k, v in aux_info.items():
                    logs[k].append(v)
            
            avg_loss = epoch_loss / steps_per_epoch
            logs["distill/loss"].append(avg_loss)

            if (epoch + 1) % (self.distill_epoch // 4) == 0:
                print(f"Distillation Epoch {epoch + 1}/{self.distill_epoch}, Loss: {avg_loss:.6f}")

        updated_self = self.replace(
            policy=self.policy.replace(params=distill_policy_state.params), 
        )

        # 8. 准备最终的日志
        final_logs = { "distill/loss": logs["distill/loss"][-1] }
        # print(final_logs)
        print("[Total",self.distill_epoch,"epoches]", final_logs)
        return updated_self, final_logs

    def kickstarting(
        self,
        envs: GymVectorEnv,
        num_samples: int = 64,
        sample_strategy: Literal["random", "lhs", "uniform"] = "random",
        onehot_vec: np.ndarray | None = None
    ) -> tuple[dict[str, Array], float]:
        observation_space = envs.observation_space
        action_space = envs.action_space

        # print("obs:", observation_space)
        # print("action:", action_space)
        
        if isinstance(observation_space, gym.spaces.Box):
            # continuous observation space
            trajectory, episode_return = self._sample_observations(
                envs, num_samples, onehot_vec
            )
        elif isinstance(observation_space, gym.spaces.Discrete):
            # discrete observation space
            num_samples = jnp.arange(observation_space.n)
            trajectory = jnp.eye(observation_space.n)[num_samples]
        else:
            raise ValueError(f"Unsupported observation space type: {type(observation_space)}")

        # observations, _ = envs.reset()

        kickstart_dataset = {
            "observations": trajectory["observations"],
            "actions": trajectory["actions"],
            "means" : trajectory["action_means"],
            "stds" : trajectory["action_stds"],
        }
        GREEN = "\033[32m" 
        RESET = "\033[0m"   
        print(f"{GREEN}[CM kickstart] Collected {num_samples} steps. Episode Return (Baseline): {episode_return}{RESET}")
        # print(f"[CM kickstart] Dataset created with obs shape: {kickstart_dataset['observations'].shape}"
        #       f" and actions shape: {kickstart_dataset['actions'].shape}")

        # 3. 返回数据集和更新后的 agent 状态
        return kickstart_dataset, episode_return

    def _sample_observations(
        self,
        # observation_space: gym.spaces.Box,
        envs: GymVectorEnv,
        num_steps: int,
        onehot_vec: np.ndarray | None = None
        # action_std: float = 0.1,
    ) -> tuple[dict, Self]:
        """通过与环境交互来收集真实的轨迹数据。"""
        # print(f"Collecting {num_steps} trajectory steps...")
        if onehot_vec is not None:
            if onehot_vec.ndim == 1:
                onehot_vec = onehot_vec.reshape(1, -1) 

        data = defaultdict(list)
        obs, _ = envs.reset()
        current_key = self.key
        completed_episode_returns = []
        current_episode_rewards = np.zeros(envs.num_envs, dtype=np.float32)

        for i in range(num_steps):
            # 1. 为本次循环准备随机密钥
            current_key, action_key = jax.random.split(current_key)
            # 2. 调用模型的 apply 方法获取动作均值
            if onehot_vec is not None:
                obs = np.concatenate([obs, onehot_vec], axis=1)
            action_dist = self.policy.apply_fn(
                self.policy.params,
                obs,
            )

            # 3. 从分布中获取概率最高的动作（即均值/众数），这是一个确定性操作
            action_jax = action_dist.mode()

            action_mean = action_dist.mean()
            action_std = action_dist.stddev()

            # 4. 将动作从 JAX 设备传输到 CPU
            action_cpu = jax.device_get(action_jax)

            # 5. 与环境交互
            next_obs, reward, terminated, truncated, _ = envs.step(action_cpu)
            done = jnp.logical_or(terminated, truncated)
            # print(reward,done)

            current_episode_rewards += reward
            
            # 检查是否有环境结束，如果有，则记录其总回报并重置计数器
            for env_idx, is_done in enumerate(done):
                if is_done:
                    completed_episode_returns.append(current_episode_rewards[env_idx])
                    current_episode_rewards[env_idx] = 0

            # 6. 存储这一步的轨迹数据
            data["observations"].append(obs)
            data["actions"].append(action_jax)
            data["rewards"].append(reward)
            data["action_means"].append(action_mean)
            data["action_stds"].append(action_std)
            data["next_observations"].append(next_obs)
            data["dones"].append(done)
            
            # 7. 更新观测状态，如果环境结束则重置
            # 注意：向量化环境通常会自动重置，这里的逻辑是为了处理 done 信号
            obs = next_obs

            # if (i + 1) % 2000 == 0:
            #     print(f"  ...collected {i + 1}/{num_steps} steps.")

        # 将收集到的数据列表转换为数组
        for k, v in data.items():
            # 沿第一个维度（步数）堆叠
            data[k] = jnp.stack(v, axis=0)

        if len(completed_episode_returns) > 0:
            mean_return = np.mean(completed_episode_returns)
        else:
            # 如果在收集期间没有回合结束，则返回 0.0 或 np.nan
            mean_return = 0.0 
        # print("Trajectory collection finished.")

        return dict(data), mean_return

    def _sample_observations_for_distillation(
        self, 
        observation_space: gym.Space, 
        num_samples: int
    ) -> Array:
        if isinstance(observation_space, gym.spaces.Box):
            # continuous - sampling
            low = observation_space.low
            high = observation_space.high
            shape = (num_samples,) + observation_space.shape
            
            key, sample_key = jax.random.split(self.key)
            samples = jax.random.uniform(
                sample_key, shape, minval=low, maxval=high
            )
            return samples
        elif isinstance(observation_space, gym.spaces.Discrete):
            # discrete - enum
            num_states = observation_space.n
            samples = jnp.eye(num_states)
            return samples
        else:
            raise ValueError(f"Unsupported observation space: {type(observation_space)}")# 在 DTKW 类中添加或修改
    

    def evaluate(
        self,
        # observation_space: gym.spaces.Box,
        envs: GymVectorEnv,
        env_config: EnvConfig,
        name: str,
        isSeq : bool = False,
        num_episodes : int = 3
    ):
        # wandb.init(
        #     project="metaworld",
        #     entity="biolbe041230-zhejiang-university",
        #     name=name,
        # )
        self.stats['current_test_envs'] = int(re.search(r"\d+", env_config.env_id).group()) 
        # print(self.stats['current_test_envs'])
        # print(env_config.env_id)
            
        mean_success_rate, mean_returns, mean_success_per_task = (
                        env_config.evaluate(envs, self, num_episodes)
                    )
        log_data = {
            "mean_success_rate": mean_success_rate,
            "mean_returns": mean_returns,
            "mean_success_per_task": mean_success_per_task,
        }

        # # 2. 将这个包含所有数据的字典传递给 wandb.log
        # wandb.log(log_data, step=0)
        print(mean_success_rate, mean_returns)
        if type(mean_success_per_task) == dict:
            print("{", end='')
            for key in sorted(mean_success_per_task):
                print(f"'{key}': {mean_success_per_task[key]:.3f}, ", end='')
            print("}")
        # wandb.finish()   




    @override
    def Sequpdate(
        self,
        distillation_dataset: dict[str, Array],
        learning_rate: float = 3e-4,
        batch_size: int = 256,
        ewc_params: dict = None,
    ) -> tuple[Self, LogDict]:
        observations = distillation_dataset["observations"]
        teacher_means = distillation_dataset["action_means"] 
        teacher_stds = distillation_dataset["action_stds"]
        dones = distillation_dataset["dones"] 

        # --- 打印点 1: 打印原始数据形状 ---
        # print("--- 1. 原始数据形状 ---")
        # print(f"Observations shape: {observations.shape}")
        # print(f"Teacher Means shape: {teacher_means.shape}")
        # print(f"Teacher Stds shape: {teacher_stds.shape}")
        # print("-" * 20)

        distill_optimizer = optax.adam(learning_rate)
        distill_policy_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params=self.policy.params,
            tx=distill_optimizer,
        )

        @jax.jit
        def distill_loss_fn(center_params: FrozenDict, batch: dict, ewc_params: dict = None) -> tuple[Float[Array, ""], dict]:
            obs_batch = batch["observations"]
            obs_batch = jnp.squeeze(obs_batch, axis=2)

            teacher_means_batch = batch["action_means"]
            teacher_stds_batch = batch["action_stds"]

            teacher_means_batch = jnp.squeeze(teacher_means_batch, axis=2)
            teacher_stds_batch = jnp.squeeze(teacher_stds_batch, axis=2)

            teacher_means_last = teacher_means_batch[:, -1]
            teacher_stds_last = teacher_stds_batch[:, -1]
            if self.use_action:
                print("use action")
                teacher_means_batch = teacher_means_batch[:, :-1]
                teacher_stds_batch = teacher_stds_batch[:, :-1]
                obs_batch = jnp.concatenate([obs_batch, teacher_means_batch], axis=-1)

            # print("Shape of obs_batch entering the model: ", obs_batch.shape)

            center_dist, aux_loss = distill_policy_state.apply_fn(center_params, obs_batch)
            aux_loss_coefficient = 0.2
            
            # 计算EWC正则项
            ewc_penalty = 0.0
            if ewc_params is not None:
                ewc_penalty = self._compute_ewc_penalty(
                    center_params, 
                    ewc_params['old_params'], 
                    ewc_params['estimated_fisher'], 
                    ewc_params['lambda']
                )

            if self.distill_loss == "KL":
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc= teacher_means_last, scale_diag= teacher_stds_last
                )
                # print("--- 3. 损失函数内部形状 (JIT) ---")
                # print("Student dist mean shape: ", center_dist.mean().shape)
                # print("Teacher dist mean shape: ", teacher_dist.mean().shape)
                
                kl_loss = distrax.Distribution.kl_divergence(center_dist,teacher_dist).mean()

                # jax.debug.print(
                #     "[Teacher] mean range=({min:.2f}, {max:.2f}) | std range=({smin:.2f}, {smax:.2f})",
                #     min=jnp.min(teacher_means_batch),
                #     max=jnp.max(teacher_means_batch),
                #     smin=jnp.min(teacher_stds_batch),
                #     smax=jnp.max(teacher_stds_batch),
                # )
                loss = kl_loss + aux_loss * aux_loss_coefficient
                loss = loss + ewc_penalty

                return loss, {"losses/distill_kl_loss": kl_loss, "losses/aux_loss": aux_loss * aux_loss_coefficient}
            elif self.distill_loss == "pureMSE":

                student_means = center_dist.mean()
                loss = jnp.mean((student_means - teacher_means_last) ** 2) +aux_loss_coefficient * aux_loss
                return loss, {"losses/distill_mse_loss": loss}
            elif self.distill_loss == "MSE":
                student_means = center_dist.mean()
                loss = jnp.mean((student_means - teacher_means_last) ** 2)
                tmp_loss = loss
                loss = loss + aux_loss_coefficient * aux_loss
                loss = loss + ewc_penalty
                # if ewc_params is not None:
                #     jprint("Loss: {loss}; Aux loss: {aux_loss}; EWC penalty: {ewc_penalty}", 
                #         loss=tmp_loss, aux_loss=aux_loss, ewc_penalty=ewc_penalty
                #     )
                
                return loss, {
                    "losses/distill_mse_loss": loss,
                    "losses/ewc_penalty": ewc_penalty,
                }

        @jax.jit
        def distill_update_step(
            state: TrainState, batch: dict, ewc_params: dict = None
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch, ewc_params)
            state = state.apply_gradients(grads=grads)
            return state, loss, aux_info

        total_size = observations.shape[0]
    
        valid_starts = []
        for i in range(total_size - (self.seq_len +1)):
            if not dones[i:i+self.seq_len+1].any():
                valid_starts.append(i)
        valid_starts = np.array(valid_starts)

        steps_per_epoch = total_size // batch_size
        if steps_per_epoch == 0:
            steps_per_epoch = 1  # 至少一个步骤

        key, shuffle_key = jax.random.split(self.key)
        logs = defaultdict(list)

        for epoch in range(self.distill_epoch):
            perm = jax.random.permutation(shuffle_key, len(valid_starts))
            shuffled_starts = valid_starts[perm]
            epoch_loss = 0.0

            for step in range(0, len(shuffled_starts), batch_size):
                batch_indices = shuffled_starts[step:step+batch_size]
                batch_obs = np.stack([observations[i:i+self.seq_len+1] for i in batch_indices])
                batch_means = np.stack([teacher_means[i:i+self.seq_len+1] for i in batch_indices])
                batch_stds  = np.stack([teacher_stds[i:i+self.seq_len+1] for i in batch_indices])
                
                model_input_obs = batch_obs[:, :-1]
        
                # 学习目标是最后一个时间步

                batch = {
                    "observations": model_input_obs,
                    "action_means": batch_means,
                    "action_stds": batch_stds
                }
                
                distill_policy_state, loss, aux_info = distill_update_step(
                    distill_policy_state, batch, ewc_params
                )
                # print(aux_info)
                epoch_loss += loss.item()
                for k, v in aux_info.items():
                    logs[k].append(v)

            avg_loss = epoch_loss / max(1, len(shuffled_starts) // batch_size)
            logs["distill/loss"].append(avg_loss)

            if (epoch + 1) % max(1, self.distill_epoch // 10) == 0:
                print(f"Distillation Epoch {epoch + 1}/{self.distill_epoch}, Loss: {avg_loss:.6f}")


        updated_self = self.replace(
            policy=self.policy.replace(params=distill_policy_state.params), 
            key=key
        )

        # 8. 准备最终的日志
        final_logs = { "distill/loss": logs["distill/loss"][-1] }
        # print(final_logs)
        print("[Total",self.distill_epoch,"epoches]", final_logs)
        return updated_self, final_logs

    @staticmethod
    @jax.jit
    def _compute_ewc_penalty(
        current_params: FrozenDict, 
        old_params: FrozenDict, 
        fisher: FrozenDict, 
        lambda_ewc: float  # 正则化强度
    ) -> Float[Array, ""]:
        """计算EWC正则项"""
        def _single_param_penalty(current, old, fisher_val):
            return jnp.sum(fisher_val * (current - old) ** 2)
        
        penalties = jax.tree_map(_single_param_penalty, current_params, old_params, fisher)
        total_penalty = jax.tree_util.tree_reduce(lambda x, y: x + y, penalties)
        return 0.5 * lambda_ewc * total_penalty

    def compute_fisher_information(
        self, 
        dataset: dict[str, Array],
        num_samples: int = 1000,
        batch_size: int = 100,
    ) -> FrozenDict:
        """计算Fisher信息矩阵"""
        
        @jax.jit
        def fisher_loss_fn(params, batch):
            obs_batch = batch["observations"]
            teacher_means_batch = batch["action_means"]
            print(f"[Fisher] obs_batch shape: {obs_batch.shape}, teacher_means_batch shape: {teacher_means_batch.shape}")

            teacher_means_batch = jnp.squeeze(teacher_means_batch, axis=1)
            # teacher_means_batch = teacher_means_batch[:, -1]
            
            dist, aux_loss = self.policy.apply_fn(params, obs_batch)
            student_means = dist.mean()
            print(f"[Fisher] student_means shape: {student_means.shape}")
            loss = jnp.mean((student_means - teacher_means_batch) ** 2)
            return loss + 0.2 * aux_loss
        
        # 随机采样数据
        rng = jax.random.PRNGKey(42)
        dataset_size = dataset['observations'].shape[0]
        indices = jax.random.choice(
            rng, 
            dataset_size, 
            shape=(min(num_samples, dataset_size),), 
            replace=False
        )
        
        sampled_data = {
            k: v[indices] for k, v in dataset.items()
        }
        
        num_batches = (len(sampled_data['observations']) + batch_size - 1) // batch_size

        total_fisher = None
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, dataset_size)
            
            batch_data = {
                k: v[start_idx:end_idx] for k, v in sampled_data.items()
            }

            loss_and_grad_fn = jax.value_and_grad(fisher_loss_fn)
            loss, grads = loss_and_grad_fn(self.policy.params, batch_data)

            batch_fisher = jax.tree_map(lambda x: x**2, grads)

            if total_fisher is None:
                total_fisher = batch_fisher
            else:
                total_fisher = jax.tree_map(
                    lambda x, y: x + y, total_fisher, batch_fisher
                )

        # 平均并添加小常数
        total_fisher = jax.tree_map(
            lambda x: x / num_batches + 1e-8, total_fisher
        )
        
        return total_fisher



    @override
    def DTupdate(
        self,
        distillation_dataset: dict[str, Array],
        learning_rate: float = 3e-4,
        batch_size: int = 256,
    ) -> tuple[Self, LogDict]:
        observations = distillation_dataset["observations"]
        actions = distillation_dataset["action_means"] 
        teacher_stds = distillation_dataset["action_stds"]
        rewards = distillation_dataset["rewards"]
        dones = distillation_dataset["dones"] 

        # print("--- Data Statistics ---")
        # print(f"Actions | min: {actions.min():.2f}, max: {actions.max():.2f}, mean: {actions.mean():.2f}, std: {actions.std():.2f}")
        # print(f"States | min: {observations.min():.2f}, max: {observations.max():.2f}")
        # print(f"Rewards | min: {rewards.min():.2f}, max: {rewards.max():.2f}")
        # print("-" * 20)
        
        # --- 打印点 1: 打印原始数据形状 ---
        # print("--- 1. 原始数据形状 ---")
        # print(f"Observations shape: {observations.shape}")
        # print(f"Teacher Means shape: {teacher_means.shape}")
        # print(f"Teacher Stds shape: {teacher_stds.shape}")
        # print("-" * 20)

        distill_optimizer = optax.adam(learning_rate)
        distill_policy_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params=self.policy.params,
            tx=distill_optimizer,
        )
            
        @jax.jit
        def distill_loss_fn(center_params: FrozenDict, batch: dict) -> tuple[Float[Array, ""], dict]:
            states_batch = batch["states"]

            actions_batch = batch["actions"]
            rtg_batch = batch["returns_to_go"]
            timesteps_batch = batch["timesteps"]
            timesteps_batch = timesteps_batch.astype(jnp.int32)
            
            teacher_means_last = batch["target_actions"]
            teacher_means_last = jnp.squeeze(teacher_means_last, axis=1)
            states_batch = jnp.squeeze(states_batch, axis=2)
            if self.use_one_hot:
                states_batch = states_batch[:, :, :-self.test_envs]
            
            actions_batch = jnp.squeeze(actions_batch, axis=2)

            print("states_batch shape:", states_batch.shape)
            print("actions_batch shape:", actions_batch.shape)
            print("rtg_batch shape:", rtg_batch.shape)
            print("timesteps_batch shape:", timesteps_batch.shape)
            print("teacher_means_last shape:", teacher_means_last.shape)
            variables = {"params": center_params}
            rng = jax.random.PRNGKey(0) 
            _state_preds, action_preds, _return_preds = distill_policy_state.apply_fn(
                variables, 
                timesteps=timesteps_batch,
                states=states_batch,
                actions=actions_batch,
                returns_to_go=rtg_batch,
                rngs={"dropout": rng}
            )
            
            student_action_preds_last = action_preds[:, -1]

            loss = jnp.mean((student_action_preds_last - teacher_means_last) ** 2)
            return loss, {"losses/distill_mse_loss": loss}

        @jax.jit
        def distill_update_step(
            state: TrainState, batch: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            state = state.apply_gradients(grads=grads)
            return state, loss, aux_info

        total_size = observations.shape[0]
    
        valid_starts = []
        for i in range(total_size - (self.seq_len)):
            if not dones[i:i+self.seq_len].any():
                valid_starts.append(i)

        valid_starts = np.array(valid_starts)

        steps_per_epoch = total_size // batch_size
        if steps_per_epoch == 0:
            steps_per_epoch = 1  # 至少一个步骤

        key, shuffle_key = jax.random.split(self.key)
        logs = defaultdict(list)

        for epoch in range(self.distill_epoch):
            perm = jax.random.permutation(shuffle_key, len(valid_starts))
            shuffled_starts = valid_starts[perm]
            epoch_loss = 0.0

            for step in range(0, len(shuffled_starts), batch_size):
                batch_indices = shuffled_starts[step:step+batch_size]
                current_batch_size = len(batch_indices)
                
                batch_obs = np.stack([observations[i:i+self.seq_len] for i in batch_indices])
                batch_actions = np.stack([actions[i:i+self.seq_len] for i in batch_indices])
                batch_rewards = np.stack([rewards[i:i+self.seq_len] for i in batch_indices])

                batch_rtg = np.zeros_like(batch_rewards)
                for t in reversed(range(self.seq_len)):
                    next_rtg = batch_rtg[:, t + 1] if t < self.seq_len - 1 else 0
                    batch_rtg[:, t] = batch_rewards[:, t] + next_rtg
                
                batch_timesteps = np.tile(np.arange(self.seq_len), (current_batch_size, 1))

                target_actions = np.stack([actions[i+self.seq_len] for i in batch_indices])

                batch = {
                    "states": batch_obs,
                    "actions": batch_actions,
                    "returns_to_go": batch_rtg,
                    "timesteps": batch_timesteps,
                    "target_actions": target_actions
                }
                
                distill_policy_state, loss, aux_info = distill_update_step(
                    distill_policy_state, batch
                )
                # print(aux_info)
                epoch_loss += loss.item()
                for k, v in aux_info.items():
                    logs[k].append(v)

            avg_loss = epoch_loss / max(1, len(shuffled_starts) // batch_size)
            logs["distill/loss"].append(avg_loss)

            if (epoch + 1) % max(1, self.distill_epoch // 10) == 0:
                print(f"Distillation Epoch {epoch + 1}/{self.distill_epoch}, Loss: {avg_loss:.6f}")


        updated_self = self.replace(
            policy=self.policy.replace(params=distill_policy_state.params), 
            key=key
        )

        # 8. 准备最终的日志
        final_logs = { "distill/loss": logs["distill/loss"][-1] }
        # print(final_logs)
        print("[Total",self.distill_epoch,"epoches]", final_logs)
        return updated_self, final_logs