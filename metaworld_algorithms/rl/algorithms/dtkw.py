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
import copy
import dataclasses
from flax.core.frozen_dict import freeze, unfreeze
from flax.traverse_util import flatten_dict, unflatten_dict
from jaxtyping import Array, Float
from collections import deque
from functools import partial
import re
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from flax import struct
from flax.core import FrozenDict
from collections.abc import Callable
from trac_optimizer.experimental.jax.trac import start_trac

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
    DecisionTransformerConfig,
    SeqMOOREPolicyConfig,
)
from metaworld_algorithms.config.rl import AlgorithmConfig
from metaworld_algorithms.rl.networks import (
    DistillTransformerPolicy, 
    SeqTransformerPolicy,
    ContinuousActionPolicy,
    ContextTransformer,
    DecisionTransformer,
    SeqMOOREPolicy,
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
from metaworld_algorithms.nn.distributions import TanhMultivariateNormalDiag
from .base import OnPolicyAlgorithm


@jax.jit
def _sample_action(
    policy: TrainState, obs: Observation, key: PRNGKeyArray
) -> tuple[Float[Array, "... action_dim"], PRNGKeyArray]:
    dist: distrax.Distribution
    dist, _ = policy.apply_fn(policy.params, obs)
    key, action_key = jax.random.split(key)
    action = dist.sample(seed=action_key)
    return action, key

@jax.jit
def _eval_action(
    policy: TrainState, observation: Observation
) -> Float[Array, "... action_dim"]:
    dist: distrax.Distribution
    dist, _ = policy.apply_fn(policy.params, observation)
    action = dist.mode()
    return jnp.clip(action, -1.0, 1.0)
    # return action

# @jax.jit
def _eval_action_tanh(
    policy: TrainState, observation: Observation
) -> Float[Array, "... action_dim"]:
    dist: distrax.Distribution
    dist, _ = policy.apply_fn(policy.params, observation)
    assert isinstance(dist, TanhMultivariateNormalDiag), "Distribution is not TanhMultivariateNormalDiag"
    action = dist.mode()
    # base_dist = dist.distribution
    
    # # b. 获取 Tanh 之前的均值 (mean)
    # pre_tanh_mean = base_dist.mode()
    
    # # c. 手动应用 Tanh，这就是你的确定性动作
    # action = jnp.tanh(pre_tanh_mean)
    # print(action)
    return action


@jax.jit
def _eval_ct_action(
    policy: TrainState, observation: Observation, task_ids: jnp.ndarray
) -> Float[Array, "... action_dim"]:

    dist: distrax.Distribution
    action_preds, _ = policy.apply_fn(
        {"params": policy.params},
        x=observation,
        task_ids=task_ids,
    )    
    return action_preds.mode()
    
@jax.jit
def _eval_dt_action(
    policy: TrainState,
    states: Array,
    actions: Array,
) -> Float[Array, "... action_dim"]:
    
    rng = jax.random.PRNGKey(0)
    action_preds, _ = policy.apply_fn(
        {"params": policy.params},
        states=states,
        actions=actions,
    )
    return action_preds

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
    dist, _ = policy.apply_fn(policy.params, observation)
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
    dist, _ = policy.apply_fn(policy.params, observation)
    action, action_log_prob = dist.sample_and_log_prob(seed=action_key)
    value = value_function.apply_fn(value_function.params, observation)
    return action, action_log_prob, dist.mode(), dist.stddev(), value, key  # pyright: ignore[reportReturnType]

def _safe_square_grad(grads, params):
    # grads 可能包含 None（理论上 jax.grad 通常返回 arrays，但保险起见）
    def _sq(g, p):
        return jnp.square(jnp.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)) if g is not None else jnp.zeros_like(p)
    return jax.tree_map(_sq, grads, params)

# 递归实现 apply（简洁实现，递归遍历两棵树）
def _apply_mask_recursive(grads_node, mask_node):
    if isinstance(grads_node, dict):
        out = {}
        for key in grads_node:
            gchild = grads_node[key]
            mchild = mask_node.get(key, None) if isinstance(mask_node, dict) else None
            out[key] = _apply_mask_recursive(gchild, mchild)
        return out
    else:
        # leaf array
        g = grads_node
        if mask_node is None:
            return g
        else:
            return jnp.asarray(g) * jnp.asarray(mask_node)

def apply_mask_to_grads(self, grads: FrozenDict, mask_tree: FrozenDict):
    grads_un = unfreeze(grads)
    mask_un = unfreeze(mask_tree)
    masked_un = _apply_mask_recursive(grads_un, mask_un)
    return freeze(masked_un)

            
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
    use_one_hot: bool = False
    use_demo: bool = False
    use_action: bool = False
    use_te: bool = False
    moe_vis: bool = False
    use_tanh: bool = False
    te_len: int = 16
    use_trac: bool = False
        # TODO: other configs


class DTKW(OnPolicyAlgorithm[DTKWConfig]):
    """
    参数
    """
    policy: TrainState
    key: PRNGKeyArray
    DTKW_config_copy: DTKWConfig
    env_config_copy:  EnvConfig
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
    task_embed: List[dict] = struct.field(pytree_node=False)
    test_envs: int = struct.field(pytree_node=False)
    use_one_hot: bool = struct.field(pytree_node=False)
    use_action: bool =struct.field(pytree_node=False)
    use_demo : bool = struct.field(pytree_node=False)
    use_te : bool = struct.field(pytree_node=False)
    use_tanh : bool = struct.field(pytree_node=False)
    moe_vis: bool = struct.field(pytree_node=False)
    num_experts : int = struct.field(pytree_node=False)
    _param_mask: FrozenDict | None = struct.field(pytree_node=False)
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
            if config.use_action == True:
                print("use action input")
                dummy_obs = jnp.concatenate([dummy_obs, dummy_action], axis=-1)
            if config.use_te == True:
                print("use task embed")
                dummy_obs = jnp.concatenate([dummy_obs, jnp.zeros((config.num_tasks,config.te_len))], axis=-1)
            # print(dummy_obs.shape)
        elif isinstance(config.policy_config, SeqMOOREPolicyConfig):
            policy_net = SeqMOOREPolicy(
                action_dim=env_config.action_space.shape[0],
                config = config.policy_config,
                hidden_dim=config.hidden_size,
                seq_len = config.seq_len,
            )
            if config.use_te == True:
                print("use task embed")
                dummy_obs = jnp.concatenate([dummy_obs, jnp.zeros((config.num_tasks,config.te_len))], axis=-1)
            # print(dummy_obs.shape)
        elif isinstance(config.policy_config, ContextTransformerConfig):
            policy_net = ContextTransformer(
                    action_dim=env_config.action_space.shape[0],
                    config=config.policy_config,
                    hidden_dim=config.hidden_size,
                    seq_len=config.seq_len,
                    max_num_tasks=config.num_tasks,  # 根据你的配置调整
                )
            batch_size = 128
            context_len = config.policy_config.context_len
            state_dim = env_config.observation_space.shape[0]
            # 创建 task_ids 的dummy输入

            dummy_task_ids = jnp.zeros((batch_size,), dtype=jnp.int32)
            if config.use_te:
                print("using task embed")
                dummy_states = jnp.zeros((batch_size, context_len, state_dim + config.te_len), dtype=jnp.float32)
            else:
                dummy_states = jnp.zeros((batch_size, context_len, state_dim), dtype=jnp.float32)
            
            # 初始化参数（注意：ContextTransformer需要task_ids作为输入）
            params = policy_net.init(
                policy_init_key,
                x=dummy_states,
                task_ids=dummy_task_ids,
            )['params']

            optimizer = optax.adam(learning_rate=config.learning_rate)
            if config.use_trac:
                optimizer = start_trac(optimizer)

            policy = TrainState.create(
                apply_fn=policy_net.apply,
                params=params,
                tx=optimizer,
            )
        elif isinstance(config.policy_config, DecisionTransformerConfig):
            policy_net = DecisionTransformer(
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
            params = policy_net.init(
                policy_init_key,
                states=dummy_states,
                actions=dummy_actions,
            )['params']
            optimizer = optax.adam(learning_rate=config.learning_rate)
            if config.use_trac:
                optimizer = start_trac(optimizer)

            policy = TrainState.create(
                apply_fn=policy_net.apply,
                params=params,
                tx=optimizer,
            )
        elseoptimizer = optax.adam(learning_rate=config.learning_rate)
            if config.use_trac:
                optimizer = start_trac(optimizer)

            policy = TrainState.create(
                apply_fn=policy_net.apply,
                params=policy_net.init(policy_init_key, dummy_obs),
                tx=optimizerrConfig) and not isinstance(config.policy_config, DecisionTransformerConfig):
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
            DTKW_config_copy=config,
            env_config_copy=env_config,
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
            use_te = config.use_te,
            policy_kind = type(policy_net).__name__,
            task_embed = None,
            demo_data = None,
            moe_vis = config.moe_vis,
            use_tanh = config.use_tanh,
            num_experts = config.policy_config.network_config.num_experts,
            _param_mask = None,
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

        if self.policy_kind == "DecisionTransformer":
            num_envs = self.stats['current_test_envs']
            seq_len = self.seq_len
            act_dim = 4
            target_return = 180
            # print("obs",observations.shape)
            # print("state_dim",observations.shape[-1] - self.stats['current_test_envs'])
            if self.use_one_hot:
                state_dim = observations.shape[-1] - self.stats['current_test_envs']
                observations = observations[:,:-self.stats['current_test_envs']]
            else:
                state_dim = observations.shape[-1]
            self.stats['count'] += 1

            # 默认初始 action 为 0
            if 'last_action' not in self.stats or self.stats['last_action'].shape[0] != num_envs:
                self.stats['last_action'] = np.zeros((num_envs, act_dim))

            # print(self.stats['last_action'].shape,num_envs)
            
            # 1️⃣ 先把当前 observation 存进去
            for i in range(num_envs):
                # print(self.stats['last_action'].shape)
                # print(len(self.action_histories))
                self.state_histories[i].append(observations[i])
                self.action_histories[i].append(self.stats['last_action'][i])

            # 2️⃣ 构造输入 batch
            states = np.zeros((num_envs, seq_len, state_dim))
            actions = np.zeros((num_envs, seq_len, act_dim))

            for i in range(num_envs):
                s_hist = list(self.state_histories[i])
                a_hist = list(self.action_histories[i])

                pad_s = seq_len - len(s_hist)
                pad_a = seq_len - len(a_hist)

                states[i] = np.concatenate([np.zeros((pad_s, state_dim)), np.array(s_hist)], axis=0)
                actions[i] = np.concatenate([np.zeros((pad_a, act_dim)), np.array(a_hist)], axis=0)

            # 3️⃣ 调用模型预测
            pred_action = np.asarray(
                _eval_dt_action(
                    self.policy,
                    states=jnp.asarray(states),
                    actions=jnp.asarray(actions),
                )
            )

            # 4️⃣ 更新 last_action
            self.stats['last_action'] = pred_action
            return pred_action
        
        
        elif self.policy_kind != "SeqTransformerPolicy" and self.policy_kind != "SeqMOOREPolicy" and self.policy_kind != "ContextTransformer":
            # print("isn't a sequential model, use normal eval")
            return jax.device_get(_eval_action(self.policy, observations))
        
        # === FOR SEQ TRANFORMER ===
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
        if self.use_te:
            processed_observations = []
            for i in range(self.stats['current_test_envs']):
                if self.task_embed:
                    # print("eval_action: concat task embed")
                    te_vector = np.array(self.task_embed[i])
                    concatenated_obs = np.concatenate([te_vector,observations[i]], axis=-1)
                else:
                    # print("eval_action: ERROR! No task embed")
                    te_vector = np.zeros((16,), dtype=observations.dtype)
                    concatenated_obs = np.concatenate([te_vector,observations[i]], axis=-1)
                processed_observations.append(concatenated_obs)

            observations = np.array(processed_observations) 


        # print("Current eval observations shape:", observations.shape)

        
        # observations 的形状是 (num_envs, obs_dim)
        # 1. 更新所有环境的历史记录
        for i in range(self.stats['current_test_envs']): 
            
            if len(self.histories[i]) == 0 and self.use_demo:
                demo_obs = np.array(self.demo_data[i]['observations'])
                # print(demo_obs.shape)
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
        # print(model_input.shape)

        if self.policy_kind == "ContextTransformer":
            # 为每个环境分配 task id，形状为 (batch,)
            num_envs = int(self.stats['current_test_envs'])
            task_ids = jnp.arange(num_envs, dtype=jnp.int32)
            # print(task_ids.shape)
            # 调用 ContextTransformer 的 apply_fn 获取动作预测（返回值通常是 (action_preds, aux_info)）
            action_preds = _eval_ct_action(self.policy, model_input, task_ids)
            actions_np = jax.device_get(action_preds)
            self.stats['last_action'] = actions_np
            return actions_np
        
        if self.use_tanh:
            actions = _eval_action_tanh(self.policy, model_input)
        else:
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
        if self.DTKW_config_copy.use_trac:
            distill_optimizer = start_trac(distill_optimizer)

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
            action_dist, _ = self.policy.apply_fn(
                self.policy.params,
                obs,
            )

            # 3. 从分布中获取概率最高的动作（即均值/众数），这是一个确定性操作
            action_jax = action_dist.mode()

            action_mean = action_dist.mode()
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
        current_name: str = "",
        isSeq : bool = False,
        num_episodes : int = 3
    ):
        # wandb.init(
        #     project="metaworld",
        #     entity="biolbe041230-zhejiang-university",
        #     name=name,
        # )
        # task_names = envs.get_attr("task_name")
        # for task_name in task_names:
        #     print(task_name)
        if env_config.env_id != "custom-mt-envs":
            self.stats['current_test_envs'] = int(re.search(r"\d+", env_config.env_id).group())
        else:
            self.stats['current_test_envs'] = len(env_config.envs_list)
            print(self.stats['current_test_envs'])
            print(env_config.env_id)
            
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

        return mean_success_per_task


    def Sequpdate(
        self,
        distillation_dataset: dict[str, Array],
        learning_rate: float = 3e-4,
        batch_size: int = 256,
        ewc_params: dict = None,
        attn_weights: dict = None,
        old_apply_fn: Callable = None,
        replay_dataset: List[dict[str, Array]] | None = None,
        old_params: FrozenDict = None,
        gating_buffer: dict[str, Array] | None = None
    ) -> tuple[Self, LogDict]:
        observations = distillation_dataset["observations"]
        teacher_means = distillation_dataset["action_means"] 
        teacher_stds = distillation_dataset["action_stds"]
        dones = distillation_dataset["dones"] 
        task_ids = distillation_dataset["task_id"]

        if attn_weights is None and replay_dataset is not None:
            # use all data of replay buffer, concat to dataset
            print("[Sequpdate] No attention weights provided, using all replay data.")
            observations = jnp.concatenate([observations] + [d["observations"] for d in replay_dataset.values()], axis=0)
            teacher_means = jnp.concatenate([teacher_means] + [d["action_means"] for d in replay_dataset.values()], axis=0)
            teacher_stds = jnp.concatenate([teacher_stds] + [d["action_stds"] for d in replay_dataset.values()], axis=0)
            dones = jnp.concatenate([dones] + [d["dones"] for d in replay_dataset.values()], axis=0)
            task_ids = jnp.concatenate([task_ids] + [d["task_id"] for d in replay_dataset.values()], axis=0)
            print(f"[Sequpdate] New dataset size: {observations.shape[0]} samples.")


        if "difficulty" in self.stats and self.stats["difficulty"]:
            difficulty_array = jnp.array(
            [self.stats["difficulty"][k] for k in sorted(self.stats["difficulty"].keys())]
            )
        else:
            difficulty_array = jnp.ones((self.num_tasks,), dtype=jnp.float32)

        if 'dropout_key' not in self.stats:
            self.stats['dropout_key'] = jax.random.PRNGKey(42)

        if 'aux_loss_coef' not in self.stats:
            self.stats['aux_loss_coef'] = 0.01

        if 'reg_loss_coef' not in self.stats:
            self.stats['reg_loss_coef'] = 0.00001
        # --- 打印点 1: 打印原始数据形状 ---
        # print("--- 1. 原始数据形状 ---")
        # print(f"Observations shape: {observations.shape}")
        # print(f"Teacher Means shape: {teacher_means.shape}")
        # print(f"Teacher Stds shape: {teacher_stds.shape}")
        # print("-" * 20)

        #
        distill_optimizer = optax.adamw(
            learning_rate=learning_rate,
            weight_decay=1e-4
        )
        if self.DTKW_config_copy.use_trac:
            print("Using TRAC optimizer for Sequpdate")
            distill_optimizer = start_trac(distill_optimizer)

        distill_policy_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params=self.policy.params,
            tx=distill_optimizer,
        )

        @jax.jit
        def distill_loss_fn(center_params: FrozenDict, batch: dict, ewc_params: dict = None) -> tuple[Float[Array, ""], dict]:
            obs_batch = batch["observations"]
            id_batch = batch["ids"]
            # print("id batch",id_batch.shape)
            teacher_means_batch = batch["action_means"]
            teacher_stds_batch = batch["action_stds"]

            obs_batch = jnp.squeeze(obs_batch, axis=2)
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
            rngs = {'dropout': self.stats['dropout_key']}
            center_dist, aux_info = distill_policy_state.apply_fn(center_params, obs_batch, deterministic = False,rngs=rngs)
            aux_loss = aux_info.get("aux_loss", 0.0)
            expert_assign = aux_info.get("expert_assignments", None)
            expert_weight = aux_info.get("expert_weights", None)
            aux_loss_coefficient = jnp.maximum(0.0001, self.stats['aux_loss_coef'] - (jnp.array(self.stats.get('round_step', 0)) * 0.05 / 1000))
            # aux_loss_coefficient = 0.01
            
            # 计算EWC正则项
            ewc_penalty = 0.0
            if ewc_params is not None:
                # Inline penalty computation (no separate grad)
                def single_penalty(c, o, f):
                    delta = jnp.clip(c - o, -1e3, 1e3)
                    return jnp.sum(f * (delta ** 2))  # Clip delta/f if needed: jnp.clip(delta, -10, 10)

                penalties = jax.tree_map(single_penalty, center_params, old_params, ewc_params['estimated_fisher'])
                ewc_penalty = ewc_params['lambda'] * jax.tree_util.tree_reduce(jnp.add, penalties)
                ewc_penalty = jnp.nan_to_num(ewc_penalty, nan=0.0, posinf=1e6)  # Guard inf penalty

            # if self.use_tanh:
            #     center_dist = center_dist.distribution

            if self.distill_loss == "KL":
                # print(f"[Sequpdate] teacher dist: {teacher_means_last.shape}, student dist: {center_dist.mean().shape}")
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc= teacher_means_last, scale_diag= teacher_stds_last
                )
                
                kl_loss = jnp.mean(distrax.Distribution.kl_divergence(center_dist, teacher_dist))
                # if ewc_params is not None:
                #     jprint("[Sequpdate] KL Loss: {kl_loss}; Aux Loss: {aux_loss}; EWC Penalty: {ewc_penalty}",
                #         kl_loss=kl_loss, aux_loss=aux_loss, ewc_penalty=ewc_penalty)

                loss = kl_loss + aux_loss * aux_loss_coefficient
                loss = loss + ewc_penalty

                return loss, {
                    "losses/distill_kl_loss": kl_loss, 
                    "losses/aux_loss": aux_loss * aux_loss_coefficient,
                    "losses/ewc_penalty": ewc_penalty,
                    "expert_assign": (expert_assign, expert_weight),
                }
            elif self.distill_loss == "pureMSE":
                student_means = center_dist.mode()
                loss = jnp.mean((student_means - teacher_means_last) ** 2) + aux_loss_coefficient * aux_loss
                return loss, {"losses/distill_mse_loss": loss, "losses/aux_loss": aux_loss * aux_loss_coefficient, "expert_assign": (expert_assign, expert_weight)}
            elif self.distill_loss == "gatingRegMSE":
                # 基于 pureMSE + gating buffer 正则化
                student_means = center_dist.mode()
                mse_loss = jnp.mean((student_means - teacher_means_last) ** 2)
                # Gating 正则化损失

                gating_reg_loss = 0.0
                if "gating_targets" in batch and batch["gating_targets"] is not None:
                    gating_obs = batch["gating_obs"]

                    gating_student_dist, gating_aux_info = distill_policy_state.apply_fn(center_params, gating_obs, deterministic = True,rngs=rngs)
                    gating_expert_assign = gating_aux_info.get("expert_assignments", None)
                    gating_expert_weight = gating_aux_info.get("expert_weights", None)

                    # expert_weight shape: (num_layers, batch, seq_len, topk)
                    # expert_assign shape: (num_layers, batch, seq_len, topk)
                    # gating_targets shape: (batch, num_layers, seq_len, num_experts)
                    gating_targets = batch["gating_targets"]
                    num_layers = gating_expert_weight.shape[0]
                    num_experts = gating_targets.shape[-1]
                    batch_sz = gating_expert_weight.shape[1]
                    seq_l = gating_expert_weight.shape[2]
                    
                    for layer_idx in range(num_layers):
                        # 1. 将当前模型的 top-k 权重转换为完整的 gate scores 向量
                        # 初始化全零向量 (batch, seq_len, num_experts)
                        current_full_scores = jnp.zeros((batch_sz, seq_l, num_experts))
                        
                        # 获取当前层的 indices 和 weights
                        layer_indices = gating_expert_assign[layer_idx]  # (batch, seq_len, topk)
                        layer_weights = gating_expert_weight[layer_idx]  # (batch, seq_len, topk)
                        
                        # 使用 scatter_nd 或者 at[].set() 来填充
                        # 为了使用 at[].set，我们需要构造索引
                        # 索引形状需要是 (batch * seq_len * topk, 3) -> (b, s, expert_idx)
                        
                        # 构造 batch 索引
                        b_idx = jnp.arange(batch_sz)[:, None, None]
                        b_idx = jnp.broadcast_to(b_idx, layer_indices.shape)
                        
                        # 构造 seq 索引
                        s_idx = jnp.arange(seq_l)[None, :, None]
                        s_idx = jnp.broadcast_to(s_idx, layer_indices.shape)
                        
                        # 组合索引: (batch, seq_len, topk, 3)
                        # indices = jnp.stack([b_idx, s_idx, layer_indices], axis=-1)
                        
                        # 填充值
                        current_full_scores = current_full_scores.at[b_idx, s_idx, layer_indices].set(layer_weights)
                        
                        # 2. 获取目标 gate scores
                        target_scores = gating_targets[:, layer_idx]  # (batch, seq_len, num_experts)
                        
  
                        # 3. 计算 MSE
                        layer_gating_loss = jnp.mean((current_full_scores - target_scores) ** 2)
                        gating_reg_loss += layer_gating_loss
                    
                    gating_reg_loss = gating_reg_loss / num_layers
                
                gating_reg_coef = self.stats.get('gating_reg_coef', 4)
                total_loss = mse_loss + aux_loss_coefficient * aux_loss + gating_reg_coef * gating_reg_loss
                
                return total_loss, {
                    "losses/distill_mse_loss": mse_loss,
                    "losses/aux_loss": aux_loss * aux_loss_coefficient,
                    "losses/gating_reg_loss": gating_reg_loss * gating_reg_coef,
                    "expert_assign": (expert_assign, expert_weight)
                }
            elif self.distill_loss == "RegKL":
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc= teacher_means_last, scale_diag= teacher_stds_last
                )
                
                kl_loss = jnp.mean(distrax.Distribution.kl_divergence(center_dist, teacher_dist))
                
                reg_kl_loss = 0.1
                if old_params is not None:
                    frozen_old_params = jax.lax.stop_gradient(old_params)
                    print("has old ones")
                    old_dist, _ = old_apply_fn(frozen_old_params, obs_batch, deterministic=False, rngs=rngs)                    
                    # 计算 KL(Old || New) 
                    # 含义：在旧模型认为概率高的地方，新模型概率也要高 -> 保持记忆
                    kl_values = distrax.Distribution.kl_divergence(old_dist, center_dist)
                    # print(f"[RegMSE] KL values: {kl_values}")
                    reg_kl_loss = jnp.mean(kl_values)

                reg_coef = self.stats['reg_loss_coef']
                total_loss = kl_loss + (aux_loss * aux_loss_coefficient) + (reg_kl_loss * reg_coef)

                return total_loss, {
                    "losses/distill_kl_loss": kl_loss,
                    "losses/reg_kl_loss": reg_kl_loss,
                    "losses/aux_loss": aux_loss * aux_loss_coefficient,
                    "expert_assign": (expert_assign, expert_weight)
                }
            elif self.distill_loss == "weightedMSE":
                student_means = center_dist.mode()
                ids = id_batch[:, -1].astype(jnp.int32)
                difficulties = difficulty_array[ids]
                coeffs = jnp.expand_dims(difficulties, axis=-1)
                # jax.debug.print("\n=== weightedMSE debug ===")
                # jax.debug.print("first ids: {x}", x=ids[:10])
                # jax.debug.print("difficulties for those ids: {x}", x=difficulties[:10])
                # jax.debug.print("coeffs for those samples: {x}", x=coeffs[:10])
                # jax.debug.print("==========================\n")
                # weight each squared error term by the per-sample coefficient
                loss = jnp.mean(coeffs * (student_means - teacher_means_last) ** 2) + aux_loss_coefficient * aux_loss
                return loss, {"losses/distill_mse_loss": loss,"losses/aux_loss": aux_loss * aux_loss_coefficient, "expert_assign": (expert_assign, expert_weight)}
            
            elif self.distill_loss == "MSE":
                student_means = center_dist.mode()
                loss = jnp.mean((student_means - teacher_means_last) ** 2)
                tmp_loss = loss
                loss = loss + aux_loss_coefficient * aux_loss
                loss = loss + ewc_penalty
                # if ewc_params is not None:
                #     jprint("Loss: {loss}; Aux loss: {aux_loss}; EWC penalty: {ewc_penalty}", 
                #         loss=tmp_loss, aux_loss=aux_loss, ewc_penalty=ewc_penalty
                #     )
                
                return loss, {
                    "losses/distill_mse_loss": tmp_loss,
                    "losses/aux_loss": aux_loss * aux_loss_coefficient,
                    "losses/ewc_penalty": ewc_penalty,
                    "expert_assign": (expert_assign, expert_weight),
                }         

        # 获取 param_mask（在 JIT 外部）
        param_mask = getattr(self, "_param_mask", None)
        
        if param_mask is not None:
            print("[Sequpdate] Using param_mask for gradient masking (freezing old experts/shared layers).")
            @jax.jit
            def distill_update_step(
                state: TrainState, batch: dict, mask: FrozenDict, ewc_params: dict = None
            ) -> tuple[TrainState, Float[Array, ""], dict]:
                loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
                (loss, aux_info), grads = loss_and_grad_fn(state.params, batch, ewc_params)
                # 应用 mask：mask=0 的位置梯度为 0（冻结）
                grads = jax.tree_map(lambda g, m: g * m, grads, mask)
                state = state.apply_gradients(grads=grads)
                return state, loss, aux_info, aux_info["expert_assign"]
        else:
            @jax.jit
            def distill_update_step(
                state: TrainState, batch: dict, mask: FrozenDict = None, ewc_params: dict = None
            ) -> tuple[TrainState, Float[Array, ""], dict]:
                loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
                (loss, aux_info), grads = loss_and_grad_fn(state.params, batch, ewc_params)
                state = state.apply_gradients(grads=grads)
                return state, loss, aux_info, aux_info["expert_assign"]

        total_size = observations.shape[0]

        valid_starts = []
        for i in range(total_size - (self.seq_len +1)):
            if not dones[i:i+self.seq_len+1].any():
                valid_starts.append(i)
        valid_starts = np.array(valid_starts)

        if attn_weights is not None and attn_weights['curr_weight'] < 1.0:
            replay_valid_start, replay_size = self.get_flatten_valid_starts(
                len(valid_starts), attn_weights, replay_dataset
            )
            replay_valid_start = np.array(replay_valid_start)
            replay_indices = np.arange(len(replay_valid_start))

            curr_valid_start_size = len(valid_starts) - replay_size
            replay_batch_size = int((1.0-attn_weights['curr_weight']) * batch_size)
            batch_size = batch_size - replay_batch_size
            print(f"[Sequpdate] Using replay: current_size={curr_valid_start_size}, replay_size={replay_size}")
            print(f"[Sequpdate] For each step: current_batch={batch_size}, replay_batch={replay_batch_size}")
            print(f"[Sequpdate] Origin valid starts: {len(valid_starts)}, replay valid starts: {len(replay_valid_start)}")


        key, shuffle_key = jax.random.split(self.key)
        logs = defaultdict(list)


        for epoch in range(self.distill_epoch):
            if attn_weights is not None and attn_weights['curr_weight'] < 1.0:
                shuffled_starts = jax.random.choice(shuffle_key, valid_starts, (curr_valid_start_size,))
                replay_shuffled_indices = jax.random.choice(shuffle_key, replay_indices, (replay_size,))
                replay_shuffled_starts = [replay_valid_start[i] for i in replay_shuffled_indices]
                # print(f"[Epoch {epoch+1}] Current valid starts size: {len(shuffled_starts)}, Replay valid starts size: {len(replay_shuffled_starts)}")
            else:
                perm = jax.random.permutation(shuffle_key, len(valid_starts))
                shuffled_starts = valid_starts[perm]
                # print(f"[Epoch {epoch+1}] Valid starts size: {len(shuffled_starts)}")

            epoch_loss = 0.0
            epoch_raw = 0.0; epoch_aux = 0.0; epoch_ewc = 0.0 ;epoch_reg = 0.0
            step_per_epoch = max(1, len(shuffled_starts) // batch_size)

            for i in range(step_per_epoch):
                step = i * batch_size
                batch_indices = shuffled_starts[step:step+batch_size]
                batch_obs = np.stack([observations[i:i+self.seq_len+1] for i in batch_indices])
                batch_means = np.stack([teacher_means[i:i+self.seq_len+1] for i in batch_indices])
                batch_stds  = np.stack([teacher_stds[i:i+self.seq_len+1] for i in batch_indices])
                batch_id = np.stack([task_ids[i:i+self.seq_len] for i in batch_indices])
                
                # print(batch_id.shape)
                dropout_key, new_dropout_key = jax.random.split(self.stats['dropout_key'])

                # 学习目标是最后一个时间步
                model_input_obs = batch_obs[:, :-1]
                
                batch = {
                    "observations": model_input_obs,
                    "action_means": batch_means,
                    "action_stds": batch_stds,
                    "ids": batch_id,
                    "gating_targets": None
                }
                
                # 如果有 gating_buffer，从中采样并添加到 batch
                if gating_buffer is not None and self.distill_loss == "gatingRegMSE":
                    gating_obs = gating_buffer["observations"]
                    gating_scores = gating_buffer["gate_scores"]  # (N, num_layers, seq_len, num_experts)
                    
                    # 随机采样 batch_size 个 gating 样本
                    gating_indices = np.random.choice(len(gating_obs), size=min(batch_size, len(gating_obs)), replace=False)
                    batch["gating_obs"] = gating_obs[gating_indices]
                    batch["gating_targets"] = gating_scores[gating_indices]

                if attn_weights is not None and attn_weights['curr_weight'] < 1.0:
                    replay_step = i * replay_batch_size
                    replay_batch_indices = replay_shuffled_starts[replay_step:replay_step+replay_batch_size]
                    
                    if len(replay_batch_indices) > 0:
                        if len(replay_batch_indices) < replay_batch_size:
                            print(f"\033[33mNot enough replay samples for this batch at step {i}.\033[0m")
                        replay_batch_obs = np.stack([replay_dataset[i]['observations'][int(j):int(j)+self.seq_len+1] for i,j in replay_batch_indices])
                        replay_batch_obs = replay_batch_obs[:, :-1]
                        replay_batch = {
                            "observations": replay_batch_obs,
                            "action_means": np.stack([replay_dataset[i]['action_means'][int(j):int(j)+self.seq_len+1] for i,j in replay_batch_indices]),
                            "action_stds": np.stack([replay_dataset[i]['action_stds'][int(j):int(j)+self.seq_len+1] for i,j in replay_batch_indices]),
                            "ids": np.stack([replay_dataset[i]['task_id'][int(j):int(j)+self.seq_len] for i,j in replay_batch_indices])
                        }

                        # 合并当前 batch 和 replay batch
                        batch = {
                            key: jnp.concatenate([batch[key], replay_batch[key]], axis=0)
                            for key in batch.keys()
                        }

                if 'step' not in self.stats:
                    self.stats['step'] = 0
                if 'round_step' not in self.stats:
                    self.stats['round_step'] = 0

                # start_tmp = time.time()
                distill_policy_state, loss, aux_info, (expert_assign, expert_weight) = distill_update_step(
                    distill_policy_state, batch, param_mask, ewc_params
                )
                # if epoch == 0:
                #     print(f"[Sequpdate] Step {i+1}/{step_per_epoch} took {time.time() - start_tmp:.4f} seconds.")

                if self.moe_vis:
                    self.log_expert_usage(expert_assign, expert_weight, batch_id, self.stats['step'])

                self.stats['step'] += 1
                self.stats['round_step'] += 1
                self.stats['dropout_key'] = new_dropout_key
                
                # if ewc_params is not None:
                batch_raw = 0.0
                batch_gating_reg = 0.0
                if self.distill_loss == "KL":
                    batch_raw = aux_info.get("losses/distill_kl_loss", 0)  # 从 distill_loss_fn aux
                elif self.distill_loss == "RegKL":
                    batch_raw = aux_info.get("losses/distill_kl_loss", 0)
                    batch_reg = aux_info.get("losses/reg_kl_loss", 0)
                    epoch_reg += batch_reg
                elif self.distill_loss == "MSE" or self.distill_loss == "pureMSE" or self.distill_loss == "weightedMSE":
                    batch_raw = aux_info.get("losses/distill_mse_loss", 0)
                elif self.distill_loss == "gatingRegMSE":
                    batch_raw = aux_info.get("losses/distill_mse_loss", 0)
                    batch_gating_reg = aux_info.get("losses/gating_reg_loss", 0)
                    epoch_reg += batch_gating_reg
                batch_aux = aux_info.get("losses/aux_loss", 0)
                batch_ewc = aux_info.get("losses/ewc_penalty", 0)
                epoch_raw += batch_raw; epoch_aux += batch_aux; epoch_ewc += batch_ewc

                epoch_loss += loss.item()
                for k, v in aux_info.items():
                    logs[k].append(v)

            avg_loss = epoch_loss / max(1, len(shuffled_starts) // batch_size)
            logs["distill/loss"].append(avg_loss)


            # if ewc_params is not None:
            epoch_avg_loss = epoch_raw / max(1, len(shuffled_starts) // batch_size)
            epoch_avg_aux = epoch_aux / max(1, len(shuffled_starts) // batch_size)
            epoch_avg_ewc = epoch_ewc / max(1, len(shuffled_starts) // batch_size)
            
            log_str = f"[Epoch {epoch + 1}] {self.distill_loss}: {epoch_avg_loss:.6f}, Aux: {epoch_avg_aux:.6f}, EWC: {epoch_avg_ewc:.6f}"
            
            if self.distill_loss == "RegKL":
                epoch_avg_reg = epoch_reg / max(1, len(shuffled_starts) // batch_size)
                log_str += f", KL_Reg_loss: {epoch_avg_reg:.6f}"
            elif self.distill_loss == "gatingRegMSE":
                epoch_avg_reg = epoch_reg / max(1, len(shuffled_starts) // batch_size)
                log_str += f", GatingReg: {epoch_avg_reg:.6f}"
            
            print(log_str)

            # # FIXME: 尝试动态调整EWC lambda
            # if ewc_params is not None:
            #     if epoch_avg_ewc < 0.01 * epoch_avg_loss:
            #         ewc_params['lambda'] *= 1.1
            #         print(f"  Increasing EWC lambda to {ewc_params['lambda']:.6f}")
            #     elif epoch_avg_ewc > 1.0 * epoch_avg_loss:
            #         ewc_params['lambda'] *= 0.9
            #         print(f"  Decreasing EWC lambda to {ewc_params['lambda']:.6f}")

            # if (epoch + 1) % max(1, self.distill_epoch // 10) == 0:
                # print(f"Distillation Epoch {epoch + 1}/{self.distill_epoch}, Loss: {avg_loss:.6f}")


        updated_self = self.replace(
            policy=self.policy.replace(params=distill_policy_state.params), 
            key=key
        )

        # 8. 准备最终的日志
        final_logs = { "distill/loss": logs["distill/loss"][-1] }
        # print(final_logs)
        print("[Total",self.distill_epoch,"epoches]", final_logs)
        return updated_self, final_logs


    def compute_fisher_diagonal(
        self,
        replay_dataset: dict[str, Array],
        batch_size: int = 32,
        max_total_samples: int | None = None
    ) -> FrozenDict:
        key, fisher_key = jax.random.split(self.key)
        params = self.policy.params
        apply_fn = self.policy.apply_fn

        fisher_sum = jax.tree_map(jnp.zeros_like, params)
        total_examples = 0

        # nll and grad function per batch
        def batch_nll(params_local, obs_batch, target_means):
            dist, _ = apply_fn(params_local, obs_batch, deterministic=True)
            student_means = dist.mode()
            nll = -jnp.mean(dist.log_prob(target_means))
            return nll

        # grad 函数：对 params 求 batch nll 的 grad
        batch_grad_fn = jax.jit(jax.grad(batch_nll))

        valid_starts = []
        observations = replay_dataset['observations']
        action_means = replay_dataset['action_means']
        print(f"[Fisher] obs shape: {observations.shape}, action_means shape: {action_means.shape}")
        dones = replay_dataset['dones']
        for i in range(len(dones) - (self.seq_len +1)):
            if not dones[i:i+self.seq_len+1].any():
                valid_starts.append(i)
        valid_starts = np.array(valid_starts)

        # 以 num_batches * batch_size 为目标上限（但尊重每 episode 的可用起点）
        # 计算 num_batches（如果 max_total_samples 未指定，按完整覆盖 valid_starts）
        if max_total_samples is not None:
            num_batches = max(1, int(max_total_samples // batch_size))
        else:
            num_batches = max(1, len(valid_starts) // batch_size)
        print(f"[Fisher] {len(valid_starts)} valid sequences, forming {num_batches} batches of size {batch_size}.")
        permuted_indices = jax.random.permutation(fisher_key, len(valid_starts))
        for b in range(num_batches):
            batch_idx = permuted_indices[b * batch_size:(b + 1) * batch_size]
            if len(batch_idx) == 0:
                break
            
            batch_obs_list = []
            batch_targets_list = []
            for idx in batch_idx:
                i = int(valid_starts[int(idx)])
                seq_obs = observations[i:i + self.seq_len]        # shape (seq_len, 1, feat)
                target = action_means[i + self.seq_len]           # shape (1, action_dim)

                # 去掉中间的维度：使 model_input shape -> (seq_len, feat)
                # 对 target 也 squeeze -> (action_dim,)
                seq_obs_squeezed = np.squeeze(seq_obs, axis=1)   # (seq_len, feat)
                target_squeezed = np.squeeze(target, axis=0)     # (action_dim,)

                batch_obs_list.append(seq_obs_squeezed)
                batch_targets_list.append(target_squeezed)

            # 最终堆叠成 (B, seq_len, feat) 和 (B, action_dim)
            batch_obs = jnp.array(np.stack(batch_obs_list).astype(np.float32))
            batch_targets = jnp.array(np.stack(batch_targets_list).astype(np.float32))

            # 计算梯度并累计 squared grads
            grads = batch_grad_fn(params, batch_obs, batch_targets)
            sq_grads = _safe_square_grad(grads, params)
            fisher_sum = jax.tree_map(lambda a, b: a + b, fisher_sum, sq_grads)
            total_examples += batch_obs.shape[0]

            if max_total_samples is not None and total_examples >= max_total_samples:
                break

        # 归一化并做数值保护
        estimated_fisher = jax.tree_map(lambda x: x / float(max(1, total_examples)), fisher_sum)
        # 防止过小和过大
        estimated_fisher = jax.tree_map(lambda x: jnp.clip(x, 1e-8, 1e6), estimated_fisher)

        return estimated_fisher


    @override
    def CTupdate(
        self,
        distillation_dataset: dict[str, Array],
        learning_rate: float = 3e-4,
        batch_size: int = 256,
        use_cbp: bool = True,  # 新增：是否启用 CBP
    ) -> tuple[Self, LogDict]:
        observations = distillation_dataset["observations"]
        teacher_means = distillation_dataset["action_means"] 
        teacher_stds = distillation_dataset["action_stds"]
        dones = distillation_dataset["dones"] 
        task_ids = distillation_dataset["task_id"]

        if "difficulty" in self.stats and self.stats["difficulty"]:
            difficulty_array = jnp.array(
            [self.stats["difficulty"][k] for k in sorted(self.stats["difficulty"].keys())]
            )
        else:
            difficulty_array = jnp.ones((self.num_tasks,), dtype=jnp.float32)

        if 'dropout_key' not in self.stats:
            self.stats['dropout_key'] = jax.random.PRNGKey(42)

        if 'aux_loss_coef' not in self.stats:
            self.stats['aux_loss_coef'] = 0.05  

        # CBP: 初始化 cbp_state（如果启用）
        if 'cbp_state' not in self.stats:
            self.stats['cbp_state'] = None  # 首次会在 apply 时自动初始化
        if 'cbp_key' not in self.stats:
            self.stats['cbp_key'] = jax.random.PRNGKey(123)
  
        # --- 打印点 1: 打印原始数据形状 ---
        # print("--- 1. 原始数据形状 ---")
        # print(f"Observations shape: {observations.shape}")
        # print(f"Teacher Means shape: {teacher_means.shape}")
        # print(f"Teacher Stds shape: {teacher_stds.shape}")
        # print("-" * 20)

        distill_optimizer = optax.adamw(
            learning_rate=learning_rate,
            weight_decay=1e-4
        )
        distill_policy_state = TrainState.create(
            apply_fn=self.policy.apply_fn,
            params=unfreeze(self.policy.params),
            tx=distill_optimizer,
        )
        # print(distill_policy_state.params)
        # CBP: 当前的 cbp 状态
        current_cbp_state = self.stats.get('cbp_state', None)
        
        # CBP: 首次运行时初始化 cbp 状态
        if use_cbp and current_cbp_state is None:
            # 创建一个 dummy input 来初始化 cbp 状态
            dummy_obs = jnp.zeros((1, self.seq_len, observations.shape[-1]))
            dummy_task_id = jnp.zeros((1,), dtype=jnp.int32)
            rngs = {'dropout': self.stats['dropout_key']}
            
            # 使用 init 方法获取初始的 cbp 状态
            # 或者使用 apply with mutable 来初始化
            _, initial_state = distill_policy_state.apply_fn(
                {"params": distill_policy_state.params},
                dummy_obs,
                dummy_task_id,
                deterministic=True,
                rngs=rngs,
                mutable=['cbp']
            )
            current_cbp_state = initial_state.get('cbp', None)
            print(f"[CBP] Initialized cbp_state: {current_cbp_state is not None}")

        # CBP: 定义带 mutable 的前向函数
        def forward_with_cbp(params, cbp_state, obs_batch, batch_id, rngs, deterministic=False):
            """前向传播，返回输出和更新后的 cbp 状态"""
            variables = {"params": params}
            if cbp_state is not None:
                variables["cbp"] = cbp_state
            
            if use_cbp and cbp_state is not None:
                # 使用 mutable 来跟踪 cbp 状态更新
                output, mutated = distill_policy_state.apply_fn(
                    variables,
                    obs_batch, 
                    batch_id, 
                    deterministic=deterministic, 
                    rngs=rngs,
                    mutable=['cbp']
                )
                new_cbp_state = mutated.get('cbp', cbp_state)
            else:
                # 首次运行或不使用 CBP
                output = distill_policy_state.apply_fn(
                    variables,
                    obs_batch, 
                    batch_id, 
                    deterministic=deterministic, 
                    rngs=rngs,
                )
                new_cbp_state = cbp_state
            return output, new_cbp_state

        @jax.jit
        def distill_loss_fn(center_params: FrozenDict, batch: dict, cbp_state_in, ewc_params: dict = None) -> tuple[Float[Array, ""], dict]:
            obs_batch = batch["observations"]
            batch_id = batch["ids"][:, 0]
            print("id batch",batch_id.shape)
            teacher_means_batch = batch["action_means"]
            teacher_stds_batch = batch["action_stds"]

            obs_batch = jnp.squeeze(obs_batch, axis=2)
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
            rngs = {'dropout': self.stats['dropout_key']}
            
            # CBP: 使用带 mutable 的前向传播
            variables = {"params": center_params}
            if cbp_state_in is not None:
                variables["cbp"] = cbp_state_in
            
            # 始终使用 mutable=['cbp']，这样首次运行会初始化 cbp 状态
            if use_cbp:
                (center_dist, aux_info), mutated = distill_policy_state.apply_fn(
                    variables,
                    obs_batch, 
                    batch_id, 
                    deterministic=False, 
                    rngs=rngs,
                    mutable=['cbp']
                )
                new_cbp_state = mutated.get('cbp', cbp_state_in)
            else:
                center_dist, aux_info = distill_policy_state.apply_fn(
                    variables,
                    obs_batch, 
                    batch_id, 
                    deterministic=False, 
                    rngs=rngs
                )
                new_cbp_state = cbp_state_in
                
            aux_loss = aux_info.get("aux_loss", 0.0)
            expert_assign = aux_info.get("expert_assignments", None)
            expert_weight = aux_info.get("expert_weights", None)
            soft_tokens = aux_info.get("prompt_norm", None)
            aux_loss_coefficient = jnp.maximum(0.005, self.stats['aux_loss_coef'] - (jnp.array(self.stats.get('round_step', 0)) * 0.01 / 8000))
            # aux_loss_coefficient = 0.01
            ewc_penalty = 0.0

            # if self.use_tanh:
            #     center_dist = center_dist.distribution

            if self.distill_loss == "KL":

                # print(f"[Sequpdate] teacher dist: {teacher_means_last.shape}, student dist: {center_dist.mean().shape}")
                teacher_dist = distrax.MultivariateNormalDiag(
                    loc= teacher_means_last, scale_diag= center_dist.scale_diag
                )
                
                kl_loss = jnp.mean(distrax.Distribution.kl_divergence(center_dist, teacher_dist))
                # if ewc_params is not None:
                #     jprint("[Sequpdate] KL Loss: {kl_loss}; Aux Loss: {aux_loss}; EWC Penalty: {ewc_penalty}",
                #         kl_loss=kl_loss, aux_loss=aux_loss, ewc_penalty=ewc_penalty)

                loss = kl_loss + aux_loss * aux_loss_coefficient
                loss = loss + ewc_penalty

                return loss, {
                    "losses/distill_kl_loss": kl_loss, 
                    "losses/aux_loss": aux_loss * aux_loss_coefficient,
                    "losses/ewc_penalty": ewc_penalty,
                    "expert_assign": (expert_assign, expert_weight),
                    "cbp_state": new_cbp_state,  # CBP: 返回更新后的状态
                }
            elif self.distill_loss == "pureMSE":
                student_means = center_dist.mode()
                loss = jnp.mean((student_means - teacher_means_last) ** 2) + aux_loss_coefficient * aux_loss
                return loss, {"losses/distill_mse_loss": loss,"losses/aux_loss": aux_loss * aux_loss_coefficient, "expert_assign": (expert_assign, expert_weight), "soft_tokens": soft_tokens, "cbp_state": new_cbp_state}

            elif self.distill_loss == "weightedMSE":
                student_means = center_dist.mode()
                ids = batch_id[:, -1].astype(jnp.int32)
                difficulties = difficulty_array[ids]
                coeffs = jnp.expand_dims(difficulties, axis=-1)
                loss = jnp.mean(coeffs * (student_means - teacher_means_last) ** 2) + aux_loss_coefficient * aux_loss
                return loss, {"losses/distill_mse_loss": loss,"losses/aux_loss": aux_loss * aux_loss_coefficient, "expert_assign": (expert_assign, expert_weight), "cbp_state": new_cbp_state}
            
            elif self.distill_loss == "MSE":
                student_means = center_dist.mode()
                assert student_means.shape == teacher_means_last.shape
                loss = jnp.mean((student_means - teacher_means_last) ** 2)
                tmp_loss = loss
                loss = loss + aux_loss_coefficient * aux_loss
                loss = loss + ewc_penalty
                # if ewc_params is not None:
                #     jprint("Loss: {loss}; Aux loss: {aux_loss}; EWC penalty: {ewc_penalty}", 
                #         loss=tmp_loss, aux_loss=aux_loss, ewc_penalty=ewc_penalty
                #     )
                
                return loss, {
                    "losses/distill_mse_loss": tmp_loss,
                    "losses/aux_loss": aux_loss * aux_loss_coefficient,
                    "losses/ewc_penalty": ewc_penalty,
                    "expert_assign": (expert_assign, expert_weight),
                    "cbp_state": new_cbp_state,  # CBP: 返回更新后的状态
                }         

        # CBP: 修改 update step 以处理 cbp_state
        # 注意：由于 cbp_state 不参与梯度计算，我们需要分离它
        @jax.jit
        def distill_update_step(
            state: TrainState, batch: dict, cbp_state_in, ewc_params: dict = None
        ):
            # 只对 params 求梯度
            def loss_fn_for_grad(params):
                return distill_loss_fn(params, batch, cbp_state_in, ewc_params)
            
            loss_and_grad_fn = jax.value_and_grad(loss_fn_for_grad, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params)
            state = state.apply_gradients(grads=grads)
            new_cbp_state = aux_info.get("cbp_state", cbp_state_in)
            return state, loss, aux_info, aux_info["expert_assign"], new_cbp_state

        total_size = observations.shape[0]
    
        valid_starts = []
        for i in range(total_size - (self.seq_len +1)):
            if not dones[i:i+self.seq_len+1].any():
                valid_starts.append(i)
        valid_starts = np.array(valid_starts)

        key, shuffle_key = jax.random.split(self.key)
        logs = defaultdict(list)

        # CBP: 导入 cbp_reinit 函数
        if use_cbp:
            from metaworld_algorithms.nn.CBP import cbp_reinit_all_experts
            cbp_reinit_interval = 10  # 每 N 步进行一次 reinit（可调）
            cbp_replacement_rate = 1e-4  # CBP 替换率
            cbp_maturity_threshold = 100  # 成熟阈值

        for epoch in range(self.distill_epoch):
            perm = jax.random.permutation(shuffle_key, len(valid_starts))
            shuffled_starts = valid_starts[perm]
            epoch_loss = 0.0

            epoch_raw = 0.0; epoch_aux = 0.0; epoch_ewc = 0.0; epoch_soft = 0.0
            epoch_cbp_reinit_count = 0  # CBP: 记录重初始化次数
            
            for step in range(0, len(shuffled_starts), batch_size):
                batch_indices = shuffled_starts[step:step+batch_size]
                batch_obs = np.stack([observations[i:i+self.seq_len+1] for i in batch_indices])
                batch_means = np.stack([teacher_means[i:i+self.seq_len+1] for i in batch_indices])
                batch_stds  = np.stack([teacher_stds[i:i+self.seq_len+1] for i in batch_indices])
                batch_id = np.stack([task_ids[i:i+self.seq_len] for i in batch_indices])
                
                # print(batch_id.shape)
                dropout_key, new_dropout_key = jax.random.split(self.stats['dropout_key'])


                # 学习目标是最后一个时间步
                model_input_obs = batch_obs[:, :-1]
                
                batch = {
                    "observations": model_input_obs,
                    "action_means": batch_means,
                    "action_stds": batch_stds,
                    "ids": batch_id
                }

                if 'step' not in self.stats:
                    self.stats['step'] = 0
                if 'round_step' not in self.stats:
                    self.stats['round_step'] = 0

                # CBP: 调用带 cbp_state 的 update step
                distill_policy_state, loss, aux_info, (expert_assign, expert_weight), current_cbp_state = distill_update_step(
                    distill_policy_state, batch, current_cbp_state
                )
                
                # CBP: 周期性执行神经元重初始化
                if use_cbp and current_cbp_state is not None and (self.stats['step'] + 1) % cbp_reinit_interval == 0:
                    # 分割 key 用于 reinit
                    self.stats['cbp_key'], reinit_key = jax.random.split(self.stats['cbp_key'])
                    
                    # 调用 cbp_reinit_all_experts 对所有专家执行 reinit
                    new_params, new_cbp = cbp_reinit_all_experts(
                        params=distill_policy_state.params,
                        cbp_state=current_cbp_state,
                        num_experts=self.num_experts,
                        replacement_rate=cbp_replacement_rate,
                        maturity_threshold=cbp_maturity_threshold,
                        init_type='kaiming',
                        rng=reinit_key
                    )
                    
                    # 更新 policy state 和 cbp state
                    distill_policy_state = distill_policy_state.replace(params=unfreeze(new_params))
                    current_cbp_state = new_cbp
                    
                    epoch_cbp_reinit_count += 1
                
                if self.moe_vis:
                    self.log_expert_usage(expert_assign, expert_weight, batch_id, self.stats['step'])

                self.stats['step'] += 1
                self.stats['round_step'] += 1
                self.stats['dropout_key'] = new_dropout_key
                
                # if ewc_params is not None:
                batch_raw = 0.0
                if self.distill_loss == "KL":
                    batch_raw = aux_info.get("losses/distill_kl_loss", 0)  # 从 distill_loss_fn aux
                elif self.distill_loss == "MSE" or self.distill_loss == "pureMSE" or self.distill_loss == "weightedMSE":
                    batch_raw = aux_info.get("losses/distill_mse_loss", 0)
                batch_aux = aux_info.get("losses/aux_loss", 0)
                batch_ewc = aux_info.get("losses/ewc_penalty", 0)
                batch_soft = aux_info.get("soft_tokens", 0)
                epoch_raw += batch_raw; epoch_aux += batch_aux; epoch_ewc += batch_ewc; epoch_soft += batch_soft

                end_time = time.time()
                epoch_loss += loss.item()
                for k, v in aux_info.items():
                    if k != "cbp_state":  # 不记录 cbp_state 到 logs
                        logs[k].append(v)

            avg_loss = epoch_loss / max(1, len(shuffled_starts) // batch_size)
            logs["distill/loss"].append(avg_loss)

            # if ewc_params is not None:
            epoch_avg_loss = epoch_raw / max(1, len(shuffled_starts) // batch_size)
            epoch_avg_aux = epoch_aux / max(1, len(shuffled_starts) // batch_size)
            epoch_avg_ewc = epoch_ewc / max(1, len(shuffled_starts) // batch_size)
            epoch_avg_soft = epoch_soft / max(1, len(shuffled_starts) // batch_size)
            print(f"[Epoch {epoch + 1}] {self.distill_loss}: {epoch_avg_loss:.6f}, Aux: {epoch_avg_aux:.6f}, EWC: {epoch_avg_ewc:.6f}")
            print(f"               Soft Tokens Norm: {epoch_avg_soft:.6f}")
            if use_cbp:
                print(f"               CBP Reinit Count: {epoch_cbp_reinit_count}")

        # CBP: 保存最终的 cbp_state
        self.stats['cbp_state'] = current_cbp_state
        
        updated_self = self.replace(
            policy=self.policy.replace(params=distill_policy_state.params), 
            key=key
        )

        # 8. 准备最终的日志
        final_logs = { "distill/loss": logs["distill/loss"][-1] }
        # print(final_logs)
        print("[Total",self.distill_epoch,"epoches]", final_logs)
        return updated_self, final_logs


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
        timesteps = distillation_dataset["timesteps"]
        task_ids = distillation_dataset["task_id"]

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
            teacher_means_last = batch["target_actions"]
            teacher_means_last = jnp.squeeze(teacher_means_last, axis=1)
            states_batch = jnp.squeeze(states_batch, axis=2)
            if self.use_one_hot:
                states_batch = states_batch[:, :, :-self.test_envs]
            
            actions_batch = jnp.squeeze(actions_batch, axis=2)

            # print("states_batch shape:", states_batch.shape)
            # print("actions_batch shape:", actions_batch.shape)
            # print("teacher_means_last shape:", teacher_means_last.shape)

            variables = {"params": center_params}
            rng = jax.random.PRNGKey(0) 
            aux_coefficient = 0.01
            action_preds, aux_info = distill_policy_state.apply_fn(
                variables, 
                states=states_batch,
                actions=actions_batch,
            )

            aux_loss = aux_info.get("aux_loss", 0.0)
            expert_assign = aux_info.get("expert_assignments", None)
            expert_weight = aux_info.get("expert_weights", None)

            # print("action_preds shape:", action_preds.shape)
            student_action_preds_last = action_preds
            # jax.debug.print("aux_loss: {a}", a=aux_loss)
            loss = jnp.mean((student_action_preds_last - teacher_means_last) ** 2) + aux_loss*aux_coefficient
            return loss, {"losses/distill_mse_loss": loss, "expert_assign": (expert_assign, expert_weight)}


        @jax.jit
        def distill_update_step(
            state: TrainState, batch: dict
        ) -> tuple[TrainState, Float[Array, ""], dict]:
            loss_and_grad_fn = jax.value_and_grad(distill_loss_fn, has_aux=True)
            (loss, aux_info), grads = loss_and_grad_fn(state.params, batch)
            state = state.apply_gradients(grads=grads)
            return state, loss, aux_info, aux_info["expert_assign"]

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
            key, shuffle_key = jax.random.split(key)
            perm = jax.random.permutation(shuffle_key, len(valid_starts))
            shuffled_starts = valid_starts[perm]
            epoch_loss = 0.0

            for step in range(0, len(shuffled_starts), batch_size):
                batch_indices = shuffled_starts[step:step+batch_size]
                
                batch_obs = np.stack([observations[i:i+self.seq_len] for i in batch_indices])
                batch_actions = np.stack([actions[i:i+self.seq_len] for i in batch_indices])
                batch_id = np.stack([task_ids[i:i+self.seq_len] for i in batch_indices])
                # print("batch timesteps shape:", batch_timesteps.shape)

                target_actions = np.stack([actions[i+self.seq_len-1] for i in batch_indices])

                batch = {
                    "states": batch_obs,
                    "actions": batch_actions,
                    "target_actions": target_actions
                }
                
                if 'step' not in self.stats:
                    self.stats['step'] = 0
                if 'round_step' not in self.stats:
                    self.stats['round_step'] = 0

                distill_policy_state, loss, aux_info, (expert_assign, expert_weight) = distill_update_step(
                    distill_policy_state, batch
                )
                if self.moe_vis:
                    self.log_expert_usage(expert_assign, expert_weight, batch_id, self.stats['step'])

                self.stats['step'] += 1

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


    # def log_expert_usage(self, expert_ids, expert_weights, task_ids, step):
    #     """
    #     方法主要绘制两种图像：
    #     一种散点图对每步存入数据，每 upload_frequency 步上传一次并清空历史数据；
    #     一种热力图仅记录每 n 步的数据，并在每 n * m 步上传一次。
    #     """
    #     # print(f"\033[1;40;33m[DTKW] Log expert usage at step {step}\033[0m")
    #     n = 1000 # 多少step记录一次
    #     m = 8 # 多少次记录，上传一次
    #     upload_frequency = n * m * 2
    #     is_record_step = (step % n == 0)

    #     # expert_ids shape: (num_layers, batch, seq_len, topk)
    #     num_layers = len(expert_ids)
    #     num_experts = self.num_experts
    #     topk = expert_ids.shape[-1]
    #     task_ids_np = np.asarray(task_ids)  # 提前转numpy，一次性
    #     unique_tasks = np.unique(task_ids_np)  # 提前计算 unique，一次性（即使非record，也用于history）
    #     # print(unique_tasks)

    #     for layer in range(num_layers):
    #         layer_ids = np.asarray(expert_ids[layer])  # (batch, seq_len, topk) 只转一次 per layer
    #         layer_weights = np.asarray(expert_weights[layer])  # 同上
    #         seq_len_expert = layer_ids.shape[1]
    #         seq_len_task = task_ids_np.shape[1]
    #         if seq_len_expert == 2 * seq_len_task:
    #             # "如果是二倍，就去0，2，4，6，8这些"
    #             # (batch, 40, topk) -> (batch, 20, topk)
    #             layer_ids = layer_ids[:, ::2] 
    #             layer_weights = layer_weights[:, ::2]

    #         # 只在需要时初始化 heatmap_data
    #         heatmap_data = None
    #         heatmap_task_labels = None
    #         if is_record_step:
    #             heatmap_data = [] # 收集专家使用率
    #             heatmap_task_labels = [] # 收集任务ID

    #         for task in unique_tasks:
    #             task_mask = (task_ids_np == task)
    #             task_expert_ids = layer_ids[task_mask]  # (num_pos, topk)
    #             task_expert_weights = layer_weights[task_mask]  # (num_pos, topk)

    #             num_pos = task_expert_ids.shape[0]
    #             if num_pos == 0:
    #                 continue

    #             # 向量化：展平 ids 和 weights，然后 bincount with weights
    #             ids_flat = task_expert_ids.flatten().astype(int)  # (num_pos * topk,)
    #             weights_flat = task_expert_weights.flatten()  # (num_pos * topk,)
    #             expert_usage = np.bincount(ids_flat, weights=weights_flat, minlength=num_experts)
    #             # print(expert_usage.shape)
    #             total_counts = num_pos  # sum of all weights should equal num_pos (since per pos sum topk=1)
    #             if total_counts > 0:
    #                 expert_usage /= total_counts
                
    #             if is_record_step:
    #                 heatmap_data.append(expert_usage)
    #                 heatmap_task_labels.append(task)

    #         if step % (n*m)==0 and heatmap_data is not None:
    #             # 转换数据: (num_experts, num_tasks)
    #             task_expert_matrix = np.stack(heatmap_data, axis=1) 
    #             print(task_expert_matrix.shape)
    #             print(task_expert_matrix)
    #             num_experts_hm, num_tasks_hm = task_expert_matrix.shape

    #             # 绘制
    #             fig, ax = plt.subplots(figsize=(max(8, num_tasks_hm * 0.8), 6))
    #             cax = ax.imshow(task_expert_matrix, aspect='auto', cmap='viridis', vmin=0, vmax=1)
                
    #             # 设置标签
    #             ax.set_xlabel("Task ID")
    #             ax.set_ylabel("Expert ID")
    #             ax.set_title(f"Layer {layer} - Expert/Task Usage (Step {step})")
                
    #             # 设置刻度
    #             ax.set_xticks(np.arange(num_tasks_hm))
    #             ax.set_xticklabels(heatmap_task_labels)
    #             ax.set_yticks(np.arange(num_experts_hm))
    #             ax.set_yticklabels(np.arange(num_experts_hm))
                
    #             # 添加颜色条
    #             fig.colorbar(cax, ax=ax, label="Usage Probability")
                
    #             # 上传热力图
    #             wandb.log({
    #                 f"layer{layer}/task_expert_heatmap": wandb.Image(fig)
    #             }, step=step)
                
    #             plt.close(fig)

    def expand_experts(self, num_experts_to_add: int) -> "DTKW":
        """
        动态扩展 SeqTransformerPolicy 的专家数量，并迁移旧参数。
        返回一个新的 DTKW 实例。
        """
        config = self.DTKW_config_copy
        env_config = self.env_config_copy

        if self.policy_kind != "SeqTransformerPolicy":
            print(f"\033[31m[DTKW Expand] Skipped. Policy is {self.policy_kind}, expected SeqTransformerPolicy.\033[0m")
            return self

        print(f"\033[33m[DTKW Expand] Expanding experts by {num_experts_to_add} per layer...\033[0m")

        new_key, init_key = jax.random.split(self.key)

        # 重构 Dummy Observation
        dummy_obs = jnp.array(
            [env_config.observation_space.sample() for _ in range(self.num_tasks)]
        )
        dummy_action = jnp.array(
            [env_config.action_space.sample() for _ in range(self.num_tasks)]
        )
        if self.use_action:
            dummy_obs = jnp.concatenate([dummy_obs, dummy_action], axis=-1)
        if self.use_te:
            dummy_obs = jnp.concatenate([dummy_obs, jnp.zeros((self.num_tasks, config.te_len))], axis=-1)

        new_config = copy.deepcopy(config)
        old_num_experts = self.num_experts
        new_total_experts = old_num_experts + num_experts_to_add

        new_network_config = dataclasses.replace(
            config.policy_config.network_config,
            num_experts=new_total_experts
        )
        
        new_policy_config = dataclasses.replace(
            config.policy_config,
            network_config=new_network_config
        )
        
        new_config = dataclasses.replace(
            config,
            policy_config=new_policy_config
        )

        new_policy_net = SeqTransformerPolicy(
            action_dim=env_config.action_space.shape[0],
            config=new_config.policy_config,
            hidden_dim=new_config.hidden_size,
            seq_len=new_config.seq_len,
        )
        # 获取新参数形状 (包含新专家的随机初始化)
        new_params = new_policy_net.init(init_key, dummy_obs)
        
        # 6. 参数copy
        new_params_flat = flatten_dict(unfreeze(new_params))
        old_params_flat = flatten_dict(unfreeze(self.policy.params))
        merged_params_flat = {}
        mask_flat = {}
        rng = self.key 
        
        for key, new_val in new_params_flat.items():
            # 默认设为 1.0 (全训练)
            mask_flat[key] = jnp.ones_like(new_val, dtype=jnp.float32)
            
            if key in old_params_flat:
                old_val = old_params_flat[key]
                
                # === Case A: Gate (路由) ===
                if 'moe' in key and 'gate' in key and 'fc' in key:
                    if 'kernel' in key: 
                        # shape: (hidden, new_total_experts)
                        # 1. 恢复旧权重
                        merged_val = new_val.at[:, :old_num_experts].set(old_val)
                        
                        
                        # 3. 构建掩码 (0.0 = Freeze, 1.0 = Train)
                        # 冻结指向旧专家的路由权重 (前 old_num_experts 列设为 0)
                        mask_val = jnp.zeros_like(merged_val, dtype=jnp.float32) 
                        mask_val = mask_val.at[:, :old_num_experts].set(1.0)
                        mask_val = mask_val.at[:, old_num_experts:].set(1.0)
                        mask_flat[key] = mask_val
                        
                    elif 'bias' in key:
                        merged_val = new_val.at[:old_num_experts].set(old_val)
                        
                        # 新专家的 bias 设为较小的负值，初始时被选中概率较低但不是零
                        # -5.0 经过 softmax 后大约是 e^(-5) ≈ 0.007，给新专家一个小的初始概率
                        merged_val = merged_val.at[old_num_experts:].set(-5.0)

                        mask_val = jnp.zeros_like(merged_val, dtype=jnp.float32)
                        mask_val = mask_val.at[:old_num_experts].set(1.0)
                        mask_val = mask_val.at[old_num_experts:].set(1.0)
                        mask_flat[key] = mask_val
                    else:
                        merged_val = old_val
                        
                    merged_params_flat[key] = merged_val

                # === Case B: Expert (专家) 权重 ===
                elif 'moe' in key and 'experts' in key:
                    # shape: (new_total_experts, input, output)
                    # 1. 恢复旧专家
                    merged_val = new_val.at[:old_num_experts, ...].set(old_val)
                    
                    # 2. Net2WiderNet 初始化
                    source_indices = jnp.array([i % old_num_experts for i in range(num_experts_to_add)])
                    source_experts = old_val[source_indices]
                    rng, noise_rng = jax.random.split(rng)
                    expert_noise = jax.random.normal(noise_rng, source_experts.shape) * 1e-4
                    
                    merged_val = merged_val.at[old_num_experts:, ...].set(source_experts + expert_noise)
                    
                    merged_params_flat[key] = merged_val
                    
                    # 3. 掩码：只训练新专家行 (后 num_experts_to_add 行设为 1.0)
                    mask_val = jnp.zeros_like(merged_val, dtype=jnp.float32)
                    mask_val = mask_val.at[:old_num_experts, ...].set(0.0)
                    mask_val = mask_val.at[old_num_experts:, ...].set(1.0)
                    mask_flat[key] = mask_val
                    
                # === Case C: 共享层 (Embed, Attention, LN) ===
                else:
                    merged_params_flat[key] = old_val
                    # 输出头 (fc, log_head) 需要可训练，其他共享层冻结
                    if 'fc' in key or 'log_head' in key:
                        mask_flat[key] = jnp.zeros_like(old_val, dtype=jnp.float32)  # 可训练
                    else:
                        mask_flat[key] = jnp.zeros_like(old_val, dtype=jnp.float32)  # 冻结
            else:
                # 结构变动的新层
                merged_params_flat[key] = new_val
                mask_flat[key] = jnp.zeros_like(new_val, dtype=jnp.float32)

        merged_params = freeze(unflatten_dict(merged_params_flat))
        param_mask = freeze(unflatten_dict(mask_flat)) 

        # --- 4. 自定义元素级掩码变换 (Element-wise Masking) ---
        # 它可以替代 optax.masked，并且支持 Tensor 内部的部分冻结
        
        def element_wise_masking(mask_tree):
            """
            自定义 Optax 变换：将梯度乘以掩码。
            mask 为 0 的位置，梯度变为 0 (冻结)。
            mask 为 1 的位置，梯度保持不变 (训练)。
            """
            def init_fn(params):
                return optax.EmptyState()
            
            def update_fn(updates, state, params=None):
                # jax.tree_map 支持广播，这里我们让 updates 和 mask_tree 结构一致并相乘
                new_updates = jax.tree_map(lambda u, m: u * m, updates, mask_tree)
                return new_updates, state
            
            return optax.GradientTransformation(init_fn, update_fn)

        # 组合优化器: Adam -> Masking
        # 逻辑：Adam 计算出所有参数的梯度 -> Masking 强行把冻结部分的梯度抹为 0
        optimizer_chain = optax.chain(
            optax.adam(learning_rate=new_config.learning_rate),
            element_wise_masking(param_mask)
        )

        if new_config.use_trac:
            print("\033[34m[DTKW Expand] Using TRAC optimizer.\033[0m")
            optimizer_chain = start_trac(optimizer_chain)

        new_policy_state = TrainState.create(
            apply_fn=new_policy_net.apply,
            params=merged_params,
            tx=optimizer_chain, 
        )


        print(f"\033[32m[DTKW Expand] Success! Experts: {old_num_experts} -> {new_total_experts}. Optimizer reset.\033[0m")

        # 8. 返回更新了 policy 和 num_experts 的新实例，并保存 param_mask
        return self.replace(
            policy=new_policy_state,
            num_experts=new_total_experts,
            key=new_key,
            _param_mask=param_mask  # 保存 mask 以便 Sequpdate 使用
        )

    # def get_flatten_valid_starts(
    #     self,
    #     sample_num: int,
    #     attn_weights: dict,
    #     replay_dataset: List[dict[str, Array]]
    # ) -> tuple[dict[str, Array], int]:
    #     """"""
    #     all_valid_starts = []
    #     total_samples = 0
    #     print(f"\033[42m[ReplayValidStart] Sum up to {sample_num} data!\033[0m")
    #     print(f"\033[42m[ReplayValidStart] Attention weights: {attn_weights}\033[0m")
    #     for task, weight in attn_weights.items():
    #         if task == 'curr_weight':
    #             continue
    #         rbf = replay_dataset[task]
    #         valid_start = []
    #         dones = rbf["dones"]
    #         for i in range(len(dones) - (self.seq_len + 1)):
    #             if not dones[i:i + self.seq_len + 1].any():
    #                 valid_start.append(i)
    #         n = int(sample_num * weight)
    #         if n > 0:
    #             selected_starts = np.random.choice(valid_start, size=n, replace=len(valid_start) < n)
    #             all_valid_starts.extend([(task, int(idx)) for idx in selected_starts])
    #             total_samples += n
    #     return all_valid_starts, total_samples
        


    # def expand_experts(self, num_experts_to_add: int) -> "DTKW":
    #     """
    #     动态扩展 SeqTransformerPolicy 的专家数量，并迁移旧参数。
    #     返回一个新的 DTKW 实例。
    #     """
    #     config = self.DTKW_config_copy
    #     env_config = self.env_config_copy

    #     if self.policy_kind != "SeqTransformerPolicy":
    #         print(f"\033[31m[DTKW Expand] Skipped. Policy is {self.policy_kind}, expected SeqTransformerPolicy.\033[0m")
    #         return self

    #     print(f"\033[33m[DTKW Expand] Expanding experts by {num_experts_to_add} per layer...\033[0m")

    #     new_key, init_key = jax.random.split(self.key)

    #     # 重构 Dummy Observation
    #     dummy_obs = jnp.array(
    #         [env_config.observation_space.sample() for _ in range(self.num_tasks)]
    #     )
    #     dummy_action = jnp.array(
    #         [env_config.action_space.sample() for _ in range(self.num_tasks)]
    #     )
    #     if self.use_action:
    #         dummy_obs = jnp.concatenate([dummy_obs, dummy_action], axis=-1)
    #     if self.use_te:
    #         dummy_obs = jnp.concatenate([dummy_obs, jnp.zeros((self.num_tasks, config.te_len))], axis=-1)

    #     new_config = copy.deepcopy(config)
    #     old_num_experts = self.num_experts
    #     new_total_experts = old_num_experts + num_experts_to_add

    #     new_network_config = dataclasses.replace(
    #         config.policy_config.network_config,
    #         num_experts=new_total_experts
    #     )
        
    #     new_policy_config = dataclasses.replace(
    #         config.policy_config,
    #         network_config=new_network_config
    #     )
        
    #     new_config = dataclasses.replace(
    #         config,
    #         policy_config=new_policy_config
    #     )

    #     new_policy_net = SeqTransformerPolicy(
    #         action_dim=env_config.action_space.shape[0],
    #         config=new_config.policy_config,
    #         hidden_dim=new_config.hidden_size,
    #         seq_len=new_config.seq_len,
    #     )
    #     # 获取新参数形状 (包含新专家的随机初始化)
    #     new_params = new_policy_net.init(init_key, dummy_obs)
        
    #     # 6. 参数手术 (Parameter Surgery)
    #     new_params_flat = flatten_dict(unfreeze(new_params))
    #     old_params_flat = flatten_dict(unfreeze(self.policy.params))
    #     merged_params_flat = {}

    #     for key, new_val in new_params_flat.items():
    #         if key in old_params_flat:
    #             old_val = old_params_flat[key]
                
    #             # Case A: Gate (路由) 权重/偏置 - 保留旧路由，新路由随机
    #             if 'moe' in key and 'gate' in key and 'fc' in key:
    #                 if 'kernel' in key: # (hidden, new_experts)
    #                     merged_val = new_val.at[:, :old_num_experts].set(old_val)
    #                 elif 'bias' in key: # (new_experts,)
    #                     merged_val = new_val.at[:old_num_experts].set(old_val)
    #                 else:
    #                     merged_val = old_val
    #                 merged_params_flat[key] = merged_val

    #             # Case B: Expert (专家) 权重 - 复制旧专家，新专家保持随机初始化
    #             elif 'moe' in key and 'experts' in key:
    #                 # shape: (num_experts, ...)
    #                 # 恢复旧专家到前半部分
    #                 merged_val = new_val.at[:old_num_experts, ...].set(old_val)
    #                 merged_params_flat[key] = merged_val
                    
    #             # Case C: 其他层 (Embed, Attention, LN, Heads) - 完全复制
    #             else:
    #                 merged_params_flat[key] = old_val
    #         else:
    #             # 结构如果改变导致 key 不匹配，保留新的初始化
    #             merged_params_flat[key] = new_val

    #     merged_params = freeze(unflatten_dict(merged_params_flat))

    #     # 7. 创建新的 TrainState (重置优化器状态)
    #     new_policy_state = TrainState.create(
    #         apply_fn=new_policy_net.apply,
    #         params=merged_params,
    #         tx=optax.adam(learning_rate=new_config.learning_rate),
    #     )

    #     print(f"\033[32m[DTKW Expand] Success! Experts: {old_num_experts} -> {new_total_experts}. Optimizer reset.\033[0m")

    #     # 8. 返回更新了 policy 和 num_experts 的新实例
    #     return self.replace(
    #         policy=new_policy_state,
    #         num_experts=new_total_experts,
    #         key=new_key
    #     )

    def freeze_params(self, type: Literal['experts', 'gating', 'unfreeze']):
        params = self.policy.params
        if type == 'experts':
            param_mask = self.build_mask_for_frozen_experts(
                params=params,
                old_num_experts=8
            )
        elif type == 'gating':
            param_mask = self.build_mask_for_gating(
                params=params
            )
        elif type == 'unfreeze':
            param_mask = None
        else:
            raise ValueError(f"Unknown freeze type: {type}")
        self.replace(_param_mask=param_mask)

    def build_mask_for_frozen_experts(self, params: FrozenDict, old_num_experts: int) -> FrozenDict:
        """
        冻结除新专家和gating以外的全部参数
        """
        params_flat = flatten_dict(unfreeze(params))
        mask_flat = {}
        for key, leaf in params_flat.items():
            # 默认 mask 为 ones
            mask_val = jnp.zeros_like(leaf, dtype=jnp.float32)
            # 判断是否是专家叶子
            if 'moe' in key and 'experts' in key:
                # decide which expert indices to freeze for this leaf
                mask_val = mask_val.at[old_num_experts:, ...].set(1.0)
            elif 'moe' in key and 'gate' in key:
                # gating parameters 全部训练
                mask_val = jnp.ones_like(leaf, dtype=jnp.float32)

            mask_flat[key] = jnp.asarray(mask_val)
            
        return freeze(unflatten_dict(mask_flat))

    def build_mask_for_gating(self, params: FrozenDict) -> FrozenDict:
        """
        仅冻结gating
        """
        params_flat = flatten_dict(unfreeze(params))
        mask_flat = {}
        for key, leaf in params_flat.items():
            # print(f"[Fr] {key}", end='->')
            if 'moe' in key and 'gate' in key:
                # print(f"\033[33mFreeze Gate\033[0m")
                mask_flat[key] = jnp.zeros_like(leaf, dtype=jnp.float32)
            elif 'moe' in key and 'experts' in key:
                # print(f"\033[32mTrain Experts\033[0m")
                mask_flat[key] = jnp.ones_like(leaf, dtype=jnp.float32)
            # elif 'fc' in key or 'log_head' in key or 'attention' in key:
            #     print(f"\033[32mTrain Shared\033[0m")
            #     mask_flat[key] = jnp.ones_like(leaf, dtype=jnp.float32)
            # else:
            #     print(f"\033[33mFreeze Shared\033[0m")
            #     mask_flat[key] = jnp.zeros_like(leaf, dtype=jnp.float32)
            else:
                # print(f"\033[32mTrain Shared\033[0m")
                mask_flat[key] = jnp.ones_like(leaf, dtype=jnp.float32)
        return freeze(unflatten_dict(mask_flat))

    def align_ewc_to_new_params(
        self,
        estimated_fisher: FrozenDict,
        old_params: FrozenDict,
        old_num_experts: int,
        eps: float = 1e-8,
    ) -> tuple[FrozenDict, FrozenDict]:
        """
        扩展专家数量后更新 fisher 矩阵的形状并对新参数初始化。必须在expand_experts之后调用。
        """
        new_params_flat = flatten_dict(unfreeze(self.policy.params))
        old_params_flat = flatten_dict(unfreeze(old_params))
        fisher_flat = flatten_dict(unfreeze(estimated_fisher))

        merged_fisher_flat = {}
        merged_oldp_flat = {}

        add_experts = self.num_experts - old_num_experts
        assert add_experts >= 0

        for key, new_val in new_params_flat.items():
            # 如果老参数里有相应 key，尝试迁移 fisher/old_param
            if key in old_params_flat:
                old_val = old_params_flat[key]
                # 如果 fisher 包含该 key，取旧 fisher，否则将视为未知（将填 eps）
                old_fisher_val = fisher_flat.get(key, None)

                # 情形 1: shapes 相等 -> 直接复制 fisher 与 old_param
                if old_val.shape == new_val.shape:
                    if old_fisher_val is not None:
                        merged_fisher_flat[key] = jnp.array(old_fisher_val, dtype=jnp.float32)
                    else:
                        merged_fisher_flat[key] = jnp.full(new_val.shape, eps, dtype=jnp.float32)
                    merged_oldp_flat[key] = jnp.array(old_val, dtype=jnp.float32)

                else:
                    # shapes 不同，尝试检测专家维度并做 padding/copy
                    print(f"[Fisher Align] Key '{key}' shape changed: old {old_val.shape} -> new {new_val.shape}")
                    oshape = old_val.shape
                    nshape = new_val.shape
                    handled = False

                    # Case A: 专家在第0维： old (old_num_experts, ...) -> new (new_num_experts, ...)
                    if len(oshape) >= 1 and oshape[0] == old_num_experts and nshape[0] == self.num_experts:
                        # pad along axis 0
                        # fisher: pad old fisher in [:old_num_experts,...], new entries = eps
                        if old_fisher_val is not None:
                            old_f = jnp.array(old_fisher_val, dtype=jnp.float32)
                            pad_shape = (add_experts,) + old_f.shape[1:]
                            new_f = jnp.concatenate([old_f, jnp.full(pad_shape, eps, dtype=jnp.float32)], axis=0)
                        else:
                            new_f = jnp.full(nshape, eps, dtype=jnp.float32)
                        # old_params for new entries -> set to new_val slice so delta=0
                        old_p_pad = jnp.concatenate([jnp.array(old_val, dtype=jnp.float32),
                                                    jnp.array(new_val, dtype=jnp.float32)[old_num_experts:]], axis=0)
                        merged_fisher_flat[key] = new_f
                        merged_oldp_flat[key] = old_p_pad
                        handled = True

                    # Case B: 专家在最后一维： old (..., old_num_experts) -> new (..., new_num_experts)
                    elif len(oshape) >= 1 and oshape[-1] == old_num_experts and nshape[-1] == self.num_experts:
                        if old_fisher_val is not None:
                            old_f = jnp.array(old_fisher_val, dtype=jnp.float32)
                            pad_shape = old_f.shape[:-1] + (add_experts,)
                            new_f = jnp.concatenate([old_f, jnp.full(pad_shape, eps, dtype=jnp.float32)], axis=-1)
                        else:
                            new_f = jnp.full(nshape, eps, dtype=jnp.float32)
                        old_p_pad = jnp.concatenate([jnp.array(old_val, dtype=jnp.float32),
                                                    jnp.array(new_val, dtype=jnp.float32)[..., old_num_experts:]], axis=-1)
                        merged_fisher_flat[key] = new_f
                        merged_oldp_flat[key] = old_p_pad
                        handled = True

                    # 其他不匹配情形：作为 fallback，尝试尽量复制重合维度的子块（保守策略），否则填 eps / new_val
                    if not handled:
                        try:
                            # 若 old_val 可以 broadcast 到部分 new_val 的前缀维（极端情况），尝试填充前缀
                            # 这里保守处理，若无法自动映射则不施加 EWC（即 fisher = eps, old_param=new_param)
                            merged_fisher_flat[key] = jnp.full(nshape, eps, dtype=jnp.float32)
                            merged_oldp_flat[key] = jnp.array(new_val, dtype=jnp.float32)
                        except Exception:
                            merged_fisher_flat[key] = jnp.full(nshape, eps, dtype=jnp.float32)
                            merged_oldp_flat[key] = jnp.array(new_val, dtype=jnp.float32)
            else:
                # 旧模型没有该 key (新加入的参数) -> fisher=eps, old_param = new_param (使 delta=0)
                merged_fisher_flat[key] = jnp.full(new_val.shape, eps, dtype=jnp.float32)
                merged_oldp_flat[key] = jnp.array(new_val, dtype=jnp.float32)

        # 把平展 dict 变回 pytree
        mapped_fisher = freeze(unflatten_dict(merged_fisher_flat))
        mapped_old_params = freeze(unflatten_dict(merged_oldp_flat))

        return mapped_fisher, mapped_old_params

    def compute_expert_usage_from_dataset(
        self,
        dataset: dict[str, Array],
        batch_size: int = 128,
    ) -> dict:
        """
        统计 dataset（含字段 'observations' 和 'task_id'）上每层每个专家按任务的使用权重。
        返回 usage_probs: dict 包含:
            - 'usage_counts': np.array(shape=(num_layers, num_experts, num_tasks)) 累计权重
            - 'usage_probs':  normalized version over experts per (layer,task)
            - 'num_layers', 'num_experts', 'num_tasks', 'seq_len'
        要求模型 aux_info 中包含 'expert_assignments' 与 'expert_weights'（Sequpdate 已有）。
        """
        import math
        # 抽取必要信息
        observations = dataset['observations']  # shape (N, seq_len, feat?) or (N, 1, seq_len, feat) 根据你的数据格式而定
        # 在你的代码中Sequpdate一开始做了 obs_batch = jnp.squeeze(obs_batch, axis=2)
        # 这里假设 observations 的形状是 (N, seq_len, feat) 或 (N, seq_len, feat)
        task_ids = np.array(dataset.get('task_id'))  # int array len N, 索引到任务列表
        N = observations.shape[0]
        # 先用一个小 batch 获取 num_layers/num_experts
        sample_obs = jnp.asarray(np.squeeze(observations[:min(batch_size, N)], axis=1)) if observations.ndim==4 else jnp.asarray(observations[:min(batch_size, N)])
        # 调用 apply_fn 获取 aux_info
        _, aux = self.policy.apply_fn(self.policy.params, sample_obs, deterministic=True)
        if aux is None or 'expert_assignments' not in aux or 'expert_weights' not in aux:
            raise RuntimeError("模型 apply_fn 未返回 expert_assignments/expert_weights，请确保 network_config.use_aux_loss=True 并返回 aux 信息。")
        expert_assign = aux['expert_assignments']  # jax arrays
        expert_weight = aux['expert_weights']
        # shapes: (num_layers, batch, seq_len, topk) and same for weight
        num_layers = int(expert_assign.shape[0])
        topk = int(expert_assign.shape[-1])
        # 推断 num_experts：取expert_assign最大值+1
        max_idx = int(jnp.max(expert_assign))
        num_experts = max_idx + 1
        # 推断 num_tasks：以 task_id 最大值为准（+1）
        num_tasks = int(task_ids.max()) + 1

        # seq_len from assign shape
        seq_len = int(expert_assign.shape[2])

        # 初始化计数器
        usage_counts = np.zeros((num_layers, num_experts, num_tasks), dtype=np.float64)

        # 按 batch 处理全部数据（为了稳妥，使用 numpy 循环）
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            batch_obs = observations[start:end]
            # squeeze if needed to match model input shape used in Sequpdate
            if batch_obs.ndim == 4 and batch_obs.shape[1] == 1:
                batch_obs_in = jnp.asarray(np.squeeze(batch_obs, axis=1))
            else:
                batch_obs_in = jnp.asarray(batch_obs)

            _, aux = self.policy.apply_fn(self.policy.params, batch_obs_in, deterministic=True)
            expert_assign_b = np.array(aux['expert_assignments'])  # (L, B, S, K)
            expert_weight_b = np.array(aux['expert_weights'])      # (L, B, S, K)
            bsize = expert_assign_b.shape[1]
            for b in range(bsize):
                global_idx = start + b
                tid = int(task_ids[global_idx])
                for l in range(num_layers):
                    for s in range(expert_assign_b.shape[2]):
                        for k in range(expert_assign_b.shape[3]):
                            idx = int(expert_assign_b[l, b, s, k])
                            w = float(expert_weight_b[l, b, s, k])
                            usage_counts[l, idx, tid] += w

        # 归一化为概率：对每个 (layer, task) 在 experts 上归一
        usage_probs = np.zeros_like(usage_counts)
        for l in range(num_layers):
            for t in range(num_tasks):
                tot = usage_counts[l, :, t].sum()
                if tot > 0:
                    usage_probs[l, :, t] = usage_counts[l, :, t] / tot
                else:
                    # 若 task 在数据中未出现或未采到，则均匀分配（避免 0/0）
                    usage_probs[l, :, t] = np.ones((num_experts,)) / num_experts

        return {
            'usage_counts': usage_counts,
            'usage_probs': usage_probs,
            'num_layers': num_layers,
            'num_experts': num_experts,
            'num_tasks': num_tasks,
            'seq_len': seq_len,
        }


    def build_gating_targets_from_usage(self, dataset: dict[str, Array], usage_info: dict) -> Array:
        """
        将 usage_info 中按 task 的专家概率广播回 dataset 的每个样本，形成 gating_targets，
        供 Sequpdate 使用。返回 gating_targets 形状为 (N, num_layers, seq_len, num_experts)
        其中 N = dataset['observations'].shape[0]。
        """
        observations = dataset['observations']
        task_ids = np.array(dataset.get('task_id'))
        N = observations.shape[0]
        num_layers = usage_info['num_layers']
        num_experts = usage_info['num_experts']
        seq_len = usage_info['seq_len']

        gating_targets = np.zeros((N, num_layers, seq_len, num_experts), dtype=np.float32)
        for i in range(N):
            t = int(task_ids[i])
            for l in range(num_layers):
                # usage probs shape (num_experts,)
                probs = usage_info['usage_probs'][l, :, t]  # (num_experts,)
                # broadcast to seq_len
                gating_targets[i, l, :, :] = np.broadcast_to(probs[None, :], (seq_len, num_experts))

        return jnp.asarray(gating_targets)