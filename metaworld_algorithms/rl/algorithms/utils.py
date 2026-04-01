from typing import Any, Generator
from typing_extensions import Never

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import optax
import scipy
from flax import struct
from flax.linen.fp8_ops import OVERWRITE_WITH_GRADIENT
from flax.training.train_state import TrainState as FlaxTrainState
from jaxtyping import Float
from typing_extensions import Callable

from metaworld_algorithms.types import Rollout


class TrainState(FlaxTrainState):
    def apply_gradients(
        self,
        *,
        grads,
        optimizer_extra_args: dict[str, Any] | None = None,
        **kwargs: Any,
    ):
        if OVERWRITE_WITH_GRADIENT in grads:
            grads_with_opt = grads["params"]
            params_with_opt = self.params["params"]
        else:
            grads_with_opt = grads
            params_with_opt = self.params

        if optimizer_extra_args is None:
            optimizer_extra_args = {}

        updates, new_opt_state = self.tx.update(
            grads_with_opt, self.opt_state, params_with_opt, **optimizer_extra_args
        )
        new_params_with_opt = optax.apply_updates(params_with_opt, updates)

        if OVERWRITE_WITH_GRADIENT in grads:
            new_params = {
                "params": new_params_with_opt,
                OVERWRITE_WITH_GRADIENT: grads[OVERWRITE_WITH_GRADIENT],
            }
        else:
            new_params = new_params_with_opt
        return self.replace(
            step=self.step + 1,
            params=new_params,
            opt_state=new_opt_state,
            **kwargs,
        )


class RNNTrainState(TrainState):
    seq_apply_fn: Callable = struct.field(pytree_node=False)
    init_carry_fn: Callable = struct.field(pytree_node=False)


class MetaTrainState(TrainState):
    inner_train_state: TrainState
    expand_params: Callable = struct.field(pytree_node=False)

def to_minibatch_iterator(
    data: Rollout, num: int, seed: int, flatten_batch_dims: bool = True
) -> Generator[Rollout, None, Never]:
    # Flatten batch dims
    rollouts = data
    if flatten_batch_dims:
        rollouts = Rollout(
            *map(
                lambda x: x.reshape(-1, x.shape[-1]) if x is not None else None,
                data,
            )  # pyright: ignore[reportArgumentType]
        )

    rollout_size = rollouts.observations.shape[0]
    minibatch_size = rollout_size // num

    rng = np.random.default_rng(seed)
    rng_state = rng.bit_generator.state

    while True:
        for field in rollouts:
            rng.bit_generator.state = rng_state
            if field is not None:
                rng.shuffle(field, axis=0)
        rng_state = rng.bit_generator.state
        for start in range(0, rollout_size, minibatch_size):
            end = start + minibatch_size
            yield Rollout(
                *map(
                    lambda x: x[start:end] if x is not None else None,  # pyright: ignore[reportArgumentType]
                    rollouts,
                )
            )


def to_deterministic_minibatch_iterator(data: Rollout) -> Generator[Rollout, None, Never]:
    # Flatten batch dims
    rollouts = data

    while True:
        for step in range(len(rollouts.rewards)):
            yield Rollout(
                *map(
                    lambda x: x[step] if x is not None else None,  # pyright: ignore[reportArgumentType]
                    rollouts,
                )
            )

@jax.jit
def compute_gae_jax(
    rewards: jax.Array,
    values: jax.Array,
    dones: jax.Array,
    last_value: jax.Array,
    last_done: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """JAX optimized GAE computation using scan."""
    
    # 1. 维度对齐：全部 squeeze 成 (T, N) 或 (N,)，避免 (N,) + (N,1) -> (N,N) 的广播灾难
    # values, last_value 通常可能是 (..., 1)
    
    # 处理 values (T, N, 1) -> (T, N)
    values_squeezed = values
    if values.ndim == 3 and values.shape[-1] == 1:
        values_squeezed = jnp.squeeze(values, axis=-1)
        
    last_value_squeezed = last_value
    if last_value.ndim == 2 and last_value.shape[-1] == 1:
        last_value_squeezed = jnp.squeeze(last_value, axis=-1)
    elif last_value.ndim == 1:
        pass # already (N,)

    # 处理 dones (T, N, 1) -> (T, N). 其实 dones 通常是 (T, N) 但为了保险
    dones_squeezed = dones
    if dones.ndim == 3 and dones.shape[-1] == 1:
        dones_squeezed = jnp.squeeze(dones, axis=-1)

    last_done_squeezed = last_done
    if last_done.ndim == 2 and last_done.shape[-1] == 1:
        last_done_squeezed = jnp.squeeze(last_done, axis=-1)
    elif last_done.ndim == 1:
        pass

    # 处理 rewards (T, N, 1) -> (T, N). rewards 通常是 (T, N)
    rewards_squeezed = rewards
    if rewards.ndim == 3 and rewards.shape[-1] == 1:
        rewards_squeezed = jnp.squeeze(rewards, axis=-1)
        
    num_steps = rewards_squeezed.shape[0]

    def scan_body(carry, inputs):
        last_gae_lamda, next_val, next_nonterminal = carry
        curr_reward, curr_val, curr_done = inputs
        
        # 这里的计算全部在 (N,) 维度上进行，安全无副作用
        delta = curr_reward + next_nonterminal * gamma * next_val - curr_val
        gae = delta + next_nonterminal * gamma * gae_lambda * last_gae_lamda
        
        new_next_nonterminal = 1.0 - curr_done
        new_next_val = curr_val
        
        return (gae, new_next_val, new_next_nonterminal), gae

    # Initial carry for the last step (t=num_steps-1)
    last_gae_lamda = jnp.zeros_like(last_value_squeezed)
    
    # next_nonterminal for the last step is derived from last_done (external arg)
    initial_carry = (last_gae_lamda, last_value_squeezed, 1.0 - last_done_squeezed)
    
    # Reverse inputs to scan from T-1 down to 0
    xs = (rewards_squeezed[::-1], values_squeezed[::-1], dones_squeezed[::-1])
    _, advantages_reversed = jax.lax.scan(scan_body, initial_carry, xs)
    
    # Reverse back to normal order
    advantages = advantages_reversed[::-1]
    returns = advantages + values_squeezed
    
    # 4. 恢复维度：如果输入的 values 是 3D 的，就把结果也变回 3D，保持一致性
    if values.ndim == 3 and values.shape[-1] == 1:
        advantages = jnp.expand_dims(advantages, axis=-1)
        returns = jnp.expand_dims(returns, axis=-1)
        
    return advantages, returns

def compute_gae(
    rollouts: Rollout,
    gamma: float,
    gae_lambda: float,
    last_values: Float[npt.NDArray, " task"] | None,
    dones: Float[npt.NDArray, " task"],
) -> Rollout:
    # NOTE: dones is a very misleading name but it goes back to OpenAI's original PPO code
    # really, dones indicates whether *the previous timstep* was terminal.

    assert rollouts.values is not None

    if last_values is not None:
        last_values = last_values.reshape(-1, 1)
    else:
        if np.all(dones == 1.0):
            last_values = np.zeros_like(rollouts.values[0])
        else:
            raise ValueError(
                "Must provide final value estimates if the final timestep is not terminal for all envs."
            )
    dones = dones.reshape(-1, 1)
    
    # --- JAX Optimization Start ---
    # Convert numpy arrays to JAX arrays
    # Assuming rollouts contain numpy arrays at this point as they come from buffer
    
    advantages, returns = compute_gae_jax(
        jnp.asarray(rollouts.rewards),
        jnp.asarray(rollouts.values),
        jnp.asarray(rollouts.dones),
        jnp.asarray(last_values),
        jnp.asarray(dones),
        gamma,
        gae_lambda
    )
    
    # Convert back to numpy to maintain compatibility with downstream code
    # that expects numpy arrays (like the minibatch iterator)
    # NOTE: np.asarray(jax_array) often returns read-only arrays. 
    # We must construct a writable copy because to_minibatch_iterator uses in-place shuffle.
    advantages = np.array(advantages, copy=True)
    returns = np.array(returns, copy=True)
    # --- JAX Optimization End ---

    if not hasattr(rollouts, "returns"):
        # NOTE: Can't use `replace` here if this is a Rollout from MetaWorld's evaluation interface
        return Rollout(
            returns=returns,
            advantages=advantages,
            observations=rollouts.observations,
            actions=rollouts.actions,
            rewards=rollouts.rewards,
            dones=rollouts.dones,
            log_probs=rollouts.log_probs,
            means=rollouts.means,
            stds=rollouts.stds,
            values=rollouts.values,
        )
    else:
        return rollouts._replace(
            returns=returns,
            advantages=advantages,
        )


def compute_returns(
    rewards: Float[npt.NDArray, "task rollout timestep 1"], discount: float
) -> Float[npt.NDArray, "task rollout timestep 1"]:
    """Discounted cumulative sum.

    See https://docs.scipy.org/doc/scipy/reference/tutorial/signal.html#difference-equation-filtering
    """
    # From garage, modified to work on multi-dimensional arrays, and column reward vectors
    reshape = rewards.shape[-1] == 1
    if reshape:
        rewards = rewards.reshape(rewards.shape[:-1])
    returns = scipy.signal.lfilter(
        [1], [1, float(-discount)], rewards[..., ::-1], axis=-1
    )[..., ::-1]
    return returns if not reshape else returns.reshape(*returns.shape, 1)


def normalize_advantages(rollouts: Rollout) -> Rollout:
    assert rollouts.advantages is not None
    mean = rollouts.advantages.mean(axis=0, keepdims=True)
    var = rollouts.advantages.var(axis=0, keepdims=True)
    advantages = (rollouts.advantages - mean) / (var + 1e-8)
    return rollouts._replace(advantages=advantages)


class LinearFeatureBaseline:
    @staticmethod
    def _extract_features(
        observations: Float[npt.NDArray, "task rollout timestep obs_dim"], reshape=True
    ):
        observations = np.clip(observations, -10, 10)
        ones = np.ones((*observations.shape[:-1], 1))
        timestep = ones * (np.arange(observations.shape[-2]).reshape(-1, 1) / 100.0)
        features = np.concatenate(
            [observations, observations**2, timestep, timestep**2, timestep**3, ones],
            axis=-1,
        )
        if reshape:
            features = features.reshape(features.shape[0], -1, features.shape[-1])
        return features

    @classmethod
    def _fit_baseline(
        cls,
        observations: Float[npt.NDArray, "task rollout timestep obs_dim"],
        returns: Float[npt.NDArray, "task rollout timestep 1"],
        reg_coeff: float = 1e-5,
    ) -> np.ndarray:
        features = cls._extract_features(observations)
        target = returns.reshape(returns.shape[0], -1, 1)

        coeffs = []
        task_coeffs = np.zeros(features.shape[1])
        for task in range(observations.shape[0]):
            featmat = features[task]
            _target = target[task]
            for _ in range(5):
                task_coeffs = np.linalg.lstsq(
                    featmat.T @ featmat + reg_coeff * np.identity(featmat.shape[1]),
                    featmat.T @ _target,
                    rcond=-1,
                )[0]
                if not np.any(np.isnan(task_coeffs)):
                    break
                reg_coeff *= 10

            coeffs.append(np.expand_dims(task_coeffs, axis=0))


        return np.stack(coeffs, axis=0)

    # @classmethod
    # def get_baseline_values_and_returns(
    #     cls, rollouts: Rollout, discount: float, rollout_steps: int, onehot: int =0
    # ) -> tuple[
    #     Float[npt.NDArray, "timestep task 1"], Float[npt.NDArray, "timestep task 1"]
    # ]:
    #     # Split the rollouts into episodes
    #     # TODO: Refactor
    #     observations = [[] for _ in range(rollouts.dones.shape[1])]
    #     rewards = [[] for _ in range(rollouts.dones.shape[1])]
    #     start_idx = np.zeros(rollouts.dones.shape[1], dtype=np.int32)
    #     for i in range(rollouts.dones.shape[0] + 1):
    #         if i == rollouts.dones.shape[0]:  # Assume final observation is terminal
    #             dones = np.ones((rollouts.dones.shape[1], 1))
    #         else:
    #             dones = rollouts.dones[i]
    #         for j, done in enumerate(dones):
    #             if done and i != 0:
    #                 observations[j].append(rollouts.observations[start_idx[j] : i, j])
    #                 rewards[j].append(rollouts.rewards[start_idx[j] : i, j])
    #                 start_idx[j] = i

    #     # print("\n--- 正在检查传入的 'observations' 列表内容 ---")
        
    #     # # 1. 打印外层列表的长度（也就是轨迹/回合的数量）
    #     # print(f"外层列表的长度 (轨迹数量): {len(observations)}")
        
    #     # 2. 详细检查第一个轨迹（也就是那个内层列表）的内容
    #     if len(observations) > 0:
    #         first_trajectory = observations[0]
    #         # 检查这个元素是否真的是一个列表
    #         if isinstance(first_trajectory, list):
    #             print(f"外层列表的第一个元素是 <class 'list'> 类型, 长度为: {len(first_trajectory)}")
                
    #             print("\n  --- 检查该内层列表 ---")
    #             for i, obs_item in enumerate(first_trajectory[:20]):
    #                 if hasattr(obs_item, 'shape'):
    #                     print(f"    - 内层元素 {i}: 形状={obs_item.shape}, 类型={type(obs_item)}")
    #                 else:
    #                     print(f"    - 内层元素 {i}: 值={obs_item}, 类型={type(obs_item)}")
    #             print("  -------------------------------------------------------")
    #         else:
    #             print(f"外层列表的第一个元素不是列表，而是 {type(first_trajectory)} 类型")
    #     if len(observations) > 0:
    #         first_trajectory = observations[0]
    #         obs_item = first_trajectory[0]
    #         obs_width = obs_item.shape[1]

    #     num_bag = rollout_steps // 500
    #     # observations = np.concatenate(observations[0], axis=0)[:num_bag*500, :].reshape(num_bag, 500, obs_width)
    #     observations = np.stack(observations, axis=0)



    #     # print(f"外层列表的长度 (reward数量): {len(rewards)}")

    #     # # 2. 详细检查第一个轨迹（也就是那个内层列表）的内容
    #     # if len(rewards) > 0:
    #     #     first_trajectory = rewards[0]
    #     #     # 检查这个元素是否真的是一个列表
    #     #     if isinstance(first_trajectory, list):
    #     #         print(f"外层列表的第一个元素是 <class 'list'> 类型, 长度为: {len(first_trajectory)}")
                
    #     #         print("\n  --- 检查该内层列表 ---")
    #     #         for i, obs_item in enumerate(first_trajectory[:num_bag]):
    #     #             if hasattr(obs_item, 'shape'):
    #     #                 print(f"    - 内层元素 {i}: 形状={obs_item.shape}, 类型={type(obs_item)}")
    #     #             else:
    #     #                 print(f"    - 内层元素 {i}: 值={obs_item}, 类型={type(obs_item)}")
    #     #         print("  -------------------------------------------------------")
    #     #     else:
    #     #         print(f"外层列表的第一个元素不是列表，而是 {type(first_trajectory)} 类型")

    #     # rewards = np.stack(rewards)
    #     rewards = np.concatenate(rewards[0], axis=0)[:num_bag*500, :].reshape(num_bag, 500, 1)

    #     returns = compute_returns(rewards, discount=discount)
    #     # print(returns)
    #     def _reshape(x: npt.NDArray) -> npt.NDArray:
    #         return (
    #             x.reshape(x.shape[0], -1, x.shape[-1])
    #             .swapaxes(0, 1)
    #             .reshape(*rollouts.rewards.shape)
    #         )

    #     coeffs = cls._fit_baseline(observations, returns)
    #     features = cls._extract_features(observations, reshape=False)

    #     # print("\n" + "="*50)
    #     # print("DEBUGGING: Inspecting Baseline Variables")
    #     # print("="*50)

    #     # # 1. 检查 returns
    #     # print("\n--- Variable: returns ---")
    #     # print(f"Type: {type(returns)}")
    #     # if hasattr(returns, 'shape'):
    #     #     print(f"Shape: {returns.shape}")
    #     # if hasattr(returns, 'dtype'):
    #     #     print(f"Data Type: {returns.dtype}")
    #     # # 打印前5个回报值，使用 flatten() 确保能看到数值
    #     # print(f"First 5 values:\n{returns.flatten()[:5]}")

    #     # # 2. 检查 coeffs
    #     # print("\n--- Variable: coeffs ---")
    #     # print(f"Type: {type(coeffs)}")
    #     # if hasattr(coeffs, 'shape'):
    #     #     print(f"Shape: {coeffs.shape}")
    #     # if hasattr(coeffs, 'dtype'):
    #     #     print(f"Data Type: {coeffs.dtype}")
    #     # # 打印前5个系数值
    #     # print(f"First 5 coefficients:\n{coeffs.flatten()[:5]}")

    #     # # 3. 检查 features
    #     # print("\n--- Variable: features ---")
    #     # print(f"Type: {type(features)}")
    #     # if hasattr(features, 'shape'):
    #     #     print(f"Shape: {features.shape}")
    #     # if hasattr(features, 'dtype'):
    #     #     print(f"Data Type: {features.dtype}")
    #     # # features 矩阵通常很大，我们只看左上角 5x5 的一个小切片

    #     # print("\n" + "="*50)
    #     # print("DEBUGGING: End of Inspection")
    #     # print("="*50 + "\n")

    #     return _reshape(features @ coeffs), _reshape(returns)



    @classmethod
    def get_baseline_values_and_returns(
        cls, rollouts: Rollout, discount: float, rollout_steps: int, onehot: int =0
    ) -> tuple[
        Float[npt.NDArray, "timestep task 1"], Float[npt.NDArray, "timestep task 1"]
    ]:
        # Split the rollouts into episodes
        # TODO: Refactor
        observations = [[] for _ in range(rollouts.dones.shape[1])]
        rewards = [[] for _ in range(rollouts.dones.shape[1])]
        start_idx = np.zeros(rollouts.dones.shape[1], dtype=np.int32)
        for i in range(rollouts.dones.shape[0] + 1):
            if i == rollouts.dones.shape[0]:  # Assume final observation is terminal
                dones = np.ones((rollouts.dones.shape[1], 1))
            else:
                dones = rollouts.dones[i]
            for j, done in enumerate(dones):
                if done and i != 0:
                    observations[j].append(rollouts.observations[start_idx[j] : i, j])
                    rewards[j].append(rollouts.rewards[start_idx[j] : i, j])
                    start_idx[j] = i

        # NOTE: This will error if the trajectories are not the same length
        observations = np.stack(observations)
        rewards = np.stack(rewards)
        returns = compute_returns(rewards, discount=discount)

        def _reshape(x: npt.NDArray) -> npt.NDArray:
            return (
                x.reshape(x.shape[0], -1, x.shape[-1])
                .swapaxes(0, 1)
                .reshape(*rollouts.rewards.shape)
            )

        coeffs = cls._fit_baseline(observations, returns)
        features = cls._extract_features(observations, reshape=False)

        return _reshape(features @ coeffs), _reshape(returns)

def swap_rollout_axes(rollout: Rollout, axis1: int, axis2: int) -> Rollout:
    return Rollout(
        *map(
            lambda x: x.swapaxes(axis1, axis2) if x is not None else None,
            rollout,
        )  # pyright: ignore[reportArgumentType]
    )


def to_padded_episode_batch(rollout: Rollout) -> Rollout:
    N = rollout.observations.shape[1]  # (:, task, ...)
    rollout = swap_rollout_axes(rollout, 0, 1)  # (task, timestep, ...)
    sequences = {
        field: [] for field in rollout._fields if getattr(rollout, field) is not None
    }
    episode_starts = rollout.dones.squeeze()
    episode_lengths = []

    for task in range(N):
        boundaries = np.argwhere(episode_starts[task]).squeeze()
        if boundaries.ndim == 0:
            # Single episode
            episode_lengths.append(len(episode_starts[task]))
            for field in rollout._fields:
                if (field_data := getattr(rollout, field)) is not None:
                    sequences[field].append(field_data[task])
        else:
            boundaries = boundaries[1:]
            episode_lengths.append(boundaries[0])
            episode_lengths += list(np.diff(boundaries))
            for field in rollout._fields:
                if (field_data := getattr(rollout, field)) is not None:
                    sequences[field] += np.array_split(field_data[task], boundaries)

    max_episode_length = max(episode_lengths)
    valids = np.ones((len(episode_lengths), max_episode_length), dtype=np.bool_)
    for field in sequences:
        for i, sequence in enumerate(sequences[field]):
            seq_len = len(sequence)
            sequences[field][i] = np.pad(
                sequence,
                ((0, max_episode_length - seq_len), (0, 0)),
                mode="constant",
                constant_values=0,
            )
            valids[i, seq_len:] = False

    sequences = {field: np.stack(sequences[field]) for field in sequences}
    rollout = Rollout(**sequences)
    rollout = rollout._replace(valids=valids.reshape(rollout.rewards.shape))
    return rollout


def to_overlapping_chunks(rollout: Rollout, chunk_len: int, overlap: int) -> Rollout:
    # Recommended by https://danijar.com/tips-for-training-recurrent-neural-networks/
    # HACK: Currently assumes there's only a single episode cause it's used for RL2
    assert overlap < chunk_len
    step = chunk_len - overlap

    T = rollout.observations.shape[0]  # (time, ...)
    starts = np.arange(0, T - overlap, step)

    sequences = {
        field: [] for field in rollout._fields if getattr(rollout, field) is not None
    }

    for s in starts:
        end = s + chunk_len
        if end > T:
            break
        for field in sequences:
            field_data = getattr(rollout, field)
            sequences[field].append(field_data[s:end])

    data = {field: np.stack(sequences[field]) for field in sequences}
    rollout = Rollout(**data)
    rollout = rollout._replace(valids=np.ones_like(rollout.rewards))
    return rollout


def to_episode_batch(rollout: Rollout, episode_length: int) -> Rollout:
    def _reshape(x: npt.NDArray) -> npt.NDArray:
        # Starting shape: (timestep, task, ...)
        x = x.swapaxes(0, 1)  # (task, timestep, ...)
        x = x.reshape(
            x.shape[0], -1, episode_length, x.shape[-1]
        )  # (task, episode, timestep, ...)
        x = x.reshape(-1, episode_length, x.shape[-1])  # (episode, timestep, ...)
        return x

    return Rollout(
        *map(
            lambda x: _reshape(x) if x is not None else None,
            rollout,
        )  # pyright: ignore[reportArgumentType]
    )


def dones_to_episode_starts(rollout: Rollout) -> Rollout:
    episode_starts = np.concatenate(
        (np.ones((1, *rollout.dones.shape[1:])), rollout.dones), axis=0
    )[:-1]
    return rollout._replace(dones=episode_starts)


def explained_variance(
    y_pred: Float[npt.NDArray, " total_num_steps"],
    y_true: Float[npt.NDArray, " total_num_steps"],
) -> float:
    # From SB3 https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/common/utils.py#L50
    assert y_true.ndim == 1 and y_pred.ndim == 1
    var_y = np.var(y_true)
    return np.nan if var_y == 0 else float(1 - np.var(y_true - y_pred) / var_y)
