from typing import Any, NamedTuple, Protocol, TypedDict

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from jaxtyping import Array, Float
from metaworld_algorithms.monitoring.utils import Histogram
from typing import List,Dict
Action = Float[np.ndarray, "... action_dim"]
Value = Float[np.ndarray, "... 1"]
LogProb = Float[np.ndarray, "... 1"]
Observation = Float[np.ndarray, "... obs_dim"]
RNNState = Float[np.ndarray, "... rnn_state_dim"]
LayerActivations = Float[Array, "batch_size layer_dim"]

type LogDict = dict[str, float | Float[Array, ""] | Histogram]
type AuxPolicyOutputs = dict[str, npt.NDArray]
type LayerActivationsDict = dict[str, Float[Array, "batch_size layer_dim"]]
type Intermediates = dict[str, tuple[LayerActivations, ...] | "Intermediates"]


class ReplayBufferSamples(NamedTuple):
    observations: Float[Observation, " batch"]
    actions: Float[Action, " batch"]
    next_observations: Float[Observation, " batch"]
    dones: Float[np.ndarray, "batch 1"]
    rewards: Float[np.ndarray, "batch 1"]


class Rollout(NamedTuple):
    # Standard timestep data
    observations: Float[Observation, "timestep task"]
    actions: Float[Action, "timestep task"]
    rewards: Float[np.ndarray, "timestep task 1"]
    dones: Float[np.ndarray, "timestep task 1"]

    # Auxiliary policy outputs
    log_probs: Float[LogProb, "timestep task"] | None = None
    means: Float[Action, "timestep task"] | None = None
    stds: Float[Action, "timestep task"] | None = None
    values: Float[np.ndarray, "timestep task 1"] | None = None
    rnn_states: Float[RNNState, "timestep task"] | None = None

    # Computed statistics about observed rewards
    returns: Float[np.ndarray, "timestep task 1"] | None = None
    advantages: Float[np.ndarray, "timestep task 1"] | None = None
    valids: Float[np.ndarray, "episode timestep 1"] | None = None

    @classmethod
    def from_list(cls, items: list) -> "Rollout":
        if Timestep.is_timestep(items[0]):
            items = list(map(lambda x: Timestep.to_rollout(x), items))
        return cls(*map(lambda *xs: np.stack(xs), *items))


class Timestep(NamedTuple):
    observation: npt.NDArray
    action: npt.NDArray
    reward: npt.NDArray
    terminated: npt.NDArray
    truncated: npt.NDArray
    aux_policy_outputs: dict[str, npt.NDArray]

    @classmethod
    def is_timestep(cls, item: Any) -> bool:
        return hasattr(item, "_fields") and item._fields == cls._fields

    @staticmethod
    def to_rollout(item: "Timestep") -> Rollout:
        log_probs = item.aux_policy_outputs.get("log_prob")
        if log_probs is not None:
            log_probs = log_probs[..., None]

        return Rollout(
            observations=item.observation,
            actions=item.action,
            rewards=item.reward[..., None],
            dones=item.truncated[..., None],
            log_probs=log_probs,
            means=item.aux_policy_outputs.get("mean"),
            stds=item.aux_policy_outputs.get("std"),
            values=item.aux_policy_outputs.get("value"),
        )


class Agent(Protocol):
    def eval_action(
        self, observations: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]: ...

    def reset(self, env_mask: npt.NDArray[np.bool_]) -> None: ...


class MetaLearningAgent(Agent, Protocol):
    def init(self) -> None: ...

    def adapt_action(
        self, observations: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], dict[str, npt.NDArray]]: ...

    def step(self, timestep: Timestep) -> None: ...

    def adapt(self) -> None: ...


class CheckpointMetadata(TypedDict):
    timestamp: str
    step: int
    episodes_ended: int


class RNGCheckpoint(TypedDict):
    python_rng_state: tuple[Any, ...]
    global_numpy_rng_state: dict[str, Any]


class ReplayBufferCheckpoint(TypedDict):
    data: dict[str, npt.NDArray[np.float32] | int | bool]
    rng_state: Any


type GymVectorEnv = gym.vector.AsyncVectorEnv | gym.vector.SyncVectorEnv
type EnvCheckpoint = list[tuple[str, dict[str, Any]]]

METAWORLD_ENV_NAMES = [
    "assembly-peg-v3",
    "basketball-v3",
    "bin-picking-v3",
    "box-close-v3",
    "button-press-topdown-v3",
    "button-press-topdown-wall-v3",
    "button-press-v3",
    "button-press-wall-v3",
    "coffee-pull-v3",
    "coffee-push-v3",
    "coffee-button-v3",
    "dial-turn-v3",
    "disassemble-peg-v3",
    "door-close-v3",
    "door-lock-v3",
    "door-unlock-v3",
    "door-v3",
    "drawer-close-v3",
    "drawer-open-v3",
    "faucet-close-v3",
    "faucet-open-v3",
    "hammer-v3",
    "hand-insert-v3",
    "handle-press-side-v3",
    "handle-press-v3",
    "handle-pull-side-v3",
    "handle-pull-v3",
    "lever-pull-v3",
    "peg-insert-side-v3",
    "peg-unplug-side-v3",
    "pick-out-of-hole-v3",
    "pick-place-v3",
    "pick-place-wall-v3",
    "plate-slide-back-side-v3",
    "plate-slide-back-v3",
    "plate-slide-side-v3",
    "plate-slide-v3",
    "push-back-v3",
    "push-v3",
    "push-wall-v3",
    "reach-v3",
    "reach-wall-v3",
    "shelf-place-v3",
    "soccer-v3",
    "stick-pull-v3",
    "stick-push-v3",
    "sweep-v3",
    "sweep-into-v3",
    "window-close-v3",
    "window-open-v3",
]


class EnvOneHotEncoder:
    def __init__(self, env_names: List[str]):
        """
        初始化 one-hot 编码器
        :param env_names: 环境名称列表
        """
        self.env_names = list(env_names)
        self.env2idx: Dict[str, int] = {name: idx for idx, name in enumerate(self.env_names)}
        self.one_hot_matrix = np.eye(len(self.env_names), dtype=np.float32)

    def encode(self, env_name: str) -> np.ndarray:
        """获取某个环境的 one-hot 向量"""
        if env_name not in self.env2idx:
            raise KeyError(f"环境 {env_name} 不在当前编码器集合中！")
        return self.one_hot_matrix[self.env2idx[env_name]]

    def decode(self, one_hot: np.ndarray) -> str:
        """从 one-hot 向量反解为环境名"""
        idx = int(np.argmax(one_hot))
        return self.env_names[idx]

    def get_index(self, env_name: str) -> int:
        """返回环境对应的索引"""
        return self.env2idx[env_name]

    def __len__(self):
        return len(self.env_names)

MT10_V3 = [
    "reach-v3", "push-v3", "pick-place-v3", "door-open-v3",
    "drawer-open-v3", "drawer-close-v3", "button-press-topdown-v3",
    "peg-insert-side-v3", "window-open-v3", "window-close-v3",
]

MT25_V3 = [
    "reach-v3", "push-v3", "pick-place-v3", "door-open-v3",
    "drawer-open-v3", "drawer-close-v3", "button-press-topdown-v3",
    "peg-insert-side-v3", "window-open-v3", "window-close-v3",
    "coffee-pull-v3", "pick-out-of-hole-v3", "disassemble-v3",
    "pick-place-wall-v3", "basketball-v3", "stick-pull-v3",
    "button-press-wall-v3", "faucet-open-v3", "door-lock-v3",
    "lever-pull-v3", "sweep-into-v3", "faucet-close-v3",
    "coffee-button-v3", "button-press-topdown-wall-v3", "dial-turn-v3",
]

CT25_P1 = MT25_V3[0:5]
CT25_P2 = MT25_V3[5:10]
CT25_P3 = MT25_V3[10:15]
CT25_P4 = MT25_V3[15:20]
CT25_P5 = MT25_V3[20:25]

CT25_PHASES = {
    "CT25_P1": CT25_P1,
    "CT25_P2": CT25_P2,
    "CT25_P3": CT25_P3,
    "CT25_P4": CT25_P4,
    "CT25_P5": CT25_P5,
}

ALL_V3_ENVIRONMENTS = [
    "reach-v3", "push-v3", "pick-place-v3", "door-open-v3",
    "drawer-open-v3", "drawer-close-v3", "button-press-topdown-v3", "peg-insert-side-v3",
    "window-open-v3", "window-close-v3", "coffee-pull-v3", "pick-out-of-hole-v3",
    "disassemble-v3", "pick-place-wall-v3", "basketball-v3", "stick-pull-v3",
    "button-press-wall-v3", "faucet-open-v3", "door-lock-v3", "lever-pull-v3",
    "sweep-into-v3", "faucet-close-v3", "coffee-button-v3", "button-press-topdown-wall-v3",
    "dial-turn-v3", "assembly-v3", "bin-picking-v3", "box-close-v3",
    "button-press-v3", "coffee-push-v3", "door-close-v3", "door-unlock-v3",
    "hand-insert-v3", "hammer-v3", "handle-press-side-v3", "handle-press-v3",
    "handle-pull-side-v3", "handle-pull-v3", "plate-slide-v3", "plate-slide-side-v3",
    "plate-slide-back-v3", "plate-slide-back-side-v3", "peg-unplug-side-v3", "soccer-v3",
    "stick-push-v3", "push-wall-v3", "push-back-v3", "reach-wall-v3",
    "shelf-place-v3", "sweep-v3",
]

ML10_TRAIN = [
    "reach-v3", "push-v3", "pick-place-v3", "door-open-v3",
    "drawer-close-v3", "button-press-topdown-v3", "peg-insert-side-v3",
    "window-open-v3", "sweep-v3", "basketball-v3",
]

ML25_TRAIN = [
    "reach-v3", "push-v3", "pick-place-v3", "door-open-v3", "drawer-open-v3",
    "drawer-close-v3", "button-press-topdown-v3", "peg-insert-side-v3",
    "window-open-v3", "window-close-v3", "coffee-pull-v3", "pick-out-of-hole-v3",
    "disassemble-v3", "pick-place-wall-v3", "basketball-v3", "stick-pull-v3",
    "button-press-wall-v3", "faucet-open-v3", "door-lock-v3", "lever-pull-v3",
    "sweep-into-v3", "faucet-close-v3", "coffee-button-v3",
    "button-press-topdown-wall-v3", "dial-turn-v3",
]

ML45_TRAIN = [
    "assembly-v3", "basketball-v3", "button-press-topdown-v3",
    "button-press-topdown-wall-v3", "button-press-v3", "button-press-wall-v3",
    "coffee-button-v3", "coffee-pull-v3", "coffee-push-v3", "dial-turn-v3",
    "disassemble-v3", "door-close-v3", "door-open-v3", "drawer-close-v3",
    "drawer-open-v3", "faucet-open-v3", "faucet-close-v3", "hammer-v3",
    "handle-press-side-v3", "handle-press-v3", "handle-pull-side-v3",
    "handle-pull-v3", "lever-pull-v3", "pick-place-wall-v3",
    "pick-out-of-hole-v3", "push-back-v3", "pick-place-v3", "plate-slide-v3",
    "plate-slide-side-v3", "plate-slide-back-v3", "plate-slide-back-side-v3",
    "peg-insert-side-v3", "peg-unplug-side-v3", "soccer-v3", "stick-push-v3",
    "stick-pull-v3", "push-wall-v3", "push-v3", "reach-wall-v3", "reach-v3",
    "shelf-place-v3", "sweep-into-v3", "sweep-v3", "window-open-v3",
    "window-close-v3",
]


# =====================
# 全局编码器字典
# =====================
ENCODERS = {
    "MT50": EnvOneHotEncoder(ALL_V3_ENVIRONMENTS),
    "MT10": EnvOneHotEncoder(MT10_V3),
    "MT25": EnvOneHotEncoder(MT25_V3),
    "ML10": EnvOneHotEncoder(ML10_TRAIN),
    "ML25": EnvOneHotEncoder(ML25_TRAIN),
    "ML45": EnvOneHotEncoder(ML45_TRAIN),
}

ENVLIST = {
    "MT50": ALL_V3_ENVIRONMENTS,
    "MT10": MT10_V3,
    "MT25": MT25_V3,
    "ML10": ML10_TRAIN,
    "ML25": ML25_TRAIN,
    "ML45": ML45_TRAIN,
    "CT25_P1": CT25_P1,
    "CT25_P2": CT25_P2,
    "CT25_P3": CT25_P3,
    "CT25_P4": CT25_P4,
    "CT25_P5": CT25_P5,
}