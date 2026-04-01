from __future__ import annotations
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, TypedDict, Union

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

LogDict = dict[str, float | Float[Array, ""] | Histogram]
AuxPolicyOutputs = dict[str, npt.NDArray]
LayerActivationsDict = dict[str, Float[Array, "batch_size layer_dim"]]
Intermediates = dict[str, Union[tuple[LayerActivations, ...], "Intermediates"]]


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


GymVectorEnv = gym.vector.AsyncVectorEnv | gym.vector.SyncVectorEnv
EnvCheckpoint = list[tuple[str, dict[str, Any]]]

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


@dataclass
class TrajectorySelector:
    def select_topk_trajs(input_trajs: List[dict], k: int, score_method: str="", emb_method: str="base") -> List[dict]:
        # print(f"[EDER] Building features for {len(input_trajs)} trajectory...")
        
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

MT25_V3_shuffled = [
    "faucet-close-v3", 
    "button-press-wall-v3", 
    "pick-out-of-hole-v3", 
    "window-open-v3",
    "drawer-close-v3", 
    "coffee-button-v3", 
    "reach-v3", 
    "pick-place-wall-v3",
    "door-open-v3", 
    "lever-pull-v3", 
    "peg-insert-side-v3", 
    "dial-turn-v3",
    "button-press-topdown-wall-v3", 
    "push-v3", 
    "coffee-pull-v3", 
    "basketball-v3",
    "sweep-into-v3", 
    "faucet-open-v3", 
    "disassemble-v3", 
    "door-lock-v3",
    "stick-pull-v3", 
    "pick-place-v3", 
    "button-press-topdown-v3", 
    "window-close-v3",
    "drawer-open-v3"
]

# === 一行切换: MT25_V3 (原始顺序) | MT25_V3_shuffled (打乱顺序) ===
MT25_ACTIVE = MT25_V3

CT25_P1 = MT25_ACTIVE[0:5]
CT25_P2 = MT25_ACTIVE[5:10]
CT25_P3 = MT25_ACTIVE[10:15]
CT25_P4 = MT25_ACTIVE[15:20]
CT25_P5 = MT25_ACTIVE[20:25]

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
    "MT25": EnvOneHotEncoder(MT25_ACTIVE),
    "ML10": EnvOneHotEncoder(ML10_TRAIN),
    "ML25": EnvOneHotEncoder(ML25_TRAIN),
    "ML45": EnvOneHotEncoder(ML45_TRAIN),
}

ENVLIST = {
    "MT50": ALL_V3_ENVIRONMENTS,
    "MT10": MT10_V3,
    "MT25": MT25_ACTIVE,
    "ML10": ML10_TRAIN,
    "ML25": ML25_TRAIN,
    "ML45": ML45_TRAIN,
    "CT25_P1": CT25_P1,
    "CT25_P2": CT25_P2,
    "CT25_P3": CT25_P3,
    "CT25_P4": CT25_P4,
    "CT25_P5": CT25_P5,
}