from __future__ import annotations

import sys
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Callable
from typing_extensions import override

import gymnasium as gym
import numpy as np
from gymnasium.vector import AutoresetMode

from metaworld_algorithms.config.envs import EnvConfig
from metaworld_algorithms.cw_v1.tasks import CW_TASK_SEQS
from metaworld_algorithms.types import Agent, GymVectorEnv


class _OldGymToGymnasium(gym.Env):
    """Adapter for Continual World's old gym API.

    Continual World v1 uses ``gym`` environments returning
    ``obs, reward, done, info``. SuperLongCPD expects Gymnasium-style envs.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        env: Any,
        task_name: str,
        task_key: str | None,
        terminate_on_success: bool,
        target_observation_dim: int | None = None,
    ) -> None:
        self.env = env
        self.task_name = task_name
        self.task_key = task_key or task_name
        self.terminate_on_success = bool(terminate_on_success)
        self.target_observation_dim = target_observation_dim
        obs_low = np.asarray(env.observation_space.low, dtype=np.float32)
        obs_high = np.asarray(env.observation_space.high, dtype=np.float32)
        if (
            self.target_observation_dim is not None
            and obs_low.shape[-1] > self.target_observation_dim
        ):
            obs_low = obs_low[..., : self.target_observation_dim]
            obs_high = obs_high[..., : self.target_observation_dim]
        self.observation_space = gym.spaces.Box(
            low=obs_low,
            high=obs_high,
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=np.asarray(env.action_space.low, dtype=np.float32),
            high=np.asarray(env.action_space.high, dtype=np.float32),
            dtype=np.float32,
        )
        self._episode_return = 0.0
        self._episode_length = 0

    def _format_obs(self, obs: Any) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        if (
            self.target_observation_dim is not None
            and obs.shape[-1] > self.target_observation_dim
        ):
            obs = obs[..., : self.target_observation_dim]
        return obs

    def toggle_terminate_on_success(self, value: bool) -> None:
        self.terminate_on_success = bool(value)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        del options
        if seed is not None and hasattr(self.env, "seed"):
            self.env.seed(seed)
        self._episode_return = 0.0
        self._episode_length = 0
        obs = self.env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        return self._format_obs(obs), {}

    def step(self, action):
        obs, reward, done, info = self.env.step(np.asarray(action, dtype=np.float32))
        success = bool(info.get("success", False))
        done = bool(done or (self.terminate_on_success and success))
        self._episode_return += float(reward)
        self._episode_length += 1

        info = {"success": success}
        if done:
            info["episode"] = {
                "r": float(self._episode_return),
                "l": int(self._episode_length),
            }
        return (
            self._format_obs(obs),
            float(reward),
            done,
            False,
            info,
        )

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()


@dataclass(frozen=True)
class ContinualWorldV1Config(EnvConfig):
    """Strict Continual World v1 environment config for SuperLongCPD.

    This config intentionally reuses the official ``continualworld.envs``
    constructors. It therefore requires an environment with old ``gym``,
    ``mujoco_py``, and the pinned MetaWorld commit used by Continual World.
    """

    env_id: str = "CW10"
    task_name: str | None = None
    tasks: list[str] | None = None
    # Optional stable identities for repeated tasks.  ``tasks`` remains the
    # concrete Continual World task sequence used to create environments.
    task_keys: list[str] | None = None
    continual_world_root: Path | None = None
    randomization: str = "random_init_all"
    vector_strategy: str = "sync"
    max_episode_steps: int = 200
    use_one_hot: bool = False

    @property
    def env_name(self) -> str | None:
        return self.task_name

    @cached_property
    @override
    def action_space(self) -> gym.Space:
        return gym.spaces.Box(
            low=np.array([-1.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    @cached_property
    @override
    def observation_space(self) -> gym.Space:
        obs_dim = 12
        if self.use_one_hot:
            obs_dim += len(self.task_sequence)
        return gym.spaces.Box(
            low=np.full((obs_dim,), -np.inf, dtype=np.float32),
            high=np.full((obs_dim,), np.inf, dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def task_sequence(self) -> list[str]:
        if self.tasks is not None:
            return list(self.tasks)
        if self.task_name is not None:
            return [self.task_name]
        if self.env_id not in CW_TASK_SEQS:
            raise ValueError(
                f"Unknown CW task sequence {self.env_id!r}. "
                f"Available: {sorted(CW_TASK_SEQS)}"
            )
        return list(CW_TASK_SEQS[self.env_id])

    def make_single_task_config(
        self,
        task_name: str,
        *,
        terminate_on_success: bool,
    ) -> "ContinualWorldV1Config":
        return ContinualWorldV1Config(
            env_id="CW1",
            task_name=task_name,
            tasks=[task_name],
            task_keys=[task_name],
            continual_world_root=self.continual_world_root,
            randomization=self.randomization,
            vector_strategy=self.vector_strategy,
            use_one_hot=False,
            max_episode_steps=self.max_episode_steps,
            evaluation_num_episodes=self.evaluation_num_episodes,
            terminate_on_success=terminate_on_success,
        )

    def make_task_list_config(
        self,
        tasks: list[str],
        *,
        terminate_on_success: bool,
        task_keys: list[str] | None = None,
    ) -> "ContinualWorldV1Config":
        return ContinualWorldV1Config(
            env_id=self.env_id,
            task_name=None,
            tasks=list(tasks),
            task_keys=(list(task_keys) if task_keys is not None else list(tasks)),
            continual_world_root=self.continual_world_root,
            randomization=self.randomization,
            vector_strategy=self.vector_strategy,
            use_one_hot=self.use_one_hot,
            max_episode_steps=self.max_episode_steps,
            evaluation_num_episodes=self.evaluation_num_episodes,
            terminate_on_success=terminate_on_success,
        )

    def _import_cw_envs(self):
        if self.continual_world_root is not None:
            root = str(Path(self.continual_world_root).expanduser().resolve())
            if root not in sys.path:
                sys.path.insert(0, root)
        try:
            from continualworld.envs import get_single_env
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Cannot import continualworld.envs. For strict CW-v1 you need "
                "the Continual World dependencies: old gym, mujoco_py, and the "
                "pinned MetaWorld version from ~/continual_world/setup.py."
            ) from exc
        return get_single_env

    def _make_env_fn(
        self,
        task_name: str,
        task_key: str,
        one_hot_idx: int,
        one_hot_len: int,
        target_observation_dim: int,
    ) -> Callable:
        def make_env():
            get_single_env = self._import_cw_envs()
            old_env = get_single_env(
                task_name,
                one_hot_idx=one_hot_idx,
                one_hot_len=one_hot_len,
                randomization=self.randomization,
            )
            return _OldGymToGymnasium(
                old_env,
                task_name=task_name,
                task_key=task_key,
                terminate_on_success=self.terminate_on_success,
                target_observation_dim=target_observation_dim,
            )

        return make_env

    @override
    def spawn(
        self,
        seed: int = 1,
        vector_strategy: str | None = None,
        num_envs: int | None = None,
    ) -> GymVectorEnv:
        tasks = self.task_sequence
        if self.task_name is not None and num_envs is not None:
            tasks = [self.task_name for _ in range(max(1, int(num_envs)))]
        task_keys = list(self.task_keys) if self.task_keys is not None else list(tasks)
        if self.task_name is not None and num_envs is not None:
            task_keys = [task_keys[0] for _ in range(max(1, int(num_envs)))]
        if len(task_keys) != len(tasks):
            raise ValueError(
                "task_keys must have the same length as the concrete task sequence."
            )
        one_hot_len = len(tasks) if self.use_one_hot else 1
        target_observation_dim = int(self.observation_space.shape[-1])
        env_fns = [
            self._make_env_fn(
                task_name,
                task_key,
                one_hot_idx=(idx if self.use_one_hot else 0),
                one_hot_len=one_hot_len,
                target_observation_dim=target_observation_dim,
            )
            for idx, (task_name, task_key) in enumerate(zip(tasks, task_keys))
        ]
        strategy = vector_strategy or self.vector_strategy
        vector_cls = gym.vector.AsyncVectorEnv if strategy == "async" else gym.vector.SyncVectorEnv
        vector_kwargs = {"autoreset_mode": AutoresetMode.SAME_STEP}
        if len(set(tasks)) > 1:
            vector_kwargs["observation_mode"] = "different"
        envs = vector_cls(env_fns, **vector_kwargs)
        envs.reset(seed=seed)
        return envs

    @override
    def evaluate(
        self,
        envs: GymVectorEnv,
        agent: Agent,
        num_episodes: int = 50,
    ) -> tuple[float, float, dict[str, float]]:
        terminate_on_success = np.all(envs.get_attr("terminate_on_success")).item()
        envs.call("toggle_terminate_on_success", True)

        obs, _ = envs.reset()
        agent.reset(np.ones(envs.num_envs, dtype=np.bool_))

        task_keys = list(envs.get_attr("task_key"))
        successes = {task_key: 0 for task_key in set(task_keys)}
        episodic_returns: dict[str, list[float]] = {
            task_key: [] for task_key in set(task_keys)
        }

        while any(len(values) < num_episodes for values in episodic_returns.values()):
            actions = agent.eval_action(obs)
            obs, _, terminations, truncations, infos = envs.step(actions)
            dones = np.logical_or(terminations, truncations)
            agent.reset(dones)

            final_info = infos.get("final_info", {})
            for env_idx, done in enumerate(dones):
                if not done:
                    continue
                task_key = task_keys[env_idx]
                episode_info = final_info.get("episode", {})
                returns = episode_info.get("r", np.zeros((envs.num_envs,)))
                success = final_info.get("success", np.zeros((envs.num_envs,), dtype=bool))
                episodic_returns[task_key].append(float(returns[env_idx]))
                if len(episodic_returns[task_key]) <= num_episodes:
                    successes[task_key] += int(success[env_idx])

        success_rate_per_task = {
            task_key: task_successes / num_episodes
            for task_key, task_successes in successes.items()
        }
        mean_success_rate = float(np.mean(list(success_rate_per_task.values())))
        mean_returns = float(
            np.mean(
                [
                    value
                    for returns in episodic_returns.values()
                    for value in returns[:num_episodes]
                ]
            )
        )
        envs.call("toggle_terminate_on_success", terminate_on_success)
        return mean_success_rate, mean_returns, success_rate_per_task
