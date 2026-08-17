from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro

from metaworld_algorithms.envs import ContinualWorldV1Config


@dataclass(frozen=True)
class Args:
    task: str = "hammer-v1"
    seed: int = 0
    continual_world_root: Path = Path("/export/pgs/heqijun/continual_world")
    steps: int = 5


def main() -> None:
    args = tyro.cli(Args)
    cfg = ContinualWorldV1Config(
        env_id="CW1",
        task_name=args.task,
        tasks=[args.task],
        continual_world_root=args.continual_world_root,
        terminate_on_success=False,
        use_one_hot=False,
        vector_strategy="sync",
    )
    env = cfg.spawn(seed=args.seed)
    try:
        obs, info = env.reset(seed=args.seed)
        print("reset_obs_shape", obs.shape)
        print("reset_info_keys", sorted(info.keys()))
        print("action_space", env.single_action_space)
        print("observation_space", env.single_observation_space)

        for step_idx in range(args.steps):
            action = np.asarray([env.single_action_space.sample()])
            obs, reward, terminated, truncated, info = env.step(action)
            print(
                {
                    "step": step_idx,
                    "obs_shape": tuple(obs.shape),
                    "reward": np.asarray(reward).tolist(),
                    "terminated": np.asarray(terminated).tolist(),
                    "truncated": np.asarray(truncated).tolist(),
                    "info_keys": sorted(info.keys()),
                }
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
