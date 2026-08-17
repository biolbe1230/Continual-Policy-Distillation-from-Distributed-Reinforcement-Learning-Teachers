"""Continual World v1 student training on the CPD pipeline.

This module keeps the student training loop aligned with
``metaworld_algorithms.train_student_v2`` while narrowing the Continual World
adapter to a single anti-forgetting mechanism: fixed-capacity ER.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from metaworld_algorithms.train_student_v2 import Run as TrainStudentV2Run
from metaworld_algorithms.cw_v1.offline_data import OfflineDataRunMixin


@dataclass
class Run(OfflineDataRunMixin, TrainStudentV2Run):
    """CW-v1 CPD student run with fixed-size ER as the only CL method."""

    use_replay: bool = True
    replay_ratio: float = 0.05
    replay_threshold: float = 0.5
    replay_buffer_capacity_episodes: Optional[int] = 200
    replay_buffer_replacement: str = "balanced_reservoir"
    use_expand: bool = False
    disable_param_freeze: bool = True

    def __post_init__(self) -> None:
        if not self.use_replay:
            raise ValueError("CW-v1 student training requires fixed-capacity ER.")
        if self.replay_buffer_capacity_episodes is None:
            raise ValueError(
                "CW-v1 ER must use an explicit fixed "
                "replay_buffer_capacity_episodes."
            )
        if int(self.replay_buffer_capacity_episodes) <= 0:
            raise ValueError("replay_buffer_capacity_episodes must be positive.")
        if str(self.replay_buffer_replacement).lower() != "balanced_reservoir":
            raise ValueError(
                "CW-v1 fixed ER only supports replay_buffer_replacement="
                "'balanced_reservoir'."
            )

        continual_regularization = str(
            getattr(self.central_algorithm_config, "continual_regularization", "none")
        ).lower()
        if continual_regularization != "none":
            raise ValueError(
                "CW-v1 student training only uses ER; set "
                "central_algorithm_config.continual_regularization='none'."
            )
        super().__post_init__()
