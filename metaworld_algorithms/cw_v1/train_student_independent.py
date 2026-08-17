"""Continual World v1 independent baseline.

The independent baseline uses the same CPD student implementation, model, data
collection, and evaluation code, but trains on all CW tasks in a single stage.
That keeps the output artifacts compatible with ``test_cw.py`` and the shared
CW metrics while avoiding any continual anti-forgetting mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass

from metaworld_algorithms.train_student_v2 import Run as TrainStudentV2Run
from metaworld_algorithms.cw_v1.offline_data import OfflineDataRunMixin


@dataclass
class Run(OfflineDataRunMixin, TrainStudentV2Run):
    """CW-v1 independent/single-stage baseline."""

    use_replay: bool = False
    replay_ratio: float = 0.0
    replay_threshold: float = 0.0
    replay_buffer_capacity_episodes: int | None = None
    replay_buffer_replacement: str = "balanced_reservoir"
    use_expand: bool = False
    disable_param_freeze: bool = True

    def __post_init__(self) -> None:
        if self.use_replay:
            raise ValueError("CW-v1 independent baseline must not use ER replay.")
        regularization = str(
            getattr(self.central_algorithm_config, "continual_regularization", "none")
        ).lower()
        if regularization != "none":
            raise ValueError(
                "CW-v1 independent baseline uses no continual regularizer; "
                "set central_algorithm_config.continual_regularization='none'."
            )
        if self.curriculum_tasks is not None:
            expected_group_size = len(self.curriculum_tasks)
            if int(self.stage_group_size) != expected_group_size:
                raise ValueError(
                    "CW-v1 independent baseline trains all tasks in one stage; "
                    f"stage_group_size must be {expected_group_size}, got "
                    f"{self.stage_group_size}."
                )
        super().__post_init__()
