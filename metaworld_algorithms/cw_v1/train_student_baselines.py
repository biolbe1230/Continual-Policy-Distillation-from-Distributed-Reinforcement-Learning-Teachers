"""Continual World v1 CPD baselines.

These runs share the same student pipeline and hyperparameters as the fixed-ER
CW run. The only intended difference is the anti-forgetting mechanism selected
by ``baseline``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from metaworld_algorithms.train_student_v2 import Run as TrainStudentV2Run
from metaworld_algorithms.cw_v1.offline_data import OfflineDataRunMixin

BaselineName = Literal["finetune", "ewc", "kl"]


@dataclass
class Run(OfflineDataRunMixin, TrainStudentV2Run):
    """CW-v1 baseline run for finetuning, EWC, and KL regularization."""

    baseline: BaselineName = "finetune"
    use_replay: bool = False
    replay_ratio: float = 0.0
    replay_threshold: float = 0.0
    replay_buffer_capacity_episodes: int | None = None
    replay_buffer_replacement: str = "balanced_reservoir"
    use_expand: bool = False
    disable_param_freeze: bool = True

    def __post_init__(self) -> None:
        baseline = str(self.baseline).lower()
        if baseline not in {"finetune", "ewc", "kl"}:
            raise ValueError(
                "CW-v1 baseline must be one of ['finetune', 'ewc', 'kl']; "
                f"got {self.baseline!r}."
            )
        if self.use_replay:
            raise ValueError(
                "CW-v1 finetune/EWC/KL baselines must not use ER replay."
            )

        regularization = str(
            getattr(self.central_algorithm_config, "continual_regularization", "none")
        ).lower()
        expected_regularization = {
            "finetune": "none",
            "ewc": "ewc",
            "kl": "kl",
        }[baseline]
        if regularization != expected_regularization:
            raise ValueError(
                f"CW-v1 {baseline} baseline expects "
                "central_algorithm_config.continual_regularization="
                f"{expected_regularization!r}, got {regularization!r}."
            )
        if baseline == "ewc" and float(getattr(self.central_algorithm_config, "ewc_lambda", 0.0)) <= 0.0:
            raise ValueError("CW-v1 EWC baseline requires ewc_lambda > 0.")
        if baseline == "kl" and float(getattr(self.central_algorithm_config, "kl_lambda", 0.0)) <= 0.0:
            raise ValueError("CW-v1 KL baseline requires kl_lambda > 0.")

        super().__post_init__()
