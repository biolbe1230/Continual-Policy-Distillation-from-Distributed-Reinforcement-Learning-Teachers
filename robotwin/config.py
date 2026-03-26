"""
RoboTwin dataset configuration.
- 15 tasks, Piper dual-arm robot
- HDF5 demo data with endpose (proprioception) + camera images + joint actions
"""
import pathlib
from dataclasses import dataclass, field
from typing import List, Optional

# ─────────────── Task Definitions ───────────────

ROBOTWIN_TASKS: List[str] = [
    "click_bell",
    "handover_block",
    "handover_mic",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "pick_dual_bottles",
    "place_container_plate",
    "place_phone_stand",
    "press_stapler",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stamp_seal",
    "turn_switch",
]

# 3-stage continual-learning split (5 tasks each)
CL_STAGES: List[List[str]] = [
    ROBOTWIN_TASKS[0:5],   # click_bell … move_can_pot
    ROBOTWIN_TASKS[5:10],  # move_pillbottle_pad … place_phone_stand
    ROBOTWIN_TASKS[10:15], # press_stapler … turn_switch
]

# ─────────────── Data Dimensions ───────────────

# Proprioceptive state: left_endpose(7) + left_gripper(1)
#                      + right_endpose(7) + right_gripper(1) = 16
PROPRIO_DIM = 16

# Action: joint_action/vector = 14
ACTION_DIM = 14

# Image: 3 cameras (head, left, right)
CAMERA_NAMES = ["head_camera", "left_camera", "right_camera"]
IMAGE_SIZE = (128, 128)  # resize target
IMAGE_CHANNELS = 3

# ─────────────── Data Paths ───────────────

DEFAULT_DATA_ROOT = pathlib.Path("/data/datasets/liyuxuan/Robotwin/Robotwin_CL")


@dataclass
class RoboTwinDataConfig:
    """All knobs for loading RoboTwin demo data."""
    data_root: pathlib.Path = DEFAULT_DATA_ROOT
    tasks: List[str] = field(default_factory=lambda: ROBOTWIN_TASKS)
    seq_len: int = 20
    image_size: tuple = IMAGE_SIZE
    use_images: bool = True
    cameras: List[str] = field(default_factory=lambda: CAMERA_NAMES)
    max_episodes_per_task: Optional[int] = None   # None = load all valid
    val_ratio: float = 0.1                         # 10% for validation
    seed: int = 42

    @property
    def proprio_dim(self) -> int:
        return PROPRIO_DIM

    @property
    def action_dim(self) -> int:
        return ACTION_DIM

    def task_data_dir(self, task: str) -> pathlib.Path:
        return self.data_root / task / "demo_clean_piper_300"

    def task_hdf5_dir(self, task: str) -> pathlib.Path:
        return self.task_data_dir(task) / "data"

    def task_seed_file(self, task: str) -> pathlib.Path:
        return self.task_data_dir(task) / "seed.txt"
