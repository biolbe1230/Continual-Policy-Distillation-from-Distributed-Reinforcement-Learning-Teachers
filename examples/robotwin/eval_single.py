"""Evaluate a single-task RoboTwin BC checkpoint on validation data."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tyro

from robotwin.config import RoboTwinDataConfig, CAMERA_NAMES
from robotwin.evaluate import evaluate
from robotwin.train_bc import BCTrainConfig


@dataclass(frozen=True)
class Args:
    seed: int = 42
    task_name: str = "adjust_bottle"
    data_root: Path = Path("/data/datasets/liyuxuan/Robotwin/Robotwin_Piper")
    data_subdir: str = "demo_clean_piper"
    use_images: bool = True
    seq_len: int = 20
    max_episodes: int | None = None
    hidden_size: int = 256
    block_depth: int = 5
    num_experts: int = 8
    num_heads: int = 4
    multi_token: bool = False
    per_cam_feat: int = 64
    batch_size: int = 64
    val_ratio: float = 0.05
    ckpt_dir: Path = Path("./robotwin_ckpts/single_task")
    ckpt_name: str = "best"
    cache_dir: Path | None = Path("./robotwin_cache/single_task")


def main() -> None:
    args = tyro.cli(Args)
    data_subdir = args.data_subdir

    class SingleTaskDataConfig(RoboTwinDataConfig):
        def task_data_dir(self, task: str) -> Path:
            return self.data_root / task / data_subdir

    data_cfg = SingleTaskDataConfig(
        data_root=args.data_root,
        tasks=[args.task_name],
        seq_len=args.seq_len,
        use_images=args.use_images,
        cameras=CAMERA_NAMES,
        max_episodes_per_task=args.max_episodes,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    cfg = BCTrainConfig(
        data_cfg=data_cfg,
        hidden_size=args.hidden_size,
        seq_len=args.seq_len,
        block_depth=args.block_depth,
        num_experts=args.num_experts,
        num_heads=args.num_heads,
        multi_token=args.multi_token,
        per_cam_feat=args.per_cam_feat,
        batch_size=args.batch_size,
        seed=args.seed,
        ckpt_dir=args.ckpt_dir,
        cache_dir=args.cache_dir,
    )

    evaluate(cfg, ckpt_path=args.ckpt_dir / args.ckpt_name, tasks=[args.task_name])


if __name__ == "__main__":
    main()
