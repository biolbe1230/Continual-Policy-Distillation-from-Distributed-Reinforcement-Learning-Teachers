"""
Single-task overfitting test for RoboTwin BC.

Train on one task's data (e.g. adjust_bottle with piper) to verify the model
can memorize ~300-500 trajectories.  Uses aggressive settings: small batch,
many epochs, low val_ratio.
"""
import os
os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")

from dataclasses import dataclass
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import tyro

from robotwin.config import RoboTwinDataConfig, CAMERA_NAMES
from robotwin.train_bc import BCTrainConfig, train


@dataclass(frozen=True)
class Args:
    seed: int = 42
    # task
    task_name: str = "adjust_bottle"
    # data — the HDF5 files live under  data_root / task_name / data_subdir / data/
    data_root: Path = Path("/data/datasets/liyuxuan/Robotwin/Robotwin_Piper")
    data_subdir: str = "demo_clean_piper"   # subdirectory under task_name
    use_images: bool = True
    seq_len: int = 20
    max_episodes: int | None = None   # None = use all available
    # model
    hidden_size: int = 256
    block_depth: int = 5
    num_experts: int = 8
    num_heads: int = 4
    multi_token: bool = False
    per_cam_feat: int = 512
    # training — aggressive overfit settings
    learning_rate: float = 1e-4
    weight_decay: float = 0.0       # no regularisation for overfit test
    batch_size: int = 256
    num_epochs: int = 500
    eval_every: int = 5
    aux_loss_coef: float = 0.00001      # disable MoE aux loss for overfit
    val_ratio: float = 0.05         # keep 95% for training
    # output
    ckpt_dir: Path = Path("./robotwin_ckpts/single_task")
    cache_dir: Path | None = Path("./robotwin_cache/single_task_resnet")


def main() -> None:
    args = tyro.cli(Args)

    # Build a data config that points to the single task's directory.
    # We override task_data_dir via a subclass so the loader finds
    # <data_root>/<task_name>/<data_subdir>/data/*.hdf5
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
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        eval_every=args.eval_every,
        aux_loss_coef=args.aux_loss_coef,
        seed=args.seed,
        ckpt_dir=args.ckpt_dir,
        cache_dir=args.cache_dir,
    )

    train(cfg)


if __name__ == "__main__":
    main()
