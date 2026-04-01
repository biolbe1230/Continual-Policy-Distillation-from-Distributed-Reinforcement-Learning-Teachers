"""Launch multi-token training (joint_action + L1 + z-score + multi_token fusion).

Usage:
    python -m robotwin.train_mt --gpu 6
    python -m robotwin.train_mt --gpu 6 --epochs 500 --tasks adjust_bottle
"""
from __future__ import annotations

import argparse
import os
import sys

# Parse --gpu BEFORE any CUDA import
def _parse_gpu():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu", type=str, default="6")
    args, _ = parser.parse_known_args()
    return args.gpu

os.environ["CUDA_VISIBLE_DEVICES"] = _parse_gpu()

import pathlib
from .config import RoboTwinDataConfig
from .train_bc import BCTrainConfig, train


class PiperDataConfig(RoboTwinDataConfig):
    """Override data path: demo_clean_piper (not _300)."""
    def task_data_dir(self, task: str) -> pathlib.Path:
        return self.data_root / task / "demo_clean_piper"


def main():
    parser = argparse.ArgumentParser(description="Multi-token BC training")
    parser.add_argument("--gpu", type=str, default="6", help="CUDA_VISIBLE_DEVICES")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--chunk_size", type=int, default=10)
    parser.add_argument("--tasks", nargs="+", default=["adjust_bottle"])
    parser.add_argument("--data_root", type=str,
                        default="/data/datasets/liyuxuan/Robotwin/Robotwin_Piper")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint dir to resume from (e.g. ./robotwin_ckpts/best)")
    parser.add_argument("--ckpt_dir", type=str, default="./robotwin_ckpts",
                        help="Directory to save checkpoints (best/ and final/)")
    args = parser.parse_args()

    data_cfg = PiperDataConfig(
        data_root=pathlib.Path(args.data_root),
        tasks=args.tasks,
    )

    cfg = BCTrainConfig(
        data_cfg=data_cfg,
        num_epochs=args.epochs,
        chunk_size=args.chunk_size,
        multi_token=True,
        cache_dir=None,
        ckpt_dir=pathlib.Path(args.ckpt_dir),
    )

    print(f"obs_dim = {cfg.obs_dim}")
    print(f"multi_token = {cfg.multi_token}")
    print(f"chunk_size = {cfg.chunk_size}")
    print(f"CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES')}")

    resume_path = pathlib.Path(args.resume) if args.resume else None
    train(cfg, resume_from=resume_path)


if __name__ == "__main__":
    main()
