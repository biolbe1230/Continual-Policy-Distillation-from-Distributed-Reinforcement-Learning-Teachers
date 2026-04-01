"""
Vision encoder for RoboTwin camera images.

Uses a **pretrained ResNet18** backbone (frozen, from torchvision) to extract
visual features.  Deterministic – no random init, no dependency on seed.

Feature dim per camera: 512 (ResNet18 average-pool output).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as models

RESNET_FEAT_DIM = 512  # ResNet18 average-pool output dimension


class PretrainedResNetEncoder:
    """Frozen pretrained ResNet18 feature extractor.

    Encodes (N_cam, H, W, 3) uint8 images → (N_cam * 512,) float32.
    All weights come from ImageNet-pretrained torchvision model and are
    never updated.
    """

    FEAT_DIM = RESNET_FEAT_DIM

    def __init__(self, num_cameras: int = 3, device: str = "cpu"):
        self.num_cameras = num_cameras
        self.device = torch.device(device)

        weights = models.ResNet18_Weights.DEFAULT
        resnet = models.resnet18(weights=weights)
        # Keep everything up to (and including) avg-pool; drop the FC.
        self.backbone = torch.nn.Sequential(*list(resnet.children())[:-1])
        self.backbone.eval().to(self.device)

        # ImageNet channel-wise normalisation constants
        self._mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device
        ).reshape(1, 3, 1, 1)
        self._std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device
        ).reshape(1, 3, 1, 1)

    # ------------------------------------------------------------------ #
    # internal
    # ------------------------------------------------------------------ #

    def _preprocess(self, imgs_uint8: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) uint8/float → (B, 3, 224, 224) normalised float32."""
        x = imgs_uint8.float() / 255.0
        x = (x - self._mean) / self._std
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(
                x, size=(224, 224), mode="bilinear", align_corners=False
            )
        return x

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def encode_single(self, images: np.ndarray) -> np.ndarray:
        """Encode one timestep of camera images.

        Args:
            images: (N_cam, H, W, 3) uint8

        Returns:
            (N_cam * 512,) float32
        """
        x = torch.from_numpy(images).permute(0, 3, 1, 2).to(self.device)
        x = self._preprocess(x)
        feats = self.backbone(x).flatten(1)          # (N_cam, 512)
        return feats.cpu().numpy().reshape(-1).astype(np.float32)

    @torch.inference_mode()
    def encode_batch(
        self,
        images: np.ndarray,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Encode a time-series of multi-camera observations.

        Args:
            images: (T, N_cam, H, W, 3) uint8

        Returns:
            (T, N_cam * 512) float32
        """
        T, N, H, W, C = images.shape
        flat = images.reshape(T * N, H, W, C)
        parts: list[np.ndarray] = []

        for start in range(0, len(flat), batch_size):
            chunk = flat[start : start + batch_size]
            x = torch.from_numpy(chunk).permute(0, 3, 1, 2).to(self.device)
            x = self._preprocess(x)
            feats = self.backbone(x).flatten(1)
            parts.append(feats.cpu().numpy())

        all_feats = np.concatenate(parts, axis=0)    # (T*N, 512)
        return all_feats.reshape(T, N * self.FEAT_DIM).astype(np.float32)


# ---------------------------------------------------------------------- #
# Convenience wrappers (used by train_bc, evaluate, train_cl, …)
# ---------------------------------------------------------------------- #

def init_vision_encoder(
    num_cameras: int = 3,
    device: str = "cpu",
    **_kwargs,
) -> PretrainedResNetEncoder:
    """Initialise the pretrained ResNet18 vision encoder.

    Extra keyword arguments (image_size, per_cam_feat, seed, …) are
    accepted but ignored so callers that used the old Flax-based API
    do not need to change their call-sites immediately.
    """
    print(f"[Vision] Loading pretrained ResNet18  (device={device})")
    return PretrainedResNetEncoder(num_cameras=num_cameras, device=device)


def precompute_image_features(
    images: np.ndarray,
    encoder: PretrainedResNetEncoder,
    batch_size: int = 128,
    **_kwargs,
) -> np.ndarray:
    """Pre-compute image features for a whole episode / dataset.

    Args:
        images: (T, N_cam, H, W, 3) uint8

    Returns:
        (T, N_cam * 512) float32
    """
    return encoder.encode_batch(images, batch_size=batch_size)
