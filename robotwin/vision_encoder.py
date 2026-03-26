"""
Lightweight CNN vision encoder for RoboTwin camera images.

Takes (T, N_cam, H, W, 3) uint8 images and produces (T, feat_dim) float32 features.
Implemented in pure Flax/JAX so it can be composed with the rest of the pipeline,
but we also provide a numpy batch-inference helper for pre-computing features.
"""
from __future__ import annotations

from functools import partial
from typing import Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


class SmallCNN(nn.Module):
    """A small CNN that maps (H, W, 3) → (feat_dim,)."""
    feat_dim: int = 64

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        # x: (H, W, 3) float32 in [0, 1]
        x = nn.Conv(32, kernel_size=(5, 5), strides=(2, 2))(x)
        x = nn.relu(x)
        x = nn.Conv(64, kernel_size=(3, 3), strides=(2, 2))(x)
        x = nn.relu(x)
        x = nn.Conv(64, kernel_size=(3, 3), strides=(2, 2))(x)
        x = nn.relu(x)
        # Global average pool
        x = jnp.mean(x, axis=(-3, -2))  # (64,)
        x = nn.Dense(self.feat_dim)(x)
        x = nn.relu(x)
        return x


class MultiCamEncoder(nn.Module):
    """Encode N cameras by applying a shared CNN then concatenating."""
    num_cameras: int = 3
    per_cam_feat: int = 64

    def setup(self):
        self.cnn = SmallCNN(feat_dim=self.per_cam_feat)

    def __call__(self, images: jax.Array) -> jax.Array:
        """images: (N_cam, H, W, 3) float32 in [0, 1] → (N_cam * per_cam_feat,)"""
        feats = []
        for i in range(self.num_cameras):
            feats.append(self.cnn(images[i]))
        return jnp.concatenate(feats, axis=-1)


# ─────────────── The combined observation encoder ───────────────

class VisionProprioEncoder(nn.Module):
    """Maps proprioception + multi-camera images to a single feature vector.

    proprio: (proprio_dim,)  float32
    images:  (N_cam, H, W, 3) float32 [0, 1]
    → output: (proprio_dim + num_cameras * per_cam_feat,)
    """
    proprio_dim: int = 16
    num_cameras: int = 3
    per_cam_feat: int = 64

    def setup(self):
        self.cam_encoder = MultiCamEncoder(
            num_cameras=self.num_cameras,
            per_cam_feat=self.per_cam_feat,
        )

    def __call__(self, proprio: jax.Array, images: jax.Array) -> jax.Array:
        img_feat = self.cam_encoder(images)
        return jnp.concatenate([proprio, img_feat], axis=-1)

    @property
    def output_dim(self) -> int:
        return self.proprio_dim + self.num_cameras * self.per_cam_feat


# ─────────────── Numpy pre-computation helper ───────────────

@partial(jax.jit, static_argnames=("num_cameras", "per_cam_feat"))
def _encode_image_batch(
    params: dict,
    imgs: jax.Array,
    *,
    num_cameras: int,
    per_cam_feat: int,
) -> jax.Array:
    encoder = MultiCamEncoder(num_cameras=num_cameras, per_cam_feat=per_cam_feat)
    return jax.vmap(lambda x: encoder.apply(params, x))(imgs)


def precompute_image_features(
    images: np.ndarray,
    params: dict,
    per_cam_feat: int = 64,
    num_cameras: int = 3,
    batch_size: int = 64,
) -> np.ndarray:
    """Pre-compute image features for a whole episode/dataset.

    Args:
        images: (T, N_cam, H, W, 3) uint8
        params: Flax params for MultiCamEncoder
        per_cam_feat: per-camera feature dim
        num_cameras: number of cameras
        batch_size: batch size for inference

    Returns:
        (T, num_cameras * per_cam_feat) float32
    """
    T = images.shape[0]
    imgs_f32 = images.astype(np.float32) / 255.0
    all_feats = []

    for start in range(0, T, batch_size):
        end = min(start + batch_size, T)
        batch_np = imgs_f32[start:end]
        actual_size = batch_np.shape[0]

        if actual_size < batch_size:
            pad_shape = (batch_size - actual_size, *batch_np.shape[1:])
            padding = np.zeros(pad_shape, dtype=batch_np.dtype)
            batch_np = np.concatenate([batch_np, padding], axis=0)

        batch = jnp.array(batch_np)
        feats = _encode_image_batch(
            params,
            batch,
            num_cameras=num_cameras,
            per_cam_feat=per_cam_feat,
        )
        all_feats.append(np.array(feats[:actual_size]))

    return np.concatenate(all_feats, axis=0)


def init_vision_encoder(
    image_size: Tuple[int, int] = (128, 128),
    num_cameras: int = 3,
    per_cam_feat: int = 64,
    seed: int = 42,
) -> Tuple[MultiCamEncoder, dict]:
    """Initialize a MultiCamEncoder and return (module, params)."""
    encoder = MultiCamEncoder(num_cameras=num_cameras, per_cam_feat=per_cam_feat)
    rng = jax.random.PRNGKey(seed)
    dummy = jnp.zeros((num_cameras, image_size[0], image_size[1], 3), dtype=jnp.float32)
    params = encoder.init(rng, dummy)
    return encoder, params
