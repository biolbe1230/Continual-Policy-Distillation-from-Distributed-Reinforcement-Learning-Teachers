"""
JAX Policy Inference Server for RoboTwin Isaac Sim evaluation.

Runs in the Robotwin conda environment (JAX + Flax).
Loads trained SeqTransformerPolicy checkpoint + vision encoder,
serves action predictions over HTTP for the Isaac Sim rollout client.

Usage:
    python -m robotwin.policy_server \
        --ckpt ./robotwin_ckpts/best \
        --port 5050 \
        --use-images \
        --gpu 4
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import pathlib
import sys
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional

import numpy as np


def _setup_jax(gpu_id: int, platform: str):
    """Configure JAX env vars before import.

    platform:
        auto: let JAX choose the best available backend.
        cuda: force CUDA on the selected GPU.
        cpu: force CPU execution.
    """
    os.environ.setdefault("JAX_SKIP_CUDA_CONSTRAINTS_CHECK", "1")

    if platform == "cuda":
        os.environ["JAX_PLATFORMS"] = "cuda"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    elif platform == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ.pop("JAX_PLATFORMS", None)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)


# ─────────────── Inference Engine ───────────────

class PolicyEngine:
    """Loads checkpoint + vision encoder, runs sequenced inference."""

    def __init__(
        self,
        ckpt_path: pathlib.Path,
        use_images: bool = True,
        per_cam_feat: int = 64,
        num_cameras: int = 3,
        seq_len: int = 20,
        hidden_size: int = 256,
        block_depth: int = 5,
        num_experts: int = 8,
        num_heads: int = 4,
        moe_dim: int = 256,
        seed: int = 42,
    ):
        import jax
        import jax.numpy as jnp
        import orbax.checkpoint as ocp

        from .policy import (
            SeqTransformerPolicy,
            SeqTransformerPolicyConfig,
            SwitchTransformerBlockConfig,
        )
        from .vision_encoder import MultiCamEncoder, init_vision_encoder
        from .config import ACTION_DIM, PROPRIO_DIM

        self.use_images = use_images
        self.seq_len = seq_len
        self.per_cam_feat = per_cam_feat
        self.num_cameras = num_cameras

        obs_dim = PROPRIO_DIM + (num_cameras * per_cam_feat if use_images else 0)
        self.obs_dim = obs_dim

        # ── Vision encoder (same seed → same random params as training) ──
        self.enc = None
        self.enc_params = None
        self._zero_image_features = None
        if use_images:
            print("[Server] Initialising vision encoder …")
            self.enc, self.enc_params = init_vision_encoder(
                image_size=(128, 128),
                num_cameras=num_cameras,
                per_cam_feat=per_cam_feat,
                seed=seed,
            )
            self._encode_batch = jax.jit(
                lambda params, imgs: jax.vmap(
                    lambda x: self.enc.apply(params, x)
                )(imgs)
            )
            self._zero_image_features = np.zeros(num_cameras * per_cam_feat, dtype=np.float32)

        # ── Policy network ──
        print("[Server] Building policy …")
        policy_cfg = SeqTransformerPolicyConfig(
            network_config=SwitchTransformerBlockConfig(
                dim=moe_dim,
                use_aux_loss=False,
                num_experts=num_experts,
                num_heads=num_heads,
                causal=True,
                mult=4,
                layer_norm_exp=False,
            ),
            block_depth=block_depth,
            use_tanh=False,
        )
        self.net = SeqTransformerPolicy(
            action_dim=ACTION_DIM,
            config=policy_cfg,
            hidden_dim=hidden_size,
            seq_len=seq_len,
        )

        params_template = self.net.init(
            jax.random.PRNGKey(seed),
            jnp.zeros((1, seq_len, obs_dim), dtype=jnp.float32),
        )

        # ── Load checkpoint ──
        print(f"[Server] Loading checkpoint from {ckpt_path} …")
        self.params = ocp.PyTreeCheckpointer().restore(
            str(ckpt_path.absolute()),
            args=ocp.args.PyTreeRestore(
                item=params_template,
                restore_args=ocp.checkpoint_utils.construct_restore_args(params_template),
            ),
        )
        n_params = sum(x.size for x in jax.tree_util.tree_leaves(self.params))
        print(f"[Server] Parameters: {n_params:,}  obs_dim={obs_dim}")

        # ── JIT compiled forward ──
        @jax.jit
        def _predict(params, obs_seq):
            # obs_seq: (1, seq_len, obs_dim)
            dist, _ = self.net.apply(params, obs_seq, deterministic=True)
            return dist.mode()  # (1, action_dim)

        self._predict = _predict

        # ── Observation history buffer ──
        self._history: list[np.ndarray] = []

    def reset(self):
        """Clear observation history (call at episode start)."""
        self._history.clear()

    def predict(
        self,
        proprio: np.ndarray,
        images: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Run one step of policy inference.

        Args:
            proprio: (16,) float32 — end-effector poses + grippers
            images:  (3, H, W, 3) uint8 — camera images (if use_images)

        Returns:
            action: (14,) float32
        """
        import jax.numpy as jnp

        # ── Build observation vector ──
        if self.use_images and images is not None:
            # images: (N_cam, H, W, 3) uint8 → float32 [0,1]
            imgs_f32 = images.astype(np.float32) / 255.0
            imgs_batch = jnp.array(imgs_f32[np.newaxis])  # (1, N_cam, H, W, 3)
            feats = np.array(self._encode_batch(self.enc_params, imgs_batch))[0]
            obs = np.concatenate([proprio, feats])  # (obs_dim,)
        elif self.use_images:
            obs = np.concatenate([proprio, self._zero_image_features])
        else:
            obs = proprio.copy()

        # ── Append to history ──
        self._history.append(obs.astype(np.float32))

        # ── Pad or truncate to seq_len ──
        if len(self._history) > self.seq_len:
            self._history = self._history[-self.seq_len :]

        if len(self._history) < self.seq_len:
            pad = [self._history[0]] * (self.seq_len - len(self._history))
            seq = np.stack(pad + self._history)
        else:
            seq = np.stack(self._history)

        # ── Forward pass ──
        obs_seq = jnp.array(seq[np.newaxis])  # (1, seq_len, obs_dim)
        action = np.array(self._predict(self.params, obs_seq))[0]  # (action_dim,)
        return action


# ─────────────── HTTP Server ───────────────

_engine: Optional[PolicyEngine] = None


class PolicyHandler(BaseHTTPRequestHandler):
    """Simple JSON-over-HTTP handler."""

    def log_message(self, fmt, *args):
        # Suppress per-request logging
        pass

    def _send_json(self, data: dict, status: int = 200):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        return json.loads(raw)

    def do_POST(self):
        if self.path == "/reset":
            _engine.reset()
            self._send_json({"status": "ok"})

        elif self.path == "/predict":
            data = self._read_json()

            proprio = np.array(data["proprio"], dtype=np.float32)

            images = None
            if "images_b64" in data and data["images_b64"]:
                shape = tuple(data["images_shape"])
                raw = base64.b64decode(data["images_b64"])
                images = np.frombuffer(raw, dtype=np.uint8).reshape(shape)

            action = _engine.predict(proprio, images)

            self._send_json({
                "action": action.tolist(),
            })

        elif self.path == "/health":
            self._send_json({"status": "ready"})

        else:
            self._send_json({"error": "unknown endpoint"}, 404)

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"status": "ready"})
        else:
            self._send_json({"error": "use POST"}, 405)


class ReusableHTTPServer(HTTPServer):
    allow_reuse_address = True


def serve(engine: PolicyEngine, port: int = 5050):
    global _engine
    _engine = engine
    server = ReusableHTTPServer(("0.0.0.0", port), PolicyHandler)
    print(f"[Server] Listening on http://0.0.0.0:{port}")
    print(f"  POST /reset    — clear history")
    print(f"  POST /predict  — obs → action")
    print(f"  GET  /health   — readiness check")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Server] Shutting down.")
        server.server_close()


# ─────────────── CLI ───────────────

def main():
    parser = argparse.ArgumentParser(description="RoboTwin JAX Policy Server")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to orbax checkpoint dir")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--gpu", type=int, default=4, help="CUDA device id")
    parser.add_argument(
        "--platform",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Execution backend for JAX. 'auto' falls back to CPU if CUDA is unavailable.",
    )
    parser.add_argument("--no-images", action="store_true", help="Disable image features")
    parser.add_argument("--seq-len", type=int, default=20)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--per-cam-feat", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _setup_jax(args.gpu, args.platform)

    engine = PolicyEngine(
        ckpt_path=pathlib.Path(args.ckpt),
        use_images=not args.no_images,
        per_cam_feat=args.per_cam_feat,
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        num_experts=args.num_experts,
        seed=args.seed,
    )

    serve(engine, port=args.port)


if __name__ == "__main__":
    main()
