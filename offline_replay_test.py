"""Offline replay: feed cached training obs through the model and compare."""
import os
os.environ["JAX_PLATFORMS"] = "cuda"
os.environ["JAX_SKIP_CUDA_CONSTRAINTS_CHECK"] = "1"

import numpy as np
import jax
import jax.numpy as jnp
from flax import serialization
from pathlib import Path

from robotwin.policy import (
    SeqTransformerPolicy,
    SeqTransformerPolicyConfig,
    SwitchTransformerBlockConfig,
)
from robotwin.config import ACTION_DIM

CKPT_PATH = Path("robotwin_ckpts/single_task/best/params.msgpack")
CACHE_PATH = Path("robotwin_cache/single_task_resnet/adjust_bottle.npz")
SEQ_LEN = 20
OBS_DIM = 1552
HIDDEN_SIZE = 256
BLOCK_DEPTH = 5
NUM_EXPERTS = 8
NUM_HEADS = 4
MOE_DIM = 256
PER_CAM_FEAT = 512
NUM_CAMERAS = 3
SEED = 42

data = np.load(str(CACHE_PATH))
observations = data["observations"]
actions = data["actions"]
dones = data["dones"]
episode_ids = data["episode_ids"]
print(f"Loaded cache: obs={observations.shape}, act={actions.shape}")

policy_cfg = SeqTransformerPolicyConfig(
    network_config=SwitchTransformerBlockConfig(
        dim=MOE_DIM, use_aux_loss=False, num_experts=NUM_EXPERTS,
        num_heads=NUM_HEADS, causal=True, mult=4, layer_norm_exp=False,
    ),
    block_depth=BLOCK_DEPTH,
    multi_token=False,
    proprio_dim=16,
    per_cam_feat=PER_CAM_FEAT,
    num_cameras=NUM_CAMERAS,
    use_tanh=False,
)
net = SeqTransformerPolicy(
    action_dim=ACTION_DIM, config=policy_cfg,
    hidden_dim=HIDDEN_SIZE, seq_len=SEQ_LEN,
)
params_template = net.init(
    jax.random.PRNGKey(SEED),
    jnp.zeros((1, SEQ_LEN, OBS_DIM), dtype=jnp.float32),
)

with open(CKPT_PATH, "rb") as f:
    params = serialization.from_bytes(params_template, f.read())
n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
print(f"Model params: {n_params:,}")

@jax.jit
def predict(params, obs_seq):
    dist = net.apply(params, obs_seq)
    return dist.mode()

ep0_mask = episode_ids == episode_ids[0]
ep0_obs = observations[ep0_mask]
ep0_act = actions[ep0_mask]
T = ep0_obs.shape[0]
print(f"\nEpisode 0: T={T} steps, episode_id={episode_ids[0]}")

obs_cache = []
for t in range(min(T, 20)):
    obs_cache.append(ep0_obs[t])
    if len(obs_cache) < SEQ_LEN:
        pad = [np.zeros(OBS_DIM, dtype=np.float32)] * (SEQ_LEN - len(obs_cache))
        seq = np.stack(pad + list(obs_cache), axis=0)
    else:
        seq = np.stack(list(obs_cache[-SEQ_LEN:]), axis=0)
    seq_jax = jnp.array(seq[None], dtype=jnp.float32)
    pred = predict(params, seq_jax)
    pred_action = np.array(pred[0, -1, :])
    gt = ep0_act[t]
    mse = float(np.mean((pred_action - gt) ** 2))
    gt_s = np.array2string(gt, precision=4, suppress_small=True, max_line_width=200)
    pr_s = np.array2string(pred_action, precision=4, suppress_small=True, max_line_width=200)
    print(f"t={t:3d}  MSE={mse:.6f}")
    print(f"  GT:   {gt_s}")
    print(f"  Pred: {pr_s}")

# Full episode MSE
obs_cache = []
all_mse = []
for t in range(T):
    obs_cache.append(ep0_obs[t])
    if len(obs_cache) < SEQ_LEN:
        pad = [np.zeros(OBS_DIM, dtype=np.float32)] * (SEQ_LEN - len(obs_cache))
        seq = np.stack(pad + list(obs_cache), axis=0)
    else:
        seq = np.stack(list(obs_cache[-SEQ_LEN:]), axis=0)
    seq_jax = jnp.array(seq[None], dtype=jnp.float32)
    pred = predict(params, seq_jax)
    pred_action = np.array(pred[0, -1, :])
    all_mse.append(float(np.mean((pred_action - ep0_act[t]) ** 2)))

print(f"\n=== Episode Summary ===")
print(f"Mean MSE: {np.mean(all_mse):.6f}")
print(f"Max MSE:  {np.max(all_mse):.6f}")
print(f"Min MSE:  {np.min(all_mse):.6f}")
