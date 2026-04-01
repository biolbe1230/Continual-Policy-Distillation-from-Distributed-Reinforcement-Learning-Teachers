"""Diagnostic: check new model's prediction on actual training data."""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
import numpy as np
import jax
import jax.numpy as jnp
from flax import serialization
import sys, pathlib
sys.path.insert(0, '.')
from robotwin.policy import SeqTransformerPolicy, SeqTransformerPolicyConfig, SwitchTransformerBlockConfig
from robotwin.config import ACTION_DIM, PROPRIO_DIM
from robotwin.data_loader import load_episode

obs_dim = PROPRIO_DIM + 3 * 512
policy_cfg = SeqTransformerPolicyConfig(
    network_config=SwitchTransformerBlockConfig(dim=256, use_aux_loss=False, num_experts=8, num_heads=4, causal=True, mult=4, layer_norm_exp=False),
    block_depth=5, multi_token=True, proprio_dim=PROPRIO_DIM, per_cam_feat=512, num_cameras=3, use_tanh=False,
)
net = SeqTransformerPolicy(action_dim=ACTION_DIM, config=policy_cfg, hidden_dim=256, seq_len=20, chunk_size=10)
template = net.init(jax.random.PRNGKey(42), jnp.zeros((1, 20, obs_dim)))
with open('robotwin_ckpts/adjust_bottle/best/params.msgpack', 'rb') as f:
    params = serialization.from_bytes(template, f.read())

st = np.load('robotwin_ckpts/adjust_bottle/best/dataset_stats.npz')
obs_mean, obs_std = st['obs_mean'], st['obs_std']
act_mean, act_std = st['act_mean'], st['act_std']

# Load one episode (without images - just check proprio/action)
ep = load_episode(
    pathlib.Path('/data/datasets/liyuxuan/Robotwin/Robotwin_Piper/adjust_bottle/demo_clean_piper/data/episode0.hdf5'),
    cameras=["head_camera", "left_camera", "right_camera"],
    image_size=(128, 128),
    use_images=False,
)
print(f"Episode 0: T={ep['proprio'].shape[0]}")
print(f"proprio[0]: {ep['proprio'][0]}")
print(f"actions[0]: {ep['actions'][0]}")
print(f"proprio[-1]: {ep['proprio'][-1]}")
print(f"actions[-1]: {ep['actions'][-1]}")

# Check: actions and proprio should be same (joint_action data)
print(f"\nactions == proprio: {np.allclose(ep['actions'], ep['proprio'])}")

# Build a simple window of just proprio (no image features - use zeros for images)
T = ep['proprio'].shape[0]
seq_len = 20
t = min(seq_len, T)
# Take first 20 steps
proprio_seq = ep['proprio'][:t]  # (t, 14)
# Pad image features with zeros (won't be right, but check proprio part)
img_feat = np.zeros((t, 3*512), dtype=np.float32)
obs_raw = np.concatenate([proprio_seq, img_feat], axis=-1)  # (t, 1550)

# Normalize 
obs_norm = (obs_raw - obs_mean) / obs_std
if t < seq_len:
    pad = np.tile(obs_norm[0:1], (seq_len - t, 1))
    obs_norm = np.concatenate([pad, obs_norm], axis=0)

obs_in = jnp.array(obs_norm[np.newaxis])
dist, _ = net.apply(params, obs_in, deterministic=True)
pred = np.array(dist.mode())[0].reshape(10, 14)

# Denormalize
pred_denorm = pred * act_std + act_mean

# Ground truth: actions at step 19 (last of window) and next 9 steps
gt_start = min(19, T-1)
gt_actions = ep['actions'][gt_start:gt_start+10]

np.set_printoptions(precision=4, suppress=True)
print(f"\n=== Prediction vs Ground Truth (zero image features) ===")
print(f"pred_denorm[0]: {pred_denorm[0]}")
print(f"gt_actions[0]:  {gt_actions[0]}")
print(f"L1 action[0]: {np.abs(pred_denorm[0] - gt_actions[0]).mean():.4f}")
print(f"\npred range: [{pred_denorm.min():.4f}, {pred_denorm.max():.4f}]")
print(f"gt range:   [{gt_actions.min():.4f}, {gt_actions.max():.4f}]")

# Check raw model output range (normalized space)
print(f"\nRaw model output range: [{pred.min():.4f}, {pred.max():.4f}]")
print(f"Raw model output mean: {pred.mean():.4f}")
