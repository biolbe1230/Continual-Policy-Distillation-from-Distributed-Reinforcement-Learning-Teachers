"""Diagnostic: test model prediction with padded initial obs (matching eval)."""
import os
os.environ['JAX_PLATFORMS'] = 'cpu'
import numpy as np
import jax, jax.numpy as jnp
from flax import serialization
import sys, pathlib
sys.path.insert(0, '.')
from robotwin.policy import SeqTransformerPolicy, SeqTransformerPolicyConfig, SwitchTransformerBlockConfig
from robotwin.config import ACTION_DIM, PROPRIO_DIM
from robotwin.data_loader import load_episode
from robotwin.vision_encoder import init_vision_encoder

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

# Load episode WITH images
encoder = init_vision_encoder(num_cameras=3, device='cpu')
ep = load_episode(
    pathlib.Path('/data/datasets/liyuxuan/Robotwin/Robotwin_Piper/adjust_bottle/demo_clean_piper/data/episode0.hdf5'),
    cameras=["head_camera", "left_camera", "right_camera"],
    image_size=(128, 128),
    use_images=True,
)
T = ep['proprio'].shape[0]
print(f"Episode T={T}")

# Compute image features
img_feats = encoder.encode_batch(ep['images'])  # (T, 1536)
print(f"Image features: shape={img_feats.shape}, range=[{img_feats.min():.4f}, {img_feats.max():.4f}]")

# Build obs with image features
obs_full = np.concatenate([ep['proprio'], img_feats], axis=-1)  # (T, 1550)

np.set_printoptions(precision=4, suppress=True)

# Scenario 1: First 20 steps (padded with repeat of step 0)
obs0 = obs_full[0:1]
padded = np.tile(obs0, (20, 1))  # 20 copies of initial obs
obs_norm = (padded - obs_mean) / obs_std
obs_in = jnp.array(obs_norm[np.newaxis])
dist, _ = net.apply(params, obs_in, deterministic=True)
pred = np.array(dist.mode())[0].reshape(10, 14)
pred_denorm = pred * act_std + act_mean
print(f"\n=== Scenario 1: 20x initial obs (matches eval step 0) ===")
print(f"pred_denorm[0]: {pred_denorm[0]}")
print(f"gt_actions[0]:  {ep['actions'][0]}")
print(f"L1: {np.abs(pred_denorm[0] - ep['actions'][0]).mean():.4f}")

# What should happen: gt action at step 0 = initial pose [0,0,...,0,1,...,0,1]
# So if pred is close to initial pose, model IS correct at step 0.

# Scenario 2: obs at step 50 (padded window from middle of episode)
t = 50
if t < 20:
    obs_window = np.concatenate([np.tile(obs_full[0:1], (20-t, 1)), obs_full[:t]], axis=0)
else:
    obs_window = obs_full[t-20:t]
obs_norm2 = (obs_window - obs_mean) / obs_std
obs_in2 = jnp.array(obs_norm2[np.newaxis])
dist2, _ = net.apply(params, obs_in2, deterministic=True)
pred2 = np.array(dist2.mode())[0].reshape(10, 14)
pred2_denorm = pred2 * act_std + act_mean
gt_chunk = ep['actions'][t:t+10]
print(f"\n=== Scenario 2: obs window ending at step {t} ===")
print(f"pred_denorm[0]: {pred2_denorm[0]}")
print(f"gt_actions[{t}]: {gt_chunk[0]}")
print(f"L1: {np.abs(pred2_denorm[0] - gt_chunk[0]).mean():.4f}")

# Scenario 3: Simulated eval rollout - iterate step by step
print(f"\n=== Scenario 3: Simulated rollout (100 steps, no sim) ===")
obs_cache = []
for step in range(100):
    if step == 0:
        current_obs = obs_full[0].copy()  # initial obs with real images
    # Add to cache
    obs_norm_step = (current_obs - obs_mean) / obs_std
    obs_cache.append(obs_norm_step)
    if len(obs_cache) > 20:
        obs_cache = obs_cache[-20:]
    # Pad
    if len(obs_cache) < 20:
        pad = [obs_cache[0]] * (20 - len(obs_cache))
        seq = np.stack(pad + obs_cache)
    else:
        seq = np.stack(obs_cache)
    # Predict
    obs_in_s = jnp.array(seq[np.newaxis])
    dist_s, _ = net.apply(params, obs_in_s, deterministic=True)
    pred_s = np.array(dist_s.mode())[0].reshape(10, 14)
    action_s = pred_s[0] * act_std + act_mean
    
    if step < 5 or step % 20 == 0:
        print(f"  step {step:3d}: action[:7]={action_s[:7]}  gt[:7]={ep['actions'][min(step,T-1)][:7]}")
    
    # For next step: update proprio from predicted action (no sim), keep same images
    next_proprio = action_s.copy()
    # Use same images (no sim update)
    current_obs = np.concatenate([next_proprio, img_feats[min(step, T-1)]])
