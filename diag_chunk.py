"""Check: do the 10 actions in the chunk show ramp-up?"""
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
obs_mean, obs_std, act_mean, act_std = st['obs_mean'], st['obs_std'], st['act_mean'], st['act_std']

encoder = init_vision_encoder(num_cameras=3, device='cpu')
ep = load_episode(
    pathlib.Path('/data/datasets/liyuxuan/Robotwin/Robotwin_Piper/adjust_bottle/demo_clean_piper/data/episode0.hdf5'),
    cameras=["head_camera","left_camera","right_camera"], image_size=(128,128), use_images=True,
)
img_feats = encoder.encode_batch(ep['images'])
obs_full = np.concatenate([ep['proprio'], img_feats], axis=-1)

np.set_printoptions(precision=4, suppress=True)

# 20x initial obs
padded = np.tile(obs_full[0:1], (20, 1))
obs_norm = (padded - obs_mean) / obs_std
dist, _ = net.apply(params, jnp.array(obs_norm[np.newaxis]), deterministic=True)
pred = np.array(dist.mode())[0].reshape(10, 14)
pred_denorm = pred * act_std + act_mean

print("=== Full 10-action chunk from initial obs ===")
for i in range(10):
    gt = ep['actions'][min(i, len(ep['actions'])-1)]
    print(f"  chunk[{i}]: pred[:7]={pred_denorm[i,:7]}  gt[:7]={gt[:7]}")

# Now check with obs at step 10 (with padding)
t = 10
obs_window = np.concatenate([np.tile(obs_full[0:1], (20-t, 1)), obs_full[:t]], axis=0)
obs_norm2 = (obs_window - obs_mean) / obs_std
dist2, _ = net.apply(params, jnp.array(obs_norm2[np.newaxis]), deterministic=True)
pred2 = np.array(dist2.mode())[0].reshape(10, 14)
pred2_denorm = pred2 * act_std + act_mean

print(f"\n=== Full chunk from first {t} real obs (padded) ===")
for i in range(10):
    gt = ep['actions'][min(t+i, len(ep['actions'])-1)]
    print(f"  chunk[{i}]: pred[:7]={pred2_denorm[i,:7]}  gt[{t+i}][:7]={gt[:7]}")
