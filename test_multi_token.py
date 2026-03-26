"""Quick test for multi-token policy mode."""
import os
os.environ["JAX_PLATFORMS"] = "cpu"

from robotwin.policy import SeqTransformerPolicy, SeqTransformerPolicyConfig, SwitchTransformerBlockConfig
import jax
import jax.numpy as jnp

# Test multi_token=False (backward compat)
cfg_old = SeqTransformerPolicyConfig(
    network_config=SwitchTransformerBlockConfig(dim=32, num_experts=2, num_heads=2),
    block_depth=1,
)
net_old = SeqTransformerPolicy(action_dim=14, config=cfg_old, hidden_dim=32, seq_len=3)
rng = jax.random.PRNGKey(0)
dummy = jnp.zeros((2, 3, 208))
params_old = net_old.init(rng, dummy)
dist, aux = net_old.apply(params_old, dummy)
print("Old mode OK, action shape:", dist.mode().shape)

# Test multi_token=True
cfg_new = SeqTransformerPolicyConfig(
    network_config=SwitchTransformerBlockConfig(dim=32, num_experts=2, num_heads=2),
    block_depth=1,
    multi_token=True,
    proprio_dim=16,
    per_cam_feat=64,
    num_cameras=3,
)
net_new = SeqTransformerPolicy(action_dim=14, config=cfg_new, hidden_dim=32, seq_len=3)
params_new = net_new.init(rng, dummy)
dist2, aux2 = net_new.apply(params_new, dummy)
print("Multi-token mode OK, action shape:", dist2.mode().shape)
print("Total tokens:", 3 * 4, "= seq_len * (1+num_cameras)")
print("pos_embedding shape:", params_new["params"]["pos_embedding"].shape)
print("type_embedding shape:", params_new["params"]["type_embedding"].shape)
print("Done!")
