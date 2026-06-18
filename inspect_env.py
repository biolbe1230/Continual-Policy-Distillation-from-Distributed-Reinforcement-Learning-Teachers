
import gymnasium as gym
import metaworld
import os
import numpy as np
import mujoco

# Use V3 environments
from metaworld.env_dict import ALL_V3_ENVIRONMENTS

env_cls = ALL_V3_ENVIRONMENTS['reach-v3']
env = env_cls()

print(f"Env: {env}")
print(f"Model ncam: {env.model.ncam}")

for i in range(env.model.ncam):
    name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_CAMERA, i)
    print(f"Camera {i}: {name}")

print(f"Current camera_name: {env.camera_name}")
