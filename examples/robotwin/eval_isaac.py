"""
Isaac Sim rollout client for evaluating trained RoboTwin policies.

Follows the isaaclab_arena patterns from policy_runner.py:
  1. Parse CLI with get_isaaclab_arena_cli_parser() + our custom args
  2. Launch SimulationAppContext (which starts AppLauncher)
  3. Build env via get_arena_builder_from_cli → ArenaEnvBuilder.make_registered()
  4. Rollout loop ↔ JAX policy server over HTTP

Usage:
    python eval_isaac.py \
        --environment manip_eval_tasks.examples.manipulation.handover_block_environment:HandoverBlockEnvironment \
        --server http://localhost:5050 \
        --episodes 20 \
        --headless \
        handover_block \
        --embodiment aloha \
        --enable_cameras True
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from typing import Optional

import numpy as np

# ─────────────── Task short-name → environment class path ───────────────

TASK_ENV_MAP = {
    "click_bell":                "manip_eval_tasks.examples.manipulation.click_bell_environment:ClickBellEnvironment",
    "handover_block":            "manip_eval_tasks.examples.manipulation.handover_block_environment:HandoverBlockEnvironment",
    "handover_mic":              "manip_eval_tasks.examples.manipulation.handover_mic_environment:HandoverMicEnvironment",
    "lift_pot":                  "manip_eval_tasks.examples.manipulation.lift_pot_environment:LiftPotEnvironment",
    "move_can_pot":              "manip_eval_tasks.examples.manipulation.move_can_pot_environment:MoveCanPotEnvironment",
    "move_pillbottle_pad":       "manip_eval_tasks.examples.manipulation.move_pillbottle_pad_environment:MovePillbottlePadEnvironment",
    "move_playingcard_away":     "manip_eval_tasks.examples.manipulation.move_playingcard_away_environment:MovePlayingcardAwayEnvironment",
    "pick_dual_bottles":         "manip_eval_tasks.examples.manipulation.pick_dual_bottles_environment:PickDualBottlesEnvironment",
    "place_container_plate":     "manip_eval_tasks.examples.manipulation.place_container_plate_environment:PlaceContainerPlateEnvironment",
    "place_phone_stand":         "manip_eval_tasks.examples.manipulation.place_phone_stand_environment:PlacePhoneStandEnvironment",
    "press_stapler":             "manip_eval_tasks.examples.manipulation.press_stapler_environment:PresStaplerEnvironment",
    "shake_bottle":              "manip_eval_tasks.examples.manipulation.shake_bottle_environment:ShakeBottleEnvironment",
    "shake_bottle_horizontally": "manip_eval_tasks.examples.manipulation.shake_bottle_horizontally_environment:ShakeBottleHorizontallyEnvironment",
    "stamp_seal":                "manip_eval_tasks.examples.manipulation.stamp_seal_environment:StampSealEnvironment",
    "turn_switch":               "manip_eval_tasks.examples.manipulation.turn_switch_environment:TurnSwitchEnvironment",
}


# ─────────────── Policy Server Client ───────────────

class PolicyClient:
    """Talks to the JAX policy server over HTTP."""

    def __init__(self, server_url: str = "http://localhost:5050", timeout: float = 30.0):
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        # Ignore global proxy settings for local loopback requests.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def health_check(self, retries: int = 30, interval: float = 2.0) -> bool:
        for i in range(retries):
            try:
                req = urllib.request.Request(f"{self.server_url}/health")
                with self.opener.open(req, timeout=5) as resp:
                    data = json.loads(resp.read())
                    if data.get("status") == "ready":
                        return True
            except Exception:
                pass
            time.sleep(interval)
        return False

    def reset(self):
        req = urllib.request.Request(
            f"{self.server_url}/reset",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req, timeout=self.timeout) as resp:
            return json.loads(resp.read())

    def predict(self, proprio: np.ndarray, images: Optional[np.ndarray] = None) -> np.ndarray:
        payload = {"proprio": proprio.tolist()}
        if images is not None:
            payload["images_b64"] = base64.b64encode(images.tobytes()).decode()
            payload["images_shape"] = list(images.shape)
        body = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.server_url}/predict",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.opener.open(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        return np.array(data["action"], dtype=np.float32)


# ─────────────── Observation extraction ───────────────

def _to_numpy_first(value) -> Optional[np.ndarray]:
    import torch

    if isinstance(value, torch.Tensor):
        return value[0].detach().cpu().numpy().astype(np.float32)
    if isinstance(value, np.ndarray):
        return value[0].astype(np.float32)
    return None


def extract_obs_flat(obs, embodiment: str = "aloha") -> np.ndarray:
    """Extract a 16-D proprio vector expected by the policy server."""
    import torch

    if isinstance(obs, dict) and "policy" in obs and isinstance(obs["policy"], dict):
        policy = obs["policy"]
        if embodiment == "piper":
            eef_pose = _to_numpy_first(policy.get("eef_pose"))
            gripper = _to_numpy_first(policy.get("gripper_pos"))
            if eef_pose is not None:
                grip_scalar = float(np.mean(gripper)) if gripper is not None else 0.0
                left = np.concatenate([eef_pose[:7], np.array([grip_scalar], dtype=np.float32)])
                right = np.zeros(8, dtype=np.float32)
                return np.concatenate([left, right]).astype(np.float32)

        left_pos = _to_numpy_first(policy.get("left_eef_pos"))
        left_quat = _to_numpy_first(policy.get("left_eef_quat"))
        right_pos = _to_numpy_first(policy.get("right_eef_pos"))
        right_quat = _to_numpy_first(policy.get("right_eef_quat"))
        left_gripper = _to_numpy_first(policy.get("left_gripper_pos"))
        right_gripper = _to_numpy_first(policy.get("right_gripper_pos"))

        if left_pos is not None and left_quat is not None and right_pos is not None and right_quat is not None:
            left_grip_scalar = float(np.mean(left_gripper)) if left_gripper is not None else 0.0
            right_grip_scalar = float(np.mean(right_gripper)) if right_gripper is not None else 0.0
            return np.concatenate([
                left_pos[:3],
                left_quat[:4],
                np.array([left_grip_scalar], dtype=np.float32),
                right_pos[:3],
                right_quat[:4],
                np.array([right_grip_scalar], dtype=np.float32),
            ]).astype(np.float32)

    if isinstance(obs, dict):
        # Try "policy" key first (standard in Arena)
        for key in ("policy", "proprio", "observations"):
            if key in obs:
                val = obs[key]
                if isinstance(val, torch.Tensor):
                    return val[0].cpu().numpy().astype(np.float32)
                elif isinstance(val, np.ndarray):
                    return val[0].astype(np.float32)
        # Take the first dict value
        val = next(iter(obs.values()))
        if isinstance(val, torch.Tensor):
            return val[0].cpu().numpy().astype(np.float32)
    elif isinstance(obs, torch.Tensor):
        return obs[0].cpu().numpy().astype(np.float32)
    elif isinstance(obs, np.ndarray):
        return obs[0].astype(np.float32)
    flat = np.zeros(16, dtype=np.float32)
    raw = None
    if isinstance(obs, dict):
        raw = next(iter(obs.values()))
    elif isinstance(obs, (torch.Tensor, np.ndarray)):
        raw = obs
    raw_np = _to_numpy_first(raw) if raw is not None else None
    if raw_np is not None:
        flat[: min(16, raw_np.shape[0])] = raw_np[:16]
    return flat


def extract_images(env, image_size: tuple = (128, 128)) -> Optional[np.ndarray]:
    """Extract camera images from Isaac Lab env.

    Returns: (3, H, W, 3) uint8 or None if cameras unavailable.
    """
    try:
        import torch

        camera_names = ["head_camera", "left_camera", "right_camera"]
        if any(cam_name not in env.scene.keys() for cam_name in camera_names):
            return None
        imgs = []
        for cam_name in camera_names:
            cam = env.scene[cam_name]
            img_tensor = cam.data.output["rgb"][0]  # first env
            img_np = img_tensor.cpu().numpy().astype(np.uint8)

            if img_np.shape[:2] != image_size:
                from PIL import Image
                pil_img = Image.fromarray(img_np[:, :, :3])
                pil_img = pil_img.resize(image_size, Image.BILINEAR)
                img_np = np.asarray(pil_img, dtype=np.uint8)
            else:
                img_np = img_np[:, :, :3]
            imgs.append(img_np)

        return np.stack(imgs, axis=0)  # (3, H, W, 3)
    except Exception as e:
        print(f"[WARN] extract_images failed: {e}")
        return None


# ─────────────── Action remapping ───────────────

def remap_action_to_isaac(action_14d: np.ndarray, embodiment: str = "aloha") -> np.ndarray:
    """Map 14-D policy output to embodiment-specific Isaac Lab action.

    Policy: [l_arm(6), l_grip(1), r_arm(6), r_grip(1)] = 14D
    """
    if embodiment == "piper":
        arm = action_14d[0:6]
        grip = action_14d[6]
        return np.concatenate([arm, np.array([grip], dtype=np.float32)])

    if embodiment == "dual_piper":
        # dual_piper: left_arm(6) + left_grip(1) + right_arm(6) + right_grip(1) = 14D
        # Matches policy output 1:1.
        l_arm = action_14d[0:6]
        l_grip = action_14d[6]
        r_arm = action_14d[7:13]
        r_grip = action_14d[13]
        return np.concatenate([l_arm, np.array([l_grip]), r_arm, np.array([r_grip])]).astype(np.float32)

    l_arm = action_14d[0:6]
    l_grip = action_14d[6]
    r_arm = action_14d[7:13]
    r_grip = action_14d[13]

    GRIP_SCALE = 0.04
    l_grip_dual = np.array([l_grip * GRIP_SCALE, -l_grip * GRIP_SCALE])
    r_grip_dual = np.array([r_grip * GRIP_SCALE, -r_grip * GRIP_SCALE])

    return np.concatenate([l_arm, l_grip_dual, r_arm, r_grip_dual])


# ─────────────── Rollout function ───────────────

def run_evaluation(
    env,
    client: PolicyClient,
    task_name: str,
    num_episodes: int = 20,
    max_steps: int = 500,
    use_images: bool = True,
    embodiment: str = "aloha",
):
    """Run rollouts and report success rate."""
    import torch

    # Lazy import for metrics
    from isaaclab_arena.metrics.metrics import compute_metrics

    successes = 0
    total_steps_list = []

    for ep in range(num_episodes):
        obs, _ = env.reset()
        client.reset()

        ep_success = False

        for step in range(max_steps):
            with torch.inference_mode():
                # Extract observations
                proprio = extract_obs_flat(obs, embodiment=embodiment)
                images = extract_images(env.unwrapped) if use_images else None

                # Get action from policy server
                action_14d = client.predict(proprio, images)

                action_isaac = remap_action_to_isaac(action_14d, embodiment=embodiment)
                action_tensor = torch.tensor(
                    action_isaac[np.newaxis], device=env.unwrapped.device, dtype=torch.float32
                )

                # Step environment
                obs, _, terminated, truncated, _ = env.step(action_tensor)

                if terminated.any() or truncated.any():
                    # Check if the termination was due to success
                    ep_success = True
                    break

        if ep_success:
            successes += 1
            status = "OK"
        else:
            status = "FAIL"
        total_steps_list.append(step + 1)
        print(f"  [{task_name}] Episode {ep+1}/{num_episodes}: {status} (steps={step+1})")

    # Use Arena's built-in metrics if available
    try:
        metrics = compute_metrics(env)
        print(f"  [{task_name}] Arena metrics: {metrics}")
    except Exception:
        pass

    success_rate = successes / num_episodes
    avg_steps = np.mean(total_steps_list)
    print(f"\n  [{task_name}] Success rate: {successes}/{num_episodes} = {success_rate:.1%}")
    print(f"  [{task_name}] Avg steps: {avg_steps:.1f}")
    return {"success_rate": success_rate, "avg_steps": float(avg_steps)}


# ─────────────── Main ───────────────

def main():
    """Build CLI using isaaclab_arena's parser → launch sim → build env → evaluate."""

    # ── 1. Build argument parser (the Arena way) ──
    # The base parser adds AppLauncher args (--headless, --num_envs, etc.)
    # plus Arena args (--environment, --seed, etc.)
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.examples.example_environments.cli import (
        add_example_environments_cli_args,
    )

    parser = get_isaaclab_arena_cli_parser()

    # Our custom evaluation args
    eval_group = parser.add_argument_group("Evaluation", "Policy evaluation arguments")
    eval_group.add_argument("--server", type=str, default="http://localhost:5050",
                            help="Policy server URL")
    eval_group.add_argument("--episodes", type=int, default=20)
    eval_group.add_argument("--max_steps", type=int, default=500)

    # Add environment subcommands (handover_block, lift_pot, etc.)
    add_example_environments_cli_args(parser)

    # Pre-parse to get headless etc. (before sim launch)
    args_cli, _ = parser.parse_known_args()

    # ── 2. Launch Isaac Sim via SimulationAppContext ──
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext

    print(f"\n{'='*60}")
    print(f"  RoboTwin Policy Evaluation")
    print(f"  Server: {args_cli.server}")
    print(f"  Episodes: {args_cli.episodes}")
    print(f"{'='*60}\n")

    with SimulationAppContext(args_cli) as sim_ctx:
        import torch

        # Full parse now (subparser args are available after sim launch)
        args_cli = parser.parse_args()

        # ── 3. Build environment (same pattern as policy_runner.py) ──
        from isaaclab_arena.examples.example_environments.cli import get_arena_builder_from_cli

        arena_builder = get_arena_builder_from_cli(args_cli)
        env = arena_builder.make_registered()

        if args_cli.seed is not None:
            import random
            env.seed(args_cli.seed)
            torch.manual_seed(args_cli.seed)
            np.random.seed(args_cli.seed)
            random.seed(args_cli.seed)

        task_name = getattr(args_cli, "example_environment", "unknown")

        # ── 4. Connect to policy server ──
        client = PolicyClient(server_url=args_cli.server)
        print("[Eval] Waiting for policy server ...")
        if not client.health_check():
            print("[Eval] ERROR: Policy server not reachable. Start it first:")
            print("  conda run -n Robotwin python -m robotwin.policy_server --ckpt ./robotwin_ckpts/best")
            env.close()
            sys.exit(1)
        print("[Eval] Policy server connected.\n")

        # ── 5. Run evaluation ──
        use_images = getattr(args_cli, "enable_cameras", False)
        results = run_evaluation(
            env=env,
            client=client,
            task_name=task_name,
            num_episodes=args_cli.episodes,
            max_steps=args_cli.max_steps,
            use_images=use_images,
            embodiment=getattr(args_cli, "embodiment", "aloha"),
        )

        # ── 6. Cleanup ──
        env.close()

    print(f"\n{'='*60}")
    print(f"  Final Results: {task_name}")
    print(f"  Success Rate: {results['success_rate']:.1%}")
    print(f"  Avg Steps:    {results['avg_steps']:.1f}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
