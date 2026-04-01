"""
PackNet baseline for 5x5 continual distillation.
Implements PackNet's prune-then-freeze strategy on top of the same
DTKW distillation pipeline, replacing expert expansion + expert-level
freezing with weight-level pruning.

Reference: https://arxiv.org/abs/1711.05769
CW impl:   continual_world/continualworld/methods/packnet.py
"""
import jax
import jax.numpy as jnp
import numpy as np
import wandb
import time
import random
from dataclasses import dataclass
from flax.core import freeze, unfreeze
from flax.traverse_util import flatten_dict, unflatten_dict

from metaworld_algorithms.envs import MetaworldConfig
from gymnasium.vector.vector_env import AutoresetMode
from metaworld_algorithms.types import ENVLIST, ENCODERS
from metaworld_algorithms.mt25_ours_tune import TestRun


# ─────────────────────── PackNet helpers (JAX) ────────────────────────

def packnet_init_owner(params) -> dict:
    """Initialise owner mask: all weights start as stage 0."""
    flat = flatten_dict(unfreeze(params))
    owner_flat = {k: jnp.zeros(v.shape, dtype=jnp.int32) for k, v in flat.items()}
    return owner_flat


def packnet_make_gradient_mask(owner_flat: dict, stage_idx: int):
    """Return a FrozenDict mask (same tree as params) with 1.0 where the
    weight is owned by *stage_idx*, 0.0 everywhere else."""
    mask_flat = {}
    for k, o in owner_flat.items():
        mask_flat[k] = jnp.where(o == stage_idx, 1.0, 0.0).astype(jnp.float32)
    return freeze(unflatten_dict(mask_flat))


def packnet_prune(params, owner_flat: dict, stage_idx: int, num_stages: int):
    """Prune current stage weights by magnitude; freed weights go to next stage.

    Returns (new_params, new_owner_flat).
    """
    if stage_idx >= num_stages - 1:
        return params, owner_flat              # last stage: keep everything

    num_tasks_left = num_stages - stage_idx - 1
    prune_perc = num_tasks_left / (num_tasks_left + 1)

    params_flat = flatten_dict(unfreeze(params))

    # 1. collect magnitudes of all weights owned by current stage
    all_abs_vals = []
    for k in params_flat:
        p = params_flat[k]
        o = owner_flat[k]
        mask = (o == stage_idx)
        if jnp.any(mask):
            all_abs_vals.append(jnp.abs(p[mask]).ravel())

    if len(all_abs_vals) == 0:
        return params, owner_flat

    all_abs_vals = jnp.concatenate(all_abs_vals)
    sorted_vals = jnp.sort(all_abs_vals)
    threshold_idx = min(int(len(sorted_vals) * prune_perc), len(sorted_vals) - 1)
    threshold = float(sorted_vals[threshold_idx])

    # 2. prune: zero-out below threshold, reassign ownership
    new_params_flat = {}
    new_owner_flat = {}
    pruned_count = 0
    total_owned = int(jnp.sum(jnp.array([jnp.sum(o == stage_idx) for o in owner_flat.values()])))

    for k in params_flat:
        p = params_flat[k]
        o = owner_flat[k]
        keep_mask = (jnp.abs(p) > threshold) | (o != stage_idx)
        new_params_flat[k] = p * keep_mask.astype(p.dtype)
        new_owner_flat[k] = jnp.where(keep_mask, o, stage_idx + 1)
        pruned_count += int(jnp.sum(~keep_mask & (o == stage_idx)))

    kept = total_owned - pruned_count
    print(f"\033[1;35m[PackNet] Stage {stage_idx+1} prune: "
          f"{prune_perc*100:.0f}% target, "
          f"threshold={threshold:.6f}, "
          f"kept={kept}/{total_owned} ({kept/max(total_owned,1)*100:.1f}%)\033[0m")

    new_params = freeze(unflatten_dict(new_params_flat))
    return new_params, new_owner_flat


# ─────────────────────── PackNetTestRun ────────────────────────

@dataclass
class PackNetTestRun(TestRun):
    """Drop-in replacement for TestRun that uses PackNet pruning instead of
    expert expansion + expert-level freezing."""

    # Extra config
    retrain_rounds: int = 0  # optional retrain after pruning

    def enable_wandb(self, project: str, entity: str, **wandb_kwargs) -> None:
        self._wandb_enabled = True
        self._wandb_project = project
        self._wandb_entity = entity
        wandb.init(
            project=project,
            entity=entity if entity else None,
            name=f"packnet_seed{self.seed}",
            config=wandb_kwargs.get("config", None),
            resume=wandb_kwargs.get("resume", "allow"),
        )

    # ────────────────────── main loop (override) ──────────────────────
    def start(self):
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError("No accelerator found. Devices: %s" % jax.devices())

        random.seed(self.seed)
        np.random.seed(self.seed)

        local_time = time.localtime()
        formatted_time = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        safe_time = formatted_time.replace(" ", "_").replace(":", "-")
        print(formatted_time)
        print(self.central_algorithm_config)

        print("\033[1;32mInitializing central model ...\033[0m")
        self.central_model = self._init_central_model()

        if self.use_te:
            self.task_embedder = self._init_task_embedder()

        sample_env_names = ENVLIST[self.env.env_id]
        self.onehot_encoder = ENCODERS[self.env.env_id]

        print("\033[1;32mInitializing workers ...\033[0m")
        self.workers = self._init_workers(sample_env_names)

        self.task_embed = {
            sample_env_names[w.worker_id]: jnp.zeros(
                (self.task_embedding_config.policy_config.embedding_dim,))
            for w in self.workers
        }

        # ── baseline evaluation ──
        print("\033[1;36m=== Evaluating Teachers (Baseline) ===\033[0m")
        baseline_success = {}
        for worker in self.workers:
            env_config = MetaworldConfig(
                env_id="MT1", env_name=worker.task_id,
                terminate_on_success=False)
            worker_env = env_config.spawn(seed=self.seed)
            if worker_env.autoreset_mode != AutoresetMode.SAME_STEP:
                worker_env.autoreset_mode = AutoresetMode.SAME_STEP
            mean_sr, _, _ = env_config.evaluate(worker_env, worker.algorithm, 20)
            baseline_success[worker.task_id] = mean_sr
            print(f"Worker {worker.worker_id} ({worker.task_id}) - SR: {mean_sr:.4f}")
            worker_env.close()

        # ── stages (5 x 5) ──
        all_tasks = ENVLIST["MT25"]
        num_stages = 5
        stages = [set(all_tasks[i:i + 5]) for i in range(0, 25, 5)]
        accumulated_replay_buffer = {}

        # ── PackNet: initialise owner map ──
        owner_flat = packnet_init_owner(self.central_model.policy.params)
        print(f"\033[1;35m[PackNet] Owner mask initialised - "
              f"{sum(v.size for v in owner_flat.values())} total weights\033[0m")

        for stage_idx, current_tasks in enumerate(stages):
            best_stage_score = -1.0
            print(f"\n\n{'='*10} Stage {stage_idx + 1} / {num_stages} {'='*10}")
            print(f"Tasks: {current_tasks}")

            current_workers = [w for w in self.workers if w.task_id in current_tasks]

            # collect data
            dataset_current_stage, replay_buffer_current_stage, _, _ = (
                self._collect_workers_data(current_workers, sample_env_names)
            )

            sorted_env_names = [w.task_id for w in current_workers]
            task_embed_list = [self.task_embed.get(name) for name in sorted_env_names]
            self.central_model = self.central_model.replace(task_embed=task_embed_list)

            # ── PackNet: set gradient mask for this stage ──
            # NOTE: no expand_experts - architecture stays fixed
            packnet_mask = packnet_make_gradient_mask(owner_flat, stage_idx)
            self.central_model = self.central_model.replace(_param_mask=packnet_mask)

            for j in range(self.rounds):
                print(f"\n--- Round {j+1} / {self.rounds} ---")
                start = time.time()

                # re-apply mask (Sequpdate may return a new model instance)
                self.central_model = self.central_model.replace(_param_mask=packnet_mask)

                self.central_model, log_dict = self.central_model.Sequpdate(
                    dataset_current_stage,
                    learning_rate=self.central_algorithm_config.learning_rate,
                    batch_size=self.distill_batch_size,
                    replay_dataset=(accumulated_replay_buffer
                                    if (self.use_replay and len(accumulated_replay_buffer) > 0)
                                    else None),
                )

                end = time.time()
                wall_clock = end - start
                print(f"Update finished in {wall_clock:.2f}s")

                if getattr(self, '_wandb_enabled', False):
                    global_round = stage_idx * self.rounds + j
                    wandb.log({
                        "stage": stage_idx + 1, "round": j + 1,
                        "global_round": global_round,
                        "distill/loss": log_dict.get("distill/loss", 0),
                        "wall_clock_sec": wall_clock,
                    }, step=global_round)

                # ── evaluate current stage tasks ──
                print(f"\033[1;36m=== Evaluating on Current Stage Tasks (Round {j+1}) ===\033[0m")
                env_config_eval = MetaworldConfig(
                    env_id="custom-mt-envs",
                    terminate_on_success=False,
                    use_one_hot=self.env.use_one_hot,
                    envs_list=sorted_env_names,
                )
                env_eval = env_config_eval.spawn(seed=self.seed + 100 + j)
                stats = dict(self.central_model.stats)
                stats['current_test_envs'] = len(sorted_env_names)
                self.central_model = self.central_model.replace(stats=stats)

                mean_success_rate, _, mean_success_per_task = env_config_eval.evaluate(
                    env_eval, self.central_model, num_episodes=10)
                env_eval.close()

                current_stage_success = [mean_success_per_task.get(t, 0.0) for t in sorted_env_names]
                avg_current = float(np.mean(current_stage_success)) if current_stage_success else 0.0

                print(f"\033[1;33m[Current Tasks] avg={avg_current:.4f}\033[0m")
                for t in sorted_env_names:
                    s = mean_success_per_task.get(t, 0.0)
                    b = baseline_success.get(t, 0.0)
                    r = s / b if b > 0 else (1.0 if s >= b else 0.0)
                    c = "\033[1;32m" if r >= 0.9 else ("\033[1;33m" if r >= 0.5 else "\033[1;31m")
                    print(f"  {t}: {c}{s:.2f}\033[0m ({b:.2f},{r*100:.0f}%)")

                # ── evaluate previous stages ──
                avg_prev = 0.0
                if stage_idx > 0:
                    previous_tasks = set()
                    for pi in range(stage_idx):
                        previous_tasks.update(stages[pi])
                    sorted_prev = sorted(list(previous_tasks))

                    env_config_prev = MetaworldConfig(
                        env_id="custom-mt-envs",
                        terminate_on_success=True,
                        use_one_hot=self.env.use_one_hot,
                        envs_list=sorted_prev,
                    )
                    env_prev = env_config_prev.spawn(seed=self.seed + 200 + j)
                    backup_embed = self.central_model.task_embed
                    prev_embed = [self.task_embed.get(n) for n in sorted_prev]
                    stats2 = dict(self.central_model.stats)
                    stats2['current_test_envs'] = len(sorted_prev)
                    self.central_model = self.central_model.replace(
                        task_embed=prev_embed, stats=stats2)

                    _, _, prev_per_task = env_config_prev.evaluate(
                        env_prev, self.central_model, num_episodes=5)
                    env_prev.close()

                    stats2['current_test_envs'] = len(sorted_env_names)
                    self.central_model = self.central_model.replace(
                        task_embed=backup_embed, stats=stats2)

                    prev_suc = [prev_per_task.get(t, 0.0) for t in sorted_prev]
                    avg_prev = float(np.mean(prev_suc)) if prev_suc else 0.0
                    print(f"\033[1;35m[Previous Tasks] avg={avg_prev:.4f}\033[0m")

                if getattr(self, '_wandb_enabled', False):
                    gr = stage_idx * self.rounds + j
                    wandb.log({
                        "eval/current_stage_success": avg_current,
                        "eval/previous_stages_success": avg_prev,
                        "eval/total_score": ((avg_current + avg_prev * stage_idx)
                                             / (stage_idx + 1)) if stage_idx > 0 else avg_current,
                    }, step=gr)

                total_score = ((avg_current + avg_prev * stage_idx)
                               / (stage_idx + 1)) if stage_idx > 0 else avg_current
                if total_score > best_stage_score:
                    best_stage_score = total_score
                    self._save_params(f"{safe_time}_stage_{stage_idx+1}_best_ckpt")
                    print(f"\033[1;32m[Checkpoint] New best model saved with score "
                          f"{best_stage_score:.4f} (Cur: {avg_current:.4f}, Prev: {avg_prev:.4f})\033[0m")

            # ── end of stage: clear mask ──
            self.central_model = self.central_model.replace(_param_mask=None)

            # replay buffer
            if self.use_replay:
                accumulated_replay_buffer.update(replay_buffer_current_stage)
                print(f"Accumulated replay buffer size: {len(accumulated_replay_buffer)}")

            # load best model of this stage
            print(f"\n=== Loading Best Model from Stage {stage_idx+1} ===")
            self._load_params(f"{safe_time}_stage_{stage_idx+1}_best_ckpt")

            # ── PackNet: prune current stage weights ──
            new_params, owner_flat = packnet_prune(
                self.central_model.policy.params,
                owner_flat, stage_idx, num_stages,
            )
            self.central_model = self.central_model.replace(
                policy=self.central_model.policy.replace(params=new_params)
            )

            # ── optional: retrain after pruning ──
            if self.retrain_rounds > 0 and stage_idx < num_stages - 1:
                retrain_mask = packnet_make_gradient_mask(owner_flat, stage_idx)
                self.central_model = self.central_model.replace(_param_mask=retrain_mask)
                for rr in range(self.retrain_rounds):
                    print(f"  [PackNet Retrain] round {rr+1}/{self.retrain_rounds}")
                    self.central_model, _ = self.central_model.Sequpdate(
                        dataset_current_stage,
                        learning_rate=self.central_algorithm_config.learning_rate,
                        batch_size=self.distill_batch_size,
                        replay_dataset=None,
                    )
                self.central_model = self.central_model.replace(_param_mask=None)
                self._save_params(f"{safe_time}_stage_{stage_idx+1}_best_ckpt")

            # ── per-stage MT25 evaluation ──
            stage_mt25_cfg = MetaworldConfig(
                env_id="MT25", terminate_on_success=False,
                use_one_hot=self.env.use_one_hot)
            stage_mt25_env = stage_mt25_cfg.spawn(seed=self.seed + 300 + stage_idx)
            stats = dict(self.central_model.stats)
            stats['current_test_envs'] = len(ENVLIST["MT25"])
            self.central_model = self.central_model.replace(stats=stats)
            mean_suc, _, mean_suc_pt = stage_mt25_cfg.evaluate(
                stage_mt25_env, self.central_model,
                f"test_MT25_stage_{stage_idx+1}", num_episodes=20)
            stage_mt25_env.close()

            print(f"\033[1;33m[MT25 after stage {stage_idx+1}] avg={mean_suc:.4f}\033[0m")
            for si, stg in enumerate(stages):
                sucs = [mean_suc_pt.get(t, 0.0) for t in stg]
                print(f"  Stage {si+1}: {np.mean(sucs):.4f}")

            if getattr(self, '_wandb_enabled', False):
                if isinstance(mean_suc_pt, dict):
                    mt25_avg = np.mean(list(mean_suc_pt.values()))
                    wandb.log({
                        "eval_mt25/stage": stage_idx + 1,
                        "eval_mt25/avg_success_rate": mt25_avg,
                    }, step=(stage_idx + 1) * self.rounds)

        # ── final MT25 evaluation ──
        print("\033[1;36m=== Final Evaluation on MT25 ===\033[0m")
        mt25_tasks = ENVLIST["MT25"]
        full_embed = [self.task_embed[n] for n in mt25_tasks]
        stats = dict(self.central_model.stats)
        stats['current_test_envs'] = len(mt25_tasks)
        self.central_model = self.central_model.replace(
            task_embed=full_embed, stats=stats)

        env_config = MetaworldConfig(
            env_id="custom-mt-envs", terminate_on_success=False,
            use_one_hot=self.env.use_one_hot, envs_list=list(mt25_tasks))
        env_mt25 = env_config.spawn(seed=self.seed + 42)
        self.central_model.evaluate(
            env_mt25, env_config, "test_MT25_after_distill", num_episodes=20)
        env_mt25.close()

        local_time = time.localtime()
        formatted_end = time.strftime("%Y-%m-%d %H:%M:%S", local_time)
        print(f"\033[0;32mStarted: {formatted_time}, Ended: {formatted_end}\033[0m")
        if getattr(self, '_wandb_enabled', False):
            wandb.finish()
