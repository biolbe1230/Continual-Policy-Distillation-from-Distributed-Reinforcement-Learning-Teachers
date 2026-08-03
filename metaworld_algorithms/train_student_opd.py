"""Forty-stage on-policy distillation for continual Meta-World training.

The training loop intentionally keeps the OPD recipe narrow:

1. sample states from the current student policy;
2. label those states with the current task teacher;
3. update the student with reverse KL on the student-visited state distribution.

Optional reference regularization uses a snapshot of the previous student as a
local trust region. It is disabled by default, so the default path is pure OPD
with no experience replay, no old-teacher refresh, and no expert expansion.
"""

from __future__ import annotations

import gc
import json
import random
import time

import jax
import numpy as np
from orbax.checkpoint import PyTreeCheckpointer

from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import Algorithm, CPDDAggerConfig
from metaworld_algorithms.rl.algorithms import get_algorithm_for_config
from metaworld_algorithms.rl.algorithms.cpd_dagger import (
    CPDDAggerTrainingConfig,
    DAggerStageContext,
)
from metaworld_algorithms.train_student import Run as OfflineStudentRun
from metaworld_algorithms.train_student import TRAIN_ENV_LIST_40
from metaworld_algorithms.train_student_dagger import StageEnvironmentPool


class _NoReplayBuffer:
    """Replay-buffer interface used to make OPD explicitly replay-free."""

    def add(self, task_name: str, dataset: dict) -> None:
        del task_name, dataset

    def sample(
        self,
        total_samples: int,
        task_names: list[str],
    ) -> dict | None:
        del total_samples, task_names
        return None

    def sizes(self) -> dict[str, int]:
        return {}

    def total_size(self) -> int:
        return 0


class OnPolicyDistillationRun(OfflineStudentRun):
    """OPD trainer that reuses the standard separated checkpoint evaluator."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.use_replay = False
        self.replay_ratio = 0.0
        self.replay_merge_ratio = 0.0
        self.use_expand = False
        self.num_experts_to_add = 0
        self.disable_param_freeze = True
        if not isinstance(self.central_algorithm_config, CPDDAggerConfig):
            raise TypeError(
                "OnPolicyDistillationRun requires CPDDAggerConfig as the "
                "central_algorithm_config."
            )
        if self.central_algorithm_config.loss_type != "reverse_kl":
            raise ValueError("Pure OPD uses loss_type='reverse_kl'.")

    def _load_teacher(self, task_name: str, task_index: int) -> Algorithm:
        teacher_config = self._get_teacher_config(task_name)
        teacher_cls = get_algorithm_for_config(teacher_config)
        teacher_env = MetaworldConfig(
            env_id="MT1",
            env_name=task_name,
            terminate_on_success=False,
            use_one_hot=False,
        )
        teacher = teacher_cls.initialize(
            teacher_config,
            teacher_env,
            seed=self.seed + task_index,
        )
        params = PyTreeCheckpointer().restore(
            self._get_teacher_dir() / task_name
        )
        return teacher.replace(policy=teacher.policy.replace(params=params))

    def _write_stage_metadata(
        self,
        stage_tasks: dict[str, list[str]],
        completed_stage: int,
    ) -> None:
        path = self._get_stage_meta_path()
        metadata = {}
        if path.exists():
            try:
                with open(path, "r") as file:
                    metadata = json.load(file)
            except json.JSONDecodeError:
                metadata = {}
        metadata.update(
            {
                "mode": "on_policy_distillation",
                "completed_stages": int(completed_stage),
                "stage_tasks": stage_tasks,
                "success_rates": {
                    task: 1.0
                    for tasks in stage_tasks.values()
                    for task in tasks
                },
                "stage_best_task_success": metadata.get(
                    "stage_best_task_success",
                    {},
                ),
                "num_experts": {
                    **metadata.get("num_experts", {}),
                    f"stage{completed_stage}": int(
                        getattr(self.central_model, "num_experts", 1)
                    ),
                }
                if completed_stage > 0
                else metadata.get("num_experts", {}),
                "num_experts_to_add": [],
                "opd": {
                    "student_behavior": True,
                    "loss_type": self.central_algorithm_config.loss_type,
                    "reference_regularization": bool(
                        self.central_algorithm_config.reference_regularization
                    ),
                    "reference_kl_coefficient": float(
                        self.central_algorithm_config.reference_kl_coefficient
                    ),
                    "parameter_l2_coefficient": float(
                        self.central_algorithm_config.parameter_l2_coefficient
                    ),
                    "experience_replay": False,
                    "expert_expansion": False,
                },
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as file:
            json.dump(metadata, file, indent=4)

    def _make_training_config(self) -> CPDDAggerTrainingConfig:
        # OPD collects fresh on-policy samples before every update. Keep this
        # independent from checkpoint cadence: save_frequency controls only
        # checkpointing, while distill_batch_size controls the rollout/update
        # batch size.
        rollout_steps = max(1, min(int(self.num_steps), int(self.distill_batch_size)))
        return CPDDAggerTrainingConfig(
            total_steps=int(self.num_steps),
            rollout_steps=rollout_steps,
            batch_size=int(self.distill_batch_size),
            replay_fraction=0.0,
            current_stage_replay_fraction=0.0,
            teacher_beta_start=0.0,
            teacher_beta_end=0.0,
            evaluation_interval=0,
            expansion_warmup_iterations=0,
            student_behavior=True,
            checkpoint_interval_steps=int(self.save_frequency),
            log_interval_steps=int(self.log_frequency),
        )

    def _infer_resume_stage(self, num_stages: int) -> int:
        if self.resume_stage is not None:
            if self.resume_stage < 1 or self.resume_stage > num_stages + 1:
                raise ValueError(
                    f"resume_stage must be in [1, {num_stages + 1}], "
                    f"got {self.resume_stage}."
                )
            return self.resume_stage

        completed = 0
        required_step = int(self.num_steps)
        for stage_number in range(1, num_stages + 1):
            checkpoint_paths = self._stage_checkpoint_paths(stage_number)
            if (
                checkpoint_paths
                and int(checkpoint_paths[-1].name) >= required_step
            ):
                completed = stage_number
            else:
                break
        return completed + 1

    def start(self) -> None:
        if jax.device_count("gpu") < 1 and jax.device_count("tpu") < 1:
            raise RuntimeError(
                "No accelerator found, aborting. Devices: %s" % jax.devices()
            )

        random.seed(self.seed)
        np.random.seed(self.seed)
        started_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        self._get_data_dir().mkdir(parents=True, exist_ok=True)

        task_names = list(TRAIN_ENV_LIST_40)
        stages = [[task] for task in task_names]
        stage_tasks = {
            f"stage{index + 1}": tasks
            for index, tasks in enumerate(stages)
        }

        self.central_model = self._init_central_model()
        self._write_stage_metadata(stage_tasks, completed_stage=0)

        start_stage_number = 1
        if self.resume:
            start_stage_number = self._infer_resume_stage(len(stages))
            if start_stage_number > len(stages):
                print(
                    f"[OPD Resume] All {len(stages)} stages already have "
                    "checkpoints. Nothing to train."
                )
                return
            if start_stage_number > 1:
                previous_stage = start_stage_number - 1
                previous_ckpt = self._latest_stage_checkpoint(previous_stage)
                if previous_ckpt is None:
                    raise FileNotFoundError(
                        f"Cannot resume stage {start_stage_number}: missing "
                        f"stage {previous_stage} checkpoint."
                    )
                self._load_params(previous_ckpt.relative_to(self._get_data_dir()))

        training_config = self._make_training_config()
        replay = _NoReplayBuffer()
        step_offset = (start_stage_number - 1) * int(training_config.total_steps)
        if self._wandb_enabled:
            import wandb

            wandb.config.update(
                {
                    "opd_total_tasks": len(stages),
                    "opd_total_steps_per_stage": training_config.total_steps,
                    "opd_rollout_steps": training_config.rollout_steps,
                    "opd_batch_size": training_config.batch_size,
                    "opd_reference_regularization": (
                        self.central_algorithm_config.reference_regularization
                    ),
                    "opd_data_parallel_devices": min(
                        int(self.central_algorithm_config.data_parallel_devices),
                        jax.local_device_count(),
                    ),
                    "opd_envs_per_stage_task": (
                        int(self.collect_workers_per_device)
                        * max(
                            1,
                            min(
                                jax.local_device_count(),
                                int(self.max_collect_devices),
                            ),
                        )
                    ),
                },
                allow_val_change=True,
            )

        for stage_idx, current_tasks in enumerate(
            stages[start_stage_number - 1:],
            start=start_stage_number - 1,
        ):
            stage_number = stage_idx + 1
            task_name = current_tasks[0]
            print(
                f"\n========== OPD Stage {stage_number}/{len(stages)}: "
                f"{task_name} =========="
            )

            teacher = self._load_teacher(task_name, stage_idx)
            num_envs = max(
                1,
                int(self.collect_workers_per_device)
                * max(1, min(jax.local_device_count(), int(self.max_collect_devices))),
            )
            pool = StageEnvironmentPool(
                current_tasks,
                num_envs,
                self.env,
                seed=self.seed + 100_000 * stage_idx,
            )

            def save_stage_checkpoint(model: Algorithm, update_step: float) -> None:
                self.central_model = model
                self._save_stage_checkpoint(stage_number, int(update_step))

            context = DAggerStageContext(
                task_names=list(current_tasks),
                seen_tasks=task_names[:stage_number],
                teachers={task_name: teacher},
                teacher_baselines={task_name: 1.0},
                replay_buffer=replay,
                stage_index=stage_idx,
                total_stages=len(stages),
                step_offset=step_offset,
                evaluation_fn=lambda model, tasks: (model, 0.0, {task: 0.0 for task in tasks}),
                checkpoint_fn=save_stage_checkpoint,
            )
            try:
                self.central_model = self.central_model.train(
                    training_config,
                    pool,
                    self.env,
                    seed=self.seed + stage_idx,
                    track=self._wandb_enabled,
                    stage_context=context,
                )
            finally:
                pool.close()

            latest = self._latest_stage_checkpoint(stage_number)
            if latest is None:
                raise FileNotFoundError(
                    f"Stage {stage_number} produced no checkpoint."
                )
            self._load_params(latest.relative_to(self._get_data_dir()))
            step_offset += int(training_config.total_steps)
            stats = dict(self.central_model.stats)
            stats["environment_steps"] = step_offset
            self.central_model = self.central_model.replace(stats=stats)
            self._write_stage_metadata(stage_tasks, completed_stage=stage_number)

            del teacher
            gc.collect()
            if hasattr(jax, "clear_caches"):
                jax.clear_caches()

        ended_at = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        print(
            "[OPD] Training finished. "
            f"started_at={started_at}, ended_at={ended_at}. "
            "Run the matching test watcher to evaluate saved checkpoints."
        )
