from __future__ import annotations

import os
import shutil
import sys
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SUPERLONGCPD_DIR = Path(
    os.environ.get("SUPERLONGCPD_DIR", "/export/pgs/heqijun/SuperLongCPD")
)
if str(SUPERLONGCPD_DIR) not in sys.path:
    sys.path.insert(0, str(SUPERLONGCPD_DIR))

import tyro
import orbax.checkpoint as ocp
from orbax.checkpoint import PyTreeCheckpointer

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    ValueFunctionConfig,
)
from metaworld_algorithms.config.nn import VanillaNetworkConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.config.rl import OnPolicyTrainingConfig
from metaworld_algorithms.checkpoint import get_agent_checkpoint_restore_args
from metaworld_algorithms.cw_v1.tasks import CW10_V1
from metaworld_algorithms.envs.metaworld import MetaworldConfig
from metaworld_algorithms.config.rl import AlgorithmConfig
from metaworld_algorithms.rl.algorithms import (
    GsdePPOConfig,
    PPOConfig,
    get_algorithm_for_config,
)
from metaworld_algorithms.train_teacher import Run


HARD_TEACHER_TASKS = {
    "push-back-v1",
    "shelf-place-v1",
    "stick-pull-v1",
}

DEFAULT_TEACHER_ALGORITHM: Literal["ppo", "gsde_ppo"] = "gsde_ppo"
DEFAULT_BASELINE_TYPE: Literal["mlp", "linear"] = "mlp"
DEFAULT_GSDE_NOISE_STD = 0.15


@dataclass(frozen=True)
class Args:
    seed: int = 64
    data_dir: Path = Path("./run_results/cw_v1_teacher_runs")
    teacher_dir: Path = Path("./run_results/cw_v1_gsde_ppo_teachers")
    task_name: str | None = None
    observation_dim: int = 12
    reward_func_version: str = "v1"
    total_steps: int = int(1e7)
    hard_total_steps: int = int(1e7)
    rollout_steps: int = 20_000
    evaluation_frequency: int = 100_000 // 200
    train_num_envs: int = 8
    train_task_variant_strategy: str = "random"
    eval_num_envs: int = 4
    eval_task_variant_strategy: str = "cycle"
    teacher_algorithm: Literal["ppo", "gsde_ppo"] = DEFAULT_TEACHER_ALGORITHM
    baseline_type: Literal["mlp", "linear"] = DEFAULT_BASELINE_TYPE
    learning_rate: float = 3e-4
    hard_learning_rate: float = 1e-4
    entropy_coefficient: float = 0.005
    hard_entropy_coefficient: float = 0.01
    gsde_noise_std: float = DEFAULT_GSDE_NOISE_STD
    train_terminate_on_success: bool = False
    min_export_success: float = 0.8
    verify_export: bool = True
    verify_episodes: int = 20
    export_verify_top_k: int = 8
    fail_below_min_success: bool = False
    resume: bool = False
    skip_existing: bool = True
    reexport_existing_best: bool = True
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None


def _ppo_config(
    *,
    learning_rate: float = 3e-4,
    entropy_coefficient: float = 0.005,
    baseline_type: Literal["mlp", "linear"] = "mlp",
) -> PPOConfig:
    vf_config = None
    if baseline_type == "mlp":
        vf_config = ValueFunctionConfig(
            network_config=VanillaNetworkConfig(
                width=256,
                depth=3,
                optimizer=OptimizerConfig(lr=learning_rate, max_grad_norm=1.0),
            )
        )
    return PPOConfig(
        num_tasks=1,
        gamma=0.99,
        policy_config=ContinuousActionPolicyConfig(
            network_config=VanillaNetworkConfig(
                width=256,
                depth=3,
                optimizer=OptimizerConfig(lr=learning_rate, max_grad_norm=1.0),
            ),
            squash_tanh=True,
        ),
        vf_config=vf_config,
        baseline_type=baseline_type,
        num_epochs=16,
        num_gradient_steps=32,
        gae_lambda=0.97,
        normalize_advantages=True,
        clip_eps=0.2,
        entropy_coefficient=entropy_coefficient,
    )


def _teacher_config(
    *,
    algorithm: Literal["ppo", "gsde_ppo"] = "ppo",
    learning_rate: float = 3e-4,
    entropy_coefficient: float = 0.005,
    baseline_type: Literal["mlp", "linear"] = "mlp",
    gsde_noise_std: float = 0.15,
) -> AlgorithmConfig:
    if algorithm == "ppo":
        return _ppo_config(
            learning_rate=learning_rate,
            entropy_coefficient=entropy_coefficient,
            baseline_type=baseline_type,
        )
    if algorithm == "gsde_ppo":
        vf_config = None
        if baseline_type == "mlp":
            vf_config = ValueFunctionConfig(
                network_config=VanillaNetworkConfig(
                    width=256,
                    depth=3,
                    optimizer=OptimizerConfig(lr=learning_rate, max_grad_norm=1.0),
                )
            )
        return GsdePPOConfig(
            num_tasks=1,
            gamma=0.99,
            policy_config=ContinuousActionPolicyConfig(
                network_config=VanillaNetworkConfig(
                    width=256,
                    depth=3,
                    optimizer=OptimizerConfig(lr=learning_rate, max_grad_norm=1.0),
                ),
                squash_tanh=True,
            ),
            vf_config=vf_config,
            baseline_type=baseline_type,
            num_epochs=16,
            num_gradient_steps=32,
            gae_lambda=0.97,
            normalize_advantages=True,
            clip_eps=0.2,
            entropy_coefficient=entropy_coefficient,
            gsde_noise_std=gsde_noise_std,
        )
    raise ValueError(f"Unsupported teacher algorithm: {algorithm}")


def _teacher_config_from_metadata(
    metadata: dict | None,
    *,
    fallback_algorithm: Literal["ppo", "gsde_ppo"] = "ppo",
) -> AlgorithmConfig:
    metadata = metadata or {}
    algorithm = str(metadata.get("algorithm", fallback_algorithm))
    if algorithm not in {"ppo", "gsde_ppo"}:
        algorithm = fallback_algorithm
    baseline_type = str(metadata.get("baseline_type", "mlp"))
    if baseline_type not in {"mlp", "linear"}:
        baseline_type = "mlp"
    return _teacher_config(
        algorithm=algorithm,  # type: ignore[arg-type]
        learning_rate=float(metadata.get("learning_rate", 3e-4)),
        entropy_coefficient=float(metadata.get("entropy_coefficient", 0.005)),
        baseline_type=baseline_type,  # type: ignore[arg-type]
        gsde_noise_std=float(metadata.get("gsde_noise_std", 0.15)),
    )


def _task_profile(args: Args, task_name: str) -> dict[str, float | int]:
    hard = task_name in HARD_TEACHER_TASKS
    return {
        "total_steps": int(args.hard_total_steps if hard else args.total_steps),
        "learning_rate": float(
            args.hard_learning_rate if hard else args.learning_rate
        ),
        "entropy_coefficient": float(
            args.hard_entropy_coefficient if hard else args.entropy_coefficient
        ),
    }


def _make_env_config(args: Args, task_name: str) -> MetaworldConfig:
    return MetaworldConfig(
        env_id="MT1",
        env_name=task_name,
        reward_func_version=args.reward_func_version,
        observation_dim=args.observation_dim,
        task_variant_seed=None,
        task_variant_strategy=args.train_task_variant_strategy,
        num_envs=args.train_num_envs,
        vector_strategy="sync",
        max_episode_steps=200,
        terminate_on_success=args.train_terminate_on_success,
        use_one_hot=False,
    )


def _make_run(args: Args, task_name: str, seed: int, *, total_steps: int | None = None) -> Run:
    profile = _task_profile(args, task_name)
    return Run(
        run_name=f"cw10_v1_{args.teacher_algorithm}_teacher_{task_name}",
        seed=int(seed),
        data_dir=args.data_dir,
        env=_make_env_config(args, task_name),
        algorithm=_teacher_config(
            algorithm=args.teacher_algorithm,
            learning_rate=float(profile["learning_rate"]),
            entropy_coefficient=float(profile["entropy_coefficient"]),
            baseline_type=args.baseline_type,
            gsde_noise_std=args.gsde_noise_std,
        ),
        training_config=OnPolicyTrainingConfig(
            total_steps=int(profile["total_steps"] if total_steps is None else total_steps),
            rollout_steps=args.rollout_steps,
            evaluation_frequency=args.evaluation_frequency,
        ),
        checkpoint=True,
        resume=args.resume,
    )


def _checkpoint_candidates(run: Run, top_k: int | None = None) -> list[dict]:
    checkpoint_root = run._get_data_dir() / "checkpoints"
    if not checkpoint_root.exists():
        return []

    candidates = []
    for step_dir in checkpoint_root.iterdir():
        if not step_dir.is_dir() or not step_dir.name.isdigit():
            continue
        metrics_path = step_dir / "metrics" / "metrics"
        if not metrics_path.exists():
            continue
        try:
            with open(metrics_path, "r") as f:
                metrics = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        success = float(metrics.get("mean_success_rate", -1.0))
        candidates.append(
            {
                "step": int(step_dir.name),
                "training_success": success,
                "training_metrics": metrics,
            }
        )
    candidates.sort(
        key=lambda item: (float(item["training_success"]), int(item["step"])),
        reverse=True,
    )
    return candidates if top_k is None else candidates[: max(1, int(top_k))]


def _best_checkpoint_info(run: Run) -> dict | None:
    candidates = _checkpoint_candidates(run, top_k=1)
    return candidates[0] if candidates else None


def _restore_policy_params_from_checkpoint(run: Run, step: int):
    algorithm_cls = get_algorithm_for_config(run.algorithm)
    agent = algorithm_cls.initialize(run.algorithm, run.env, seed=run.seed)
    checkpoint_manager = ocp.CheckpointManager(
        (run._get_data_dir() / "checkpoints").absolute(),
        item_names=("agent", "metadata"),
    )
    try:
        ckpt = checkpoint_manager.restore(
            int(step),
            args=get_agent_checkpoint_restore_args(agent),
        )
        return ckpt["agent"].policy.params
    finally:
        checkpoint_manager.close()


def _evaluate_teacher_params(
    args: Args,
    task_name: str,
    params,
    *,
    seed: int,
    num_episodes: int,
) -> tuple[float, float]:
    env_config = MetaworldConfig(
        env_id="MT1",
        env_name=task_name,
        reward_func_version=args.reward_func_version,
        observation_dim=args.observation_dim,
        task_variant_seed=None,
        task_variant_strategy=args.eval_task_variant_strategy,
        num_envs=args.eval_num_envs,
        vector_strategy="sync",
        max_episode_steps=200,
        terminate_on_success=True,
        use_one_hot=False,
    )
    profile = _task_profile(args, task_name)
    teacher_config = _teacher_config(
        algorithm=args.teacher_algorithm,
        learning_rate=float(profile["learning_rate"]),
        entropy_coefficient=float(profile["entropy_coefficient"]),
        baseline_type=args.baseline_type,
        gsde_noise_std=args.gsde_noise_std,
    )
    algorithm_cls = get_algorithm_for_config(teacher_config)
    teacher = algorithm_cls.initialize(
        teacher_config,
        env_config,
        seed=seed,
    )
    teacher = teacher.replace(policy=teacher.policy.replace(params=params))
    env = env_config.spawn(seed=args.seed + 10_000)
    try:
        mean_success, mean_return, _ = env_config.evaluate(
            env,
            teacher,
            num_episodes=num_episodes,
        )
    finally:
        env.close()
    return float(mean_success), float(mean_return)


def _save_policy_params(dst: Path, params) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    PyTreeCheckpointer().save(dst.absolute(), params)


def _export_policy_params_from_best_checkpoint(
    args: Args,
    run: Run,
    task_name: str,
    teacher_dir: Path,
) -> tuple[Path, dict]:
    candidates = _checkpoint_candidates(
        run,
        top_k=args.export_verify_top_k if args.verify_export else 1,
    )
    if not candidates:
        raise FileNotFoundError(
            f"Teacher run for {task_name} has no checkpoint metrics under "
            f"{run._get_data_dir() / 'checkpoints'}."
        )

    best_export = None
    for candidate in candidates:
        params = _restore_policy_params_from_checkpoint(run, int(candidate["step"]))
        eval_success = None
        eval_return = None
        if args.verify_export:
            eval_success, eval_return = _evaluate_teacher_params(
                args,
                task_name,
                params,
                seed=run.seed,
                num_episodes=args.verify_episodes,
            )
            print(
                f"[CW-v1 Teacher] verify candidate {task_name} "
                f"seed={run.seed} step={candidate['step']} "
                f"train_success={float(candidate['training_success']):.4f} "
                f"eval_success={eval_success:.4f}, return={eval_return:.2f}"
            )
        score = (
            float(eval_success if eval_success is not None else candidate["training_success"]),
            float(candidate["training_success"]),
            int(candidate["step"]),
        )
        export = {
            "params": params,
            "score": score,
            "step": int(candidate["step"]),
            "training_success": float(candidate["training_success"]),
            "training_metrics": candidate["training_metrics"],
            "eval_success": eval_success,
            "eval_return": eval_return,
        }
        if best_export is None or export["score"] > best_export["score"]:
            best_export = export

    assert best_export is not None

    dst = teacher_dir / task_name
    _save_policy_params(dst, best_export["params"])
    metadata = {
        "task": task_name,
        "seed": int(run.seed),
        "algorithm": args.teacher_algorithm,
        "baseline_type": args.baseline_type,
        "learning_rate": float(_task_profile(args, task_name)["learning_rate"]),
        "entropy_coefficient": float(
            _task_profile(args, task_name)["entropy_coefficient"]
        ),
        "gsde_noise_std": float(args.gsde_noise_std),
        "source": f"checkpoint:{best_export['step']}",
        "export_kind": "verified_best_checkpoint" if args.verify_export else "best_checkpoint",
        "training_best_success": best_export["training_success"],
        "export_eval_success": best_export["eval_success"],
        "export_eval_return": best_export["eval_return"],
        "verify_episodes": int(args.verify_episodes),
        "run_dir": str(run._get_data_dir()),
    }
    return dst, metadata


def _copy_teacher_checkpoint(args: Args, run: Run, task_name: str, teacher_dir: Path) -> dict:
    export_kind = "best_checkpoint"
    try:
        dst, metadata = _export_policy_params_from_best_checkpoint(
            args,
            run,
            task_name,
            teacher_dir,
        )
    except FileNotFoundError:
        src = run._get_data_dir() / "best_model"
        export_kind = "best_model"
        if not src.exists():
            src = run._get_data_dir() / task_name
            export_kind = "final_model"
        if not src.exists():
            raise FileNotFoundError(
                f"Teacher run for {task_name} did not produce checkpoints, "
                f"{task_name}, or best_model under {run._get_data_dir()}."
            )
        dst = teacher_dir / task_name
        if dst.exists():
            shutil.rmtree(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
        metadata = {
            "task": task_name,
            "seed": int(run.seed),
            "algorithm": args.teacher_algorithm,
            "baseline_type": args.baseline_type,
            "learning_rate": float(_task_profile(args, task_name)["learning_rate"]),
            "entropy_coefficient": float(
                _task_profile(args, task_name)["entropy_coefficient"]
            ),
            "gsde_noise_std": float(args.gsde_noise_std),
            "source": str(src),
            "export_kind": export_kind,
            "run_dir": str(run._get_data_dir()),
        }

    with open(dst.parent / f"{task_name}.cw_v1_teacher_export.json", "w") as f:
        json.dump(metadata, f, indent=4)
    print(
        f"[CW-v1 Teacher] exported {task_name} from {metadata['source']} "
        f"({metadata['export_kind']}) to {dst}"
    )
    return metadata


def _metadata_success(metadata: dict) -> float:
    value = metadata.get("export_eval_success")
    if value is not None:
        return float(value)
    return float(metadata.get("training_best_success", 0.0))


def _verify_existing_export(args: Args, task_name: str, seed: int) -> dict:
    params_path = args.teacher_dir / task_name
    params = PyTreeCheckpointer().restore(params_path.absolute())
    success, returns = _evaluate_teacher_params(
        args,
        task_name,
        params,
        seed=seed,
        num_episodes=args.verify_episodes,
    )
    metadata = {
        "task": task_name,
        "seed": int(seed),
        "algorithm": args.teacher_algorithm,
        "baseline_type": args.baseline_type,
        "gsde_noise_std": float(args.gsde_noise_std),
        "source": str(params_path),
        "export_kind": "existing_export",
        "export_eval_success": success,
        "export_eval_return": returns,
        "verify_episodes": int(args.verify_episodes),
    }
    with open(params_path.parent / f"{task_name}.cw_v1_teacher_export.json", "w") as f:
        json.dump(metadata, f, indent=4)
    print(
        f"[CW-v1 Teacher] verified existing {task_name}: "
        f"success={success:.4f}, return={returns:.2f}"
    )
    return metadata


def main() -> None:
    args = tyro.cli(Args)
    args.teacher_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)
    task_names = [args.task_name] if args.task_name is not None else list(CW10_V1)
    invalid_tasks = [task for task in task_names if task not in CW10_V1]
    if invalid_tasks:
        raise ValueError(
            f"Unknown CW10-v1 teacher task(s): {invalid_tasks}. "
            f"Expected one of {CW10_V1}."
        )

    summary = {}
    for task_name in task_names:
        profile = _task_profile(args, task_name)
        print(
            f"\n========== CW-v1 {args.teacher_algorithm} teacher pipeline: {task_name} "
            f"(steps={profile['total_steps']}, lr={profile['learning_rate']}, "
            f"entropy={profile['entropy_coefficient']}, seed={seed}) =========="
        )
        exported = args.teacher_dir / task_name

        if args.skip_existing and exported.exists() and not args.reexport_existing_best:
            metadata = (
                _verify_existing_export(args, task_name, seed)
                if args.verify_export
                else {
                    "task": task_name,
                    "seed": seed,
                    "source": str(exported),
                    "export_kind": "existing_export",
                    "export_eval_success": None,
                }
            )
            summary[task_name] = metadata
            if (
                args.fail_below_min_success
                and _metadata_success(metadata) < args.min_export_success
            ):
                raise RuntimeError(
                    f"Existing teacher {task_name} success "
                    f"{_metadata_success(metadata):.4f} < "
                    f"{args.min_export_success:.4f}"
                )
            continue

        run = _make_run(args, task_name, seed)
        has_checkpoints = bool(_checkpoint_candidates(run, top_k=1))
        if args.skip_existing and has_checkpoints:
            print(
                f"[CW-v1 Teacher] re-exporting/verifying existing run "
                f"{run._get_data_dir()}"
            )
        else:
            print(
                f"[CW-v1 Teacher] training {task_name} seed={seed} "
                f"run_dir={run._get_data_dir()}"
            )
            if args.track:
                assert args.wandb_project is not None and args.wandb_entity is not None
                run.enable_wandb(
                    project=args.wandb_project,
                    entity=args.wandb_entity,
                    config=run,
                    resume="allow",
                )
            run.start()

        metadata = _copy_teacher_checkpoint(args, run, task_name, args.teacher_dir)
        summary[task_name] = metadata
        if _metadata_success(metadata) < args.min_export_success:
            message = (
                f"[CW-v1 Teacher] WARNING: {task_name} best verified success "
                f"{_metadata_success(metadata):.4f} < "
                f"{args.min_export_success:.4f}. "
                "Keep this teacher out of student experiments unless this is expected."
            )
            if args.fail_below_min_success:
                raise RuntimeError(message)
            print(message)

    summary_path = args.teacher_dir / "cw_v1_teacher_export_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"[CW-v1 Teacher] wrote export summary to {summary_path}")


if __name__ == "__main__":
    main()
