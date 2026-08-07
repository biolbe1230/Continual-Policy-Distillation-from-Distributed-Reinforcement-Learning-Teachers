import multiprocessing as mp

mp.set_start_method("spawn", force=True)

from dataclasses import dataclass
from pathlib import Path

import tyro

from metaworld_algorithms.config.networks import (
    ContinuousActionPolicyConfig,
    SeqTransformerPolicyConfig,
    ValueFunctionConfig,
)
from metaworld_algorithms.config.nn import SwitchTransformerBlockConfig, VanillaNetworkConfig
from metaworld_algorithms.config.optim import OptimizerConfig
from metaworld_algorithms.envs import MetaworldConfig
from metaworld_algorithms.rl.algorithms import RFTPPOConfig, WorkerPPOConfig
from metaworld_algorithms.train_rft_baseline import Run
from metaworld_algorithms.config.rl import KickstartConfig

try:
    from examples.long_cpd.teachers_config import worker_configs
except ModuleNotFoundError:
    from teachers_config import worker_configs


@dataclass(frozen=True)
class Args:
    seed: int = 42
    run_name: str = "mt40_rft_ppo"
    track: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    data_dir: Path = Path("./run_results")
    teacher_dir: Path = Path("/data/models/hqj/metaworld/teachers")
    resume: bool = False
    resume_stage: int | None = None
    train: bool = False


def main() -> None:
    args = tyro.cli(Args)

    run = Run(
        run_name=args.run_name,
        seed=args.seed,
        data_dir=args.data_dir,
        teacher_dir=args.teacher_dir,
        env=MetaworldConfig(
            env_id="MT50",
            terminate_on_success=True,
            use_one_hot=False,
        ),
        central_algorithm_config=RFTPPOConfig(
            num_tasks=1,
            gamma=0.99,
            clip_eps=0.2,
            entropy_coefficient=5e-3,
            vf_coefficient=0.5,
            normalize_advantages=True,
            gae_lambda=0.97,
            num_gradient_steps=32,
            num_epochs=16,
            # Actor 使用与 CPD v3 中心模型一致的 TransformerMoE policy。
            # PPO critic 仍使用 MLP value function，因为 CPD 的 MoE 结构是
            # action policy；项目里没有对应的 MoE value head。
            policy_config=SeqTransformerPolicyConfig(
                network_config=SwitchTransformerBlockConfig(
                    dim=256,
                    use_aux_loss=True,
                    num_experts=16,
                    causal=True,
                    mult=4,
                    layer_norm_exp=False,
                    optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
                ),
                block_depth=1,
                use_tanh=False,
            ),
            hidden_size=256,
            seq_len=1,
            aux_loss_coef=0.01,
            # Use an MLP value function for standard PPO bootstrapping/GAE.
            vf_config=ValueFunctionConfig(
                network_config=VanillaNetworkConfig(
                    width=400,
                    depth=3,
                    optimizer=OptimizerConfig(lr=1e-3, max_grad_norm=1.0),
                ),
            ),
            baseline_type="mlp",
        ),
        test_worker_config=WorkerPPOConfig(
            num_tasks=1,
            gamma=0.99,
            policy_config=ContinuousActionPolicyConfig(
                network_config=VanillaNetworkConfig(
                    optimizer=OptimizerConfig(lr=3e-4, max_grad_norm=1.0),
                ),
                squash_tanh=False,
            ),
            vf_config=None,
            baseline_type="linear",
            num_epochs=16,
            num_gradient_steps=32,
            gae_lambda=0.97,
            target_kl=None,
            clip_vf_loss=False,
            normalize_advantages=False,
            use_kickstart=False,
            use_sync_wandb=True,
            kickstart_config=KickstartConfig(
                aneal_kl=False,
                ks_steps=10000,
                ks_weight=0.5,
                ks_loss_method="KL",
            ),
            use_expert_policy=False,
        ),
        teacher_configs=worker_configs,
        # 40x1 online continual RL stream. Each stage fine-tunes the same PPO
        # policy on one MT1 task and then carries the updated weights forward.
        rft_total_steps=1_000_000,
        rft_rollout_steps=10_000,
        rft_log_frequency=10_000,
        train_num_envs=25,
        train_vector_strategy="async",
        save_frequency=250_000,
        eval_num_episodes=20,
        eval_terminate_on_success=False,
        # ER for RFT is applied by merging sampled prepared replay rollouts into
        # the PPO update batch after the current on-policy rollout is collected.
        # rft_total_steps still counts only current-environment interactions.
        use_replay=False,
        replay_ratio=0.05,
        replay_threshold=0.6,
        replay_buffer_capacity_episodes=None,
        replay_buffer_replacement="balanced_reservoir",
        # CPD-specific expansion/freeze options are off for this baseline.
        use_expand=False,
        disable_param_freeze=True,
        plateau_threshold=0.0,
        plateau_patience=3,
        resume=args.resume,
        resume_stage=args.resume_stage,
    )

    if args.track:
        assert args.wandb_project is not None and args.wandb_entity is not None
        run.enable_wandb(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=run,
            resume="allow",
        )

    if not args.train:
        run.test(
            num_episodes=20,
            poll_interval=30,
            wait_for_training=True,
        )
    else:
        run.start()


if __name__ == "__main__":
    main()
