export WANDB_API_KEY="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"
CUDA_VISIBLE_DEVICES=7 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONWARNINGS="ignore::UserWarning" \
python examples/multi_task/dtkw_ablation_cfg.py \
    --wandb_project metaworld \
    --wandb_entity biolbe041230-zhejiang-university\
    --seed 13 \
    --data_dir ./run_results