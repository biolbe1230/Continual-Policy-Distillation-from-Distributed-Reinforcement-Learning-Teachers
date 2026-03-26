CUDA_VISIBLE_DEVICES=8 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONWARNINGS="ignore::UserWarning" \
python examples/multi_task/dtkw_ablation_cfg.py \
    --wandb_project metaworld \
    --wandb_entity yuxuan_li\
    --seed 80 \
    --data_dir ./run_results