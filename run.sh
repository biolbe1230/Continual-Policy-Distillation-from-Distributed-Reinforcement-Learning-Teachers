CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_MEM_FRACTION=0.8 PYTHONWARNINGS="ignore::UserWarning" \
python examples/multi_task/dtkw_ablation_cfg.py \
    --wandb_project metaworld \
    --wandb_entity yuxuan_li\
    --seed 80 \
    --data_dir /data/models/run_results