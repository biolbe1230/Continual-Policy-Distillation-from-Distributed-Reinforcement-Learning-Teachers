# ENVS
export WANDB_API_KEY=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
export MUJOCO_GL=egl

root_dir=./run_results
exec 2>&1

# CUDA_VISIBLE_DEVICES=1,2 SLCPD_EVAL_WORKERS_PER_DEVICE=16 PYTHONWARNINGS="ignore::UserWarning" \
# python examples/long_cpd/test_central_model.py \
#     --seed 42 \
#     --data_dir ${root_dir} \
#     --run_name "CKACPD_mt40_2" \

CUDA_VISIBLE_DEVICES=0,1 SLCPD_EVAL_WORKERS_PER_DEVICE=16 PYTHONWARNINGS="ignore::UserWarning" \
python examples/long_cpd/test_central_model_v3.py \
    --wandb_project cpd_metaworld \
    --wandb_entity CPD-VLA\
    --seed 42 \
    --data_dir ${root_dir} \
    --run_name CKACPD-feat-MLP \
    --track \
