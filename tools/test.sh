# ENVS
export MUJOCO_GL=egl

root_dir=./run_results
exec 2>&1

# CUDA_VISIBLE_DEVICES=1,2 SLCPD_EVAL_WORKERS_PER_DEVICE=16 PYTHONWARNINGS="ignore::UserWarning" \
# python examples/long_cpd/test_central_model.py \
#     --seed 42 \
#     --data_dir ${root_dir} \
#     --run_name "CKACPD_mt40_2" \

CUDA_VISIBLE_DEVICES=1,2 SLCPD_EVAL_WORKERS_PER_DEVICE=8 PYTHONWARNINGS="ignore::UserWarning" \
python examples/long_cpd/test_central_model.py \
    --seed 42 \
    --data_dir ${root_dir} \
    --run_name "CKACPD_mt40_2" \
