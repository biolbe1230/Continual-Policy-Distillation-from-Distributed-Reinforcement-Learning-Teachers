# ENVS
export MUJOCO_GL=egl

root_dir=./run_results
exec 2>&1

CUDA_VISIBLE_DEVICES=1 SLCPD_EVAL_WORKERS_PER_DEVICE=8 PYTHONWARNINGS="ignore::UserWarning" \
python examples/long_cpd/test_central_model.py \
    --seed 42 \
    --data_dir ${root_dir} \
    --run_name "mt40_1" \
    --start_stage 40 \
    --end_stage 40 \

# CUDA_VISIBLE_DEVICES=1,2 PYTHONWARNINGS="ignore::UserWarning" \
# python examples/long_cpd/test_central_model.py \
#     --seed 42 \
#     --data_dir ${root_dir} \
#     --run_name "mt40_1" \
#     --matrix_test true \
#     --start_stage 1 \
#     --end_stage 5 \