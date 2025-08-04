#!/bin/bash
# Scout Imperial College LiDAR4D Simulation - EXACT Configuration
# Uses the exact training parameters from your checkpoint

# Clear GPU memory first
python3 -c "import torch; torch.cuda.empty_cache(); print('GPU cache cleared')"

# Memory optimized for RTX 4070 6GB
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export CUDA_LAUNCH_BLOCKING=1

CUDA_VISIBLE_DEVICES=0 python main_lidar4d_sim.py \
--config configs/scout_sim_EXACT.txt \
--workspace simulation/scout_imperial_ep10_EXACT \
--ckpt /home/lch/Downloads/lidar4d_ep0010.pth \
--fov_lidar 15.0 30.0 \
--H_lidar 16 \
--W_lidar 900 \
--shift_x 0.0 \
--shift_y 2.0 \
--shift_z 1.0 \
--align_axis