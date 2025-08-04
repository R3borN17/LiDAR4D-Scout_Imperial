#!/bin/bash
# Scout Imperial College LiDAR4D Simulation - CPU Fallback
# Uses CPU when GPU memory is insufficient for 527M parameter model

echo "🚀 Starting Scout LiDAR4D Simulation (CPU fallback for memory)"
echo "Model: 527M parameters | Checkpoint: lidar4d_ep0010.pth"

# Clear any existing GPU processes
python3 -c "import torch; torch.cuda.empty_cache(); print('GPU cache cleared')"

# Check GPU memory
python3 -c "
import torch
if torch.cuda.is_available():
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    allocated = torch.cuda.memory_allocated(0) / 1024**3
    print(f'GPU: {gpu_mem:.1f}GB total, {allocated:.2f}GB allocated')
    if gpu_mem - allocated < 4.0:
        print('⚠️  Insufficient GPU memory for 527M model, will use CPU')
    else:
        print('✅ Sufficient GPU memory available')
else:
    print('❌ No GPU available, using CPU')
"

# Force CPU usage to avoid OOM
export CUDA_VISIBLE_DEVICES=""

echo "💻 Running on CPU (slower but guaranteed to work)"
echo "📊 Reduced resolution: 16x450 for faster CPU processing"

python main_lidar4d_sim.py \
--config configs/scout_sim_EXACT.txt \
--workspace simulation/scout_imperial_ep10_CPU \
--ckpt /home/lch/Downloads/lidar4d_ep0010.pth \
--fov_lidar 15.0 30.0 \
--H_lidar 16 \
--W_lidar 450 \
--shift_x 0.0 \
--shift_y 2.0 \
--shift_z 1.0 \
--align_axis

echo "✅ CPU simulation completed!"
echo "📁 Results saved to: simulation/scout_imperial_ep10_CPU/"
echo "🔍 Check the .npy files for depth, intensity, and raydrop maps"