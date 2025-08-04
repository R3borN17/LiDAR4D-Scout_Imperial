#!/bin/bash
#SBATCH --job-name=lidar4d_scout_rs16
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=/home/bcl124/logs/lidar4d_scout_%j.out
#SBATCH --error=/home/bcl124/logs/lidar4d_scout_%j.err

# LiCO LiDAR4D Job Script - Scout RS-16 Imperial College
# Using 4D NDF balanced static PCDs as input

echo "========================================"
echo "Starting LiDAR4D Training"
echo "Dataset: Scout RS-16 Imperial College"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Time: $(date)"
echo "========================================"

# Set up environment
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:/usr/local/lib:$LD_LIBRARY_PATH

# Configure for LiDAR4D
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:1024
export CUDA_LAUNCH_BLOCKING=0
export OMP_NUM_THREADS=32
export TCNN_CUDA_ARCHITECTURES=80

# Navigate to LiDAR4D directory (cluster path)
cd /home/bcl124/LiDAR4D

# Create necessary directories
mkdir -p /home/bcl124/logs
mkdir -p workspace/scout_rs16_production
mkdir -p workspace/scout_rs16_production/checkpoints

# Verify data files
echo "Verifying preprocessed data..."
echo "Range views in train directory:"
ls data/scout_rs16/train/*.npy 2>/dev/null | wc -l || echo "No range views found"

echo "Transform files:"
ls -la data/scout_rs16/transforms_*.json 2>/dev/null || echo "No transform files found"

echo "Config file:"
ls -la configs/scout_rs16_scout_imperial.txt 2>/dev/null || echo "No config file found"

# Install dependencies
echo "Installing LiDAR4D dependencies..."
pip install --user --upgrade pip
pip install --user --no-cache-dir \
    "numpy<2.0" \
    tqdm \
    rich \
    scipy \
    lpips \
    packaging \
    torch-ema \
    torchmetrics \
    opencv-python-headless \
    tensorboardX \
    scikit-image \
    open3d==0.17.0 \
    configargparse \
    imageio==2.13.0 \
    imageio-ffmpeg==0.4.8 \
    pyquaternion \
    camtools \
    ninja

echo "Installing tiny-cuda-nn..."
pip install --user git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch

echo "Installing chamferdist (for Chamfer3D)..."
pip install --user git+https://github.com/krrish94/chamferdist.git

# Update Python path
export PYTHONPATH="$HOME/.local/lib/python3.10/site-packages:$PYTHONPATH"
export PATH="$HOME/.local/bin:$PATH"

# Verify environment
echo "Environment check:"
echo "Python: $(command -v python)"
echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"

# Check if tiny-cuda-nn is installed
python -c "import tinycudann" 2>/dev/null && echo "tiny-cuda-nn: OK" || echo "tiny-cuda-nn: Missing"

# Training parameters for Scout RS-16
echo ""
echo "Starting LiDAR4D training at $(date)"
echo "RS-16 specific parameters:"
echo "  - FOV: 15.0° (±15° vertical)"
echo "  - Resolution: 16×1800"
echo "  - Range: 0.4-150.0m"
echo "  - Bound: 50.0m (campus scale)"
echo "  - Epochs: 50"
echo ""

# Debug: Check if our modified files are being used
echo "Debugging file versions..."
echo "Checking main_lidar4d.py for scout_imperial:"
grep -n "scout_imperial" main_lidar4d.py || echo "scout_imperial NOT found in main_lidar4d.py"

echo "Checking kitti360_dataset.py for scout_imperial:"
grep -n "scout_imperial" data/kitti360_dataset.py || echo "scout_imperial NOT found in kitti360_dataset.py"

echo "Python import paths:"
python -c "import sys; print('\\n'.join(sys.path))"

echo "Current working directory:"
pwd

echo "Files in data directory:"
ls -la data/

# Run LiDAR4D training
# Using kitti360 dataloader since Scout data is in KITTI-compatible format
# H_lidar (16) and W_lidar (1800) are read from transform JSON files
python -u main_lidar4d.py \
    --config configs/scout_rs16_scout_imperial.txt \
    --workspace workspace/scout_rs16_production \
    --dataloader kitti360 \
    --path data/scout_rs16 \
    --sequence_id scout_imperial \
    --num_frames 4064 \
    --fov_lidar 15.0 30.0 \
    --near_lidar 0.4 \
    --far_lidar 150.0 \
    --bound 50.0 \
    --scale 0.009899962448715126 \
    --offset 61.61418330300694 9.665323455630215 12.926294136974427 \
    --min_resolution 32 \
    --base_resolution 64 \
    --max_resolution 4096 \
    --time_resolution 64 \
    --n_levels_hash 20 \
    --log2_hashmap_size 22 \
    --lr 1e-2 \
    --iters 30000 \
    --fp16 True \
    --preload True \
    --num_rays_lidar 4096 \
    --num_steps 1024 \
    --patch_size_lidar 1 \
    --alpha_d 1 \
    --alpha_i 0.1 \
    --alpha_r 0.01 \
    2>&1 | tee workspace/scout_rs16_production/training_$(date +%Y%m%d_%H%M%S).log

# Check exit status
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ LiDAR4D training completed successfully at $(date)"
    
    # Check outputs
    echo ""
    echo "Checking training outputs..."
    ls -la workspace/scout_rs16_production/
    
    echo ""
    echo "Checkpoints:"
    ls -la workspace/scout_rs16_production/checkpoints/ 2>/dev/null || echo "No checkpoints found"
    
    # Generate summary
    python -c "
import os
import json
from datetime import datetime

workspace = 'workspace/scout_rs16_production'
checkpoints = os.listdir(os.path.join(workspace, 'checkpoints')) if os.path.exists(os.path.join(workspace, 'checkpoints')) else []

stats = {
    'training_completed': datetime.now().isoformat(),
    'workspace': workspace,
    'checkpoints_count': len(checkpoints),
    'dataset': 'Scout RS-16 Imperial College',
    'input_data': '4D NDF balanced static PCDs',
    'epochs': 50,
    'resolution': '16x1800'
}

print('\n=== TRAINING SUMMARY ===')
print(f'Checkpoints saved: {len(checkpoints)}')
print(f'Workspace: {workspace}')
print(f'Expected outputs: Neural radiance field model for 4D scene')

with open(os.path.join(workspace, 'training_summary.json'), 'w') as f:
    json.dump(stats, f, indent=2)
"
    
else
    echo ""
    echo "❌ LiDAR4D training failed with exit code $?"
    echo "Check error log: /home/bcl124/logs/lidar4d_scout_${SLURM_JOB_ID}.err"
fi

echo ""
echo "========================================"
echo "LiDAR4D job completed at $(date)"
echo "Total runtime: $((SECONDS / 3600))h $(((SECONDS % 3600) / 60))m $((SECONDS % 60))s"
echo "========================================"