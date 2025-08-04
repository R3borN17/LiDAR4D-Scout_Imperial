#!/bin/bash
# Simulate LiDAR4D Mini-Dataset Results
# Test novel view synthesis with reduced memory requirements

echo "🎮 Starting LiDAR4D Mini-Dataset Simulation"
echo "📊 Dataset: 500 frames (1500-2000)"
echo "🎬 Novel view synthesis test"

# Set environment
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Clear GPU memory
python3 -c "import torch; torch.cuda.empty_cache(); print('🧹 GPU cache cleared')"

# Check if mini training completed
MINI_CHECKPOINT="workspace/scout_rs16_mini/checkpoints"
if [ ! -d "$MINI_CHECKPOINT" ]; then
    echo "❌ Mini-dataset training not found. Run ./run_mini_training.sh first"
    exit 1
fi

# Check for latest checkpoint
LATEST_CKPT=$(find workspace/scout_rs16_mini/checkpoints -name "*.pth" | sort | tail -1)
if [ -z "$LATEST_CKPT" ]; then
    echo "❌ No checkpoint found in $MINI_CHECKPOINT"
    echo "Make sure training completed successfully"
    exit 1
fi

echo "✅ Found checkpoint: $LATEST_CKPT"

# Run simulation with memory-optimized settings
echo "🚀 Running simulation..."
python main_lidar4d_sim.py \
    --config configs/scout_rs16_mini.txt \
    --workspace simulation/scout_mini_test \
    --ckpt "$LATEST_CKPT" \
    --fov_lidar 15.0 30.0 \
    --H_lidar 16 \
    --W_lidar 900 \
    --shift_x 0.0 \
    --shift_y 2.0 \
    --shift_z 1.0 \
    --align_axis

echo "✅ Mini-dataset simulation completed!"
echo "📁 Results: simulation/scout_mini_test/"
echo "🔍 Check outputs:"
echo "  - Points: simulation/scout_mini_test/points/*.npy"
echo "  - Images: simulation/scout_mini_test/images/*.png"  
echo "  - Video: simulation/scout_mini_test/video/*.mp4"

# Analyze results
echo "📊 Analyzing simulation results..."
python3 -c "
import os
from pathlib import Path

sim_dir = Path('simulation/scout_mini_test')
if sim_dir.exists():
    points_dir = sim_dir / 'points'
    images_dir = sim_dir / 'images'
    video_dir = sim_dir / 'video'
    
    if points_dir.exists():
        point_files = list(points_dir.glob('*.npy'))
        print(f'📍 Point clouds: {len(point_files)} files')
    
    if images_dir.exists():
        image_files = list(images_dir.glob('*.png'))
        print(f'🖼️  Images: {len(image_files)} files')
    
    if video_dir.exists():
        video_files = list(video_dir.glob('*.mp4'))
        print(f'🎥 Videos: {len(video_files)} files')
    
    print('🎉 Simulation analysis complete!')
else:
    print('❌ Simulation directory not found')
"