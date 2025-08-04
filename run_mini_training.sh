#!/bin/bash
# Train LiDAR4D Mini-Dataset (Frames 1500-2000)
# Optimized for RTX 4070 6GB memory constraints

echo "🚀 Starting LiDAR4D Mini-Dataset Training"
echo "📊 Dataset: Frames 1500-2000 (500 frames)"
echo "💻 GPU: RTX 4070 6GB optimized"
echo "⏱️  Expected training time: ~2-3 hours"

# Set environment for memory optimization
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Clear GPU memory
python3 -c "import torch; torch.cuda.empty_cache(); print('🧹 GPU cache cleared')"

# Check GPU memory
python3 -c "
import torch
if torch.cuda.is_available():
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    allocated = torch.cuda.memory_allocated(0) / 1024**3  
    available = gpu_mem - allocated
    print(f'🔍 GPU: {gpu_mem:.1f}GB total, {available:.1f}GB available')
    if available < 2.0:
        print('⚠️  Warning: Less than 2GB available, training may fail')
    else:
        print('✅ Sufficient memory for mini-dataset training')
"

# Create mini dataset first
echo "📂 Creating mini-dataset..."
python create_mini_dataset.py

# Navigate to workspace
cd /home/lch/workspace/LiDAR4D

# Start training
echo "🎯 Starting LiDAR4D training with mini-dataset..."
python main_lidar4d.py \
    --config configs/scout_rs16_mini.txt \
    --workspace workspace/scout_rs16_mini \
    --refine false

echo "✅ Mini-dataset training completed!"
echo "📁 Workspace: workspace/scout_rs16_mini"
echo "🔍 Check logs in workspace/scout_rs16_mini/log_lidar4d.txt"
echo "🎮 Next: Run simulation with ./run_mini_simulation.sh"