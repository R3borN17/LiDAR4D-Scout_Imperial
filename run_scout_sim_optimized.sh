#!/bin/bash

# Memory-Optimized Scout Imperial College LiDAR4D Simulation
# Configured for RTX 4070 6GB VRAM limitations

echo "🚀 Starting Scout Imperial College LiDAR4D Simulation (Memory Optimized)"
echo "GPU: RTX 4070 6GB | Resolution: 16x900 | Chunked Processing"

# Set environment
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Navigate to LiDAR4D directory
cd /home/lch/workspace/LiDAR4D

# Check if checkpoint exists
CHECKPOINT="/home/lch/Downloads/lidar4d_ep0010.pth"
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Checkpoint not found: $CHECKPOINT"
    echo "Please ensure your trained checkpoint is available"
    exit 1
fi

# Check if transform file exists
TRANSFORM_FILE="/home/lch/workspace/LiDAR4D/data/scout_rs16/transforms_scout_imperial_test.json"
if [ ! -f "$TRANSFORM_FILE" ]; then
    echo "❌ Transform file not found: $TRANSFORM_FILE"
    echo "Using training transforms instead..."
    TRANSFORM_FILE="/home/lch/workspace/LiDAR4D/data/scout_rs16/transforms_scout_imperial_train.json"
fi

# Run memory-optimized simulation
python scout_sim_memory_optimized.py

echo "✅ Simulation completed! Check results in simulation_scout_imperial_optimized/"
echo "📊 Results include depth maps, intensity maps, and raydrop predictions"
echo "🔍 Each frame saved as .npy files for further analysis"