#!/bin/bash
# Scout RS-16 LiDAR4D Preprocessing Pipeline
# Adapted from preprocess_data.sh for Scout Imperial College dataset

DATASET="scout_rs16"
SEQ_ID="scout_imperial"
POSE_FILE="scout_2023-02-20-15-36-18_poses_kitti.txt"
NUM_FRAMES=4064

echo "Starting LiDAR4D preprocessing for Scout RS-16 dataset..."
echo "Dataset: $DATASET"
echo "Sequence ID: $SEQ_ID"
echo "Pose file: $POSE_FILE"
echo "Number of frames: $NUM_FRAMES"
echo ""

# Step 1: Generate range views (already completed manually)
echo "Step 1: Range view generation (already completed)"
echo "Range views are in data/scout_rs16/train/"
echo ""

# Step 2: Generate transform files with timestamps  
echo "Step 2: Generating transform files with KISS-ICP poses and timestamps..."
python -m data.preprocess.scout_to_nerf \
    --sequence_id $SEQ_ID \
    --pose_file $POSE_FILE \
    --num_frames $NUM_FRAMES \
    --times_file /home/lch/workspace/times.txt

if [ $? -ne 0 ]; then
    echo "Error: Transform generation failed"
    exit 1
fi
echo ""

# Step 3: Calculate sequence configuration
echo "Step 3: Calculating sequence configuration..."
python -m data.preprocess.scout_cal_seq_config \
    --dataset $DATASET \
    --sequence_id $SEQ_ID

if [ $? -ne 0 ]; then
    echo "Error: Sequence configuration failed"
    exit 1
fi
echo ""

echo "Scout LiDAR4D preprocessing completed successfully!"
echo "Files generated:"
echo "  - Transform files: data/scout_rs16/transforms_*_*.json"
echo "  - Config file: configs/scout_rs16_scout_imperial.txt"
echo ""
echo "Ready for LiDAR4D training!"