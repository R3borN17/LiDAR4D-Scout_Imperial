#!/usr/bin/env python3
"""
Create Mini-Dataset for LiDAR4D Testing
Extract frames 1500-2000 (500 frames) from the full Scout Imperial College dataset
This creates a smaller dataset that can fit in RTX 4070 6GB memory for training and simulation.
"""

import json
import shutil
import os
from pathlib import Path
import numpy as np

def create_mini_dataset():
    """Create mini dataset with frames 1500-2000"""
    
    # Paths
    source_data_dir = Path("/home/lch/workspace/LiDAR4D/data/scout_rs16")
    mini_data_dir = Path("/home/lch/workspace/LiDAR4D/data/scout_rs16_mini")
    
    # Frame range
    start_frame = 1500
    end_frame = 2000
    total_frames = end_frame - start_frame
    
    print(f"🎯 Creating mini-dataset with frames {start_frame}-{end_frame-1} ({total_frames} frames)")
    
    # Create mini dataset directory
    mini_data_dir.mkdir(exist_ok=True)
    (mini_data_dir / "train").mkdir(exist_ok=True)
    
    # Process each split (train, val, test)
    for split in ['train', 'val', 'test']:
        source_transform_file = source_data_dir / f"transforms_scout_imperial_{split}.json"
        mini_transform_file = mini_data_dir / f"transforms_scout_imperial_{split}.json"
        
        if not source_transform_file.exists():
            print(f"⚠️  Skipping {split}: {source_transform_file} not found")
            continue
            
        print(f"📂 Processing {split} split...")
        
        # Load source transforms
        with open(source_transform_file, 'r') as f:
            source_data = json.load(f)
        
        # Extract frames in range
        source_frames = source_data['frames']
        selected_frames = []
        
        for i, frame in enumerate(source_frames):
            if start_frame <= i < end_frame:
                # Update frame index to be 0-based for mini dataset
                mini_frame = frame.copy()
                mini_frame['frame_id'] = i - start_frame
                
                # Update time to be normalized within mini dataset
                original_time = frame['time']
                # Renormalize time to [0, 1] for the mini dataset
                mini_time = (i - start_frame) / (total_frames - 1)
                mini_frame['time'] = mini_time
                
                selected_frames.append(mini_frame)
        
        print(f"  Selected {len(selected_frames)} frames from {split}")
        
        if len(selected_frames) == 0:
            print(f"  ⚠️  No frames selected for {split}, skipping...")
            continue
        
        # Create mini transforms JSON
        mini_data = source_data.copy()
        mini_data['frames'] = selected_frames
        
        # Update dataset info
        if 'aabb_scale' in mini_data:
            mini_data['aabb_scale'] = source_data['aabb_scale']  # Keep same bounds
        
        # Save mini transforms
        with open(mini_transform_file, 'w') as f:
            json.dump(mini_data, f, indent=2)
        
        print(f"  ✅ Saved {mini_transform_file}")
        
        # Copy corresponding range image files if they exist
        source_train_dir = source_data_dir / "train"
        mini_train_dir = mini_data_dir / "train"
        
        if source_train_dir.exists():
            print(f"  📁 Copying range image files...")
            copied_count = 0
            
            for frame in selected_frames:
                frame_id = frame['frame_id']
                source_file = source_train_dir / f"{frame_id + start_frame:06d}.npy"  # Original frame number
                mini_file = mini_train_dir / f"{frame_id:06d}.npy"  # New sequential number
                
                if source_file.exists():
                    shutil.copy2(source_file, mini_file)
                    copied_count += 1
            
            print(f"  ✅ Copied {copied_count} range image files")
    
    # Create mini config file
    create_mini_config(mini_data_dir, total_frames)
    
    print(f"\n🎉 Mini-dataset created successfully!")
    print(f"📁 Location: {mini_data_dir}")
    print(f"📊 Frames: {total_frames} (reduced from 4,064)")
    print(f"💾 Expected model size: ~{estimate_model_size(total_frames):.1f}M parameters")

def create_mini_config(mini_data_dir, num_frames):
    """Create configuration file for mini dataset"""
    config_content = f"""# Scout Imperial College Mini-Dataset Configuration  
# Frames 1500-2000 (500 frames) for RTX 4070 6GB testing

# Dataset
dataloader = kitti360
path = data/scout_rs16_mini
sequence_id = scout_imperial
preload = false
bound = 50.0
scale = 0.009899962448715126
offset = [61.61418330300694, 9.665323455630215, 12.926294136974427]
near_lidar = 0.4
far_lidar = 150.0
fov_lidar = [15.0, 30.0]
num_frames = {num_frames}
active_sensor = false
density_scale = 1
fp16 = true
num_steps = 768

# Mini-Dataset Optimized Architecture (Reduced for GPU memory)
min_resolution = 32
base_resolution = 64
max_resolution = 2048          # Reduced from 4096
time_resolution = 32           # Reduced from 64  
n_levels_plane = 4
n_features_per_level_plane = 8
n_levels_hash = 16             # Reduced from 20
n_features_per_level_hash = 4
log2_hashmap_size = 20         # Reduced from 22

# Neural Networks
num_layers_flow = 3
hidden_dim_flow = 64
num_layers_sigma = 2
hidden_dim_sigma = 64
geo_feat_dim = 15
num_layers_lidar = 3
hidden_dim_lidar = 64
out_lidar_dim = 2
use_refine = false             # Disable refinement to avoid RS-16 error

# Training (Optimized for mini dataset)
iters = 5000                   # Reduced from 30000
lr = 0.01
eval_interval = 50             # More frequent evaluation
"""
    
    config_file = Path("/home/lch/workspace/LiDAR4D/configs/scout_rs16_mini.txt")
    with open(config_file, 'w') as f:
        f.write(config_content)
    
    print(f"📝 Created config file: {config_file}")

def estimate_model_size(num_frames):
    """Estimate model size based on reduced parameters"""
    # Reduced hash parameters
    # Original: 20 levels, log2=22 → ~503M parameters for hash grids
    # Mini: 16 levels, log2=20 → ~125M parameters for hash grids
    # Time resolution: 64→32, frames: 4064→500
    
    # Rough estimate based on parameter reduction
    original_size = 527  # Million parameters
    hash_reduction = (16/20) * (2**20/2**22) * (32/64) * (500/4064)  # ~0.04x
    mini_size = original_size * hash_reduction + 15  # Keep other networks roughly same
    
    return mini_size

def main():
    print("🚀 Creating LiDAR4D Mini-Dataset (Frames 1500-2000)")
    print("="*60)
    
    create_mini_dataset()
    
    print("\n" + "="*60)
    print("📋 NEXT STEPS:")
    print("1. Train mini model: python main_lidar4d.py --config configs/scout_rs16_mini.txt")
    print("2. Test simulation: ./run_mini_simulation.sh")
    print("3. If successful, scale up to full dataset on larger GPU")
    print("="*60)

if __name__ == "__main__":
    main()