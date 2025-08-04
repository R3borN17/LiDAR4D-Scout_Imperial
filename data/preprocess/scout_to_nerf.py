#!/usr/bin/env python3
"""
Scout RS-16 to NeRF Transform Generation
Adapted from kitti360_to_nerf.py for Scout RS-16 with KISS-ICP poses

Key adaptations:
- Pose source: KISS-ICP poses (instead of KITTI-360 calibrated poses)  
- LiDAR specs: RS-16 (16×1800) instead of Velodyne (66×1030)
- Data structure: Scout static PCDs instead of KITTI-360 sequences
"""

import json
import argparse
import numpy as np
from pathlib import Path

def get_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sequence_id",
        type=str, 
        default="scout_imperial",
        help="Scout sequence identifier",
    )
    parser.add_argument(
        "--pose_file",
        type=str,
        required=True,
        help="KISS-ICP poses file (KITTI format)"
    )
    parser.add_argument(
        "--times_file",
        type=str,
        default="/home/lch/workspace/times.txt",
        help="Original rosbag timestamps file"
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        required=True,
        help="Total number of processed frames"
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.8,
        help="Training set ratio"
    )
    return parser

def load_kiss_icp_poses(pose_file: str) -> np.ndarray:
    """Load KISS-ICP poses in KITTI format (12 values per line -> 4x4 matrix)"""
    poses = []
    with open(pose_file, 'r') as f:
        for line in f:
            values = [float(x) for x in line.strip().split()]
            if len(values) == 12:
                # Convert 12-value KITTI format to 4x4 matrix
                pose_3x4 = np.array(values).reshape(3, 4)
                pose_4x4 = np.vstack([pose_3x4, [0, 0, 0, 1]])
                poses.append(pose_4x4)
    return np.array(poses)

def load_rosbag_timestamps(times_file: str) -> np.ndarray:
    """Load original rosbag timestamps and normalize to 0.0-1.0 range"""
    timestamps = []
    with open(times_file, 'r') as f:
        for line in f:
            timestamp = float(line.strip())
            timestamps.append(timestamp)
    
    timestamps = np.array(timestamps)
    
    # Normalize to 0.0-1.0 range (same as LiDAR4D expects)
    min_time = timestamps.min()
    max_time = timestamps.max()
    normalized_times = (timestamps - min_time) / (max_time - min_time)
    
    print(f"Loaded {len(timestamps)} timestamps")
    print(f"Original range: {min_time:.6f} to {max_time:.6f}")
    print(f"Normalized range: {normalized_times.min():.6f} to {normalized_times.max():.6f}")
    
    return normalized_times

def main():
    parser = get_arg_parser()
    args = parser.parse_args()

    data_root = Path(__file__).parent.parent
    scout_parent_dir = data_root / "scout_rs16"
    
    sequence_id = args.sequence_id
    num_frames = args.num_frames
    
    print(f"Creating transforms for Scout sequence: {sequence_id}")
    print(f"Total frames: {num_frames}")
    print(f"Pose file: {args.pose_file}")
    print(f"Times file: {args.times_file}")

    # Create frame splits (same logic as original kitti360_to_nerf.py)
    frame_ids = list(range(num_frames))
    
    # Train/test split
    split_idx = int(num_frames * args.train_ratio)
    train_frame_ids = frame_ids[:split_idx]
    test_frame_ids = frame_ids[split_idx:]
    
    # Validation frames (every 10th frame from test set, like original)
    val_frame_ids = test_frame_ids[::10] if len(test_frame_ids) >= 10 else test_frame_ids[:1]

    print(f"Train frames: {len(train_frame_ids)}")
    print(f"Test frames: {len(test_frame_ids)}")  
    print(f"Val frames: {len(val_frame_ids)}")

    # Load KISS-ICP poses (replaces k3.load_lidars from original)
    poses = load_kiss_icp_poses(args.pose_file)
    print(f"Loaded {len(poses)} poses from KISS-ICP")
    
    # ✅ Load original rosbag timestamps (CRITICAL for 4D neural fields)
    normalized_times = load_rosbag_timestamps(args.times_file)
    print(f"Loaded {len(normalized_times)} normalized timestamps")
    
    # Ensure poses, times, and frames all match
    min_length = min(len(poses), len(normalized_times), num_frames)
    poses = poses[:min_length]
    normalized_times = normalized_times[:min_length]
    frame_ids = frame_ids[:min_length]
    
    print(f"Using {min_length} frames (poses, times, and frames all aligned)")

    # Get range view paths (Scout naming convention)
    range_view_dir = scout_parent_dir / "train"
    range_view_paths = [
        range_view_dir / "static_frame_{:06d}.npy".format(int(frame_id)) for frame_id in frame_ids
    ]

    # Get dimensions (RS-16 specifications, equivalent to original lidar_h, lidar_w)
    if range_view_paths and range_view_paths[0].exists():
        lidar_range_image = np.load(range_view_paths[0])
        lidar_h, lidar_w, _ = lidar_range_image.shape
        print(f"Range image dimensions: {lidar_h}×{lidar_w}")
    else:
        # Default RS-16 dimensions
        lidar_h, lidar_w = 16, 1800
        print(f"Using default RS-16 dimensions: {lidar_h}×{lidar_w}")

    # Create splits (same structure as original kitti360_to_nerf.py)
    split_to_frame_ids = {
        "train": train_frame_ids,
        "val": val_frame_ids, 
        "test": test_frame_ids,
    }
    
    for split, indices in split_to_frame_ids.items():
        print(f"Creating {split} split with {len(indices)} frames...")
        
        id_split = [frame_ids[i] for i in indices if i < len(frame_ids)]
        lidar_paths_split = [range_view_paths[i] for i in indices if i < len(range_view_paths)]
        poses_split = [poses[i] for i in indices if i < len(poses)]
        times_split = [normalized_times[i] for i in indices if i < len(normalized_times)]

        # Create JSON structure (same format as original + timestamps)
        json_dict = {
            "w_lidar": lidar_w,
            "h_lidar": lidar_h,
            "num_frames": num_frames,
            "num_frames_split": len(id_split),
            "frames": [
                {
                    "frame_id": frame_id,
                    "lidar_file_path": str(
                        lidar_path.relative_to(scout_parent_dir)
                    ),
                    "lidar2world": pose.tolist(),
                    # ✅ CRITICAL: Normalized timestamp for 4D neural field (0.0 to 1.0)
                    "time": float(time_normalized)
                }
                for (frame_id, lidar_path, pose, time_normalized) in zip(
                    id_split,
                    lidar_paths_split, 
                    poses_split,
                    times_split,
                )
            ],
        }
        
        # Save JSON file (same naming as original)
        json_path = scout_parent_dir / f"transforms_{sequence_id}_{split}.json"
        with open(json_path, "w") as f:
            json.dump(json_dict, f, indent=2)
            print(f"Saved {json_path} with {len(id_split)} frames.")

    print("\nTransform generation complete!")
    print(f"Files created in: {scout_parent_dir}")

if __name__ == "__main__":
    main()