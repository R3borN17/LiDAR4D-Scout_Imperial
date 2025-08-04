#!/usr/bin/env python3
"""
Scout RS-16 Sequence Configuration Calculator
Adapted from cal_seq_config.py for Scout RS-16 with KISS-ICP poses

Key adaptations:
- Data source: Scout transform JSON files (instead of KITTI-360)
- LiDAR specs: RS-16 FOV (15°, 30°) instead of Velodyne (2°, 26.9°)  
- Pose source: KISS-ICP poses instead of calibrated KITTI poses
"""

import argparse
import numpy as np
np.set_printoptions(suppress=True)
import os
import sys
import json
import tqdm
from pathlib import Path

# Add parent directory to path for utils import
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.convert import pano_to_lidar

def get_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="scout_rs16",
        choices=["scout_rs16"],
        help="The dataset loader to use.",
    )
    parser.add_argument(
        "--sequence_id",
        type=str, 
        default="scout_imperial", 
        help="Scout sequence identifier",
    )
    return parser

def cal_centerpose_bound_scale_scout(
    lidar_rangeview_paths, lidar2worlds, fov_lidar, bound=1.0
):
    """
    Calculate center pose, bounds and scale for Scout RS-16 data
    Same algorithm as original but with RS-16 FOV parameters
    """
    near = 200
    far = 0
    points_world_list = []
    
    print(f"Processing {len(lidar_rangeview_paths)} range views for bounds calculation...")
    
    for i, lidar_rangeview_path in enumerate(tqdm.tqdm(lidar_rangeview_paths)):
        if not os.path.exists(lidar_rangeview_path):
            print(f"Warning: {lidar_rangeview_path} not found")
            continue
            
        try:
            # Load range view (same as original)
            pano = np.load(lidar_rangeview_path)
            
            # Convert back to point cloud (same process as original)
            point_cloud = pano_to_lidar(pano=pano[:, :, 2], lidar_K=fov_lidar)
            point_cloud = np.concatenate(
                [point_cloud, np.ones(point_cloud.shape[0]).reshape(-1, 1)], -1
            )
            
            # Calculate distances (same as original)
            dis = np.sqrt(
                point_cloud[:, 0] ** 2 + point_cloud[:, 1] ** 2 + point_cloud[:, 2] ** 2
            )
            near = min(min(dis), near)
            far = max(far, max(dis))
            
            # Transform to world coordinates (same as original)
            points_world = (point_cloud @ lidar2worlds[i].T)[:, :3]
            points_world_list.append(points_world)
            
        except Exception as e:
            print(f"Error processing {lidar_rangeview_path}: {e}")
            continue
    
    print("near, far:", near, far)

    if not points_world_list:
        print("Warning: No valid points found, using default values")
        return 1.0, [0.0, 0.0, 0.0]

    # Combine all world points (same as original)
    pc_all_w = np.concatenate(points_world_list)[:, :3]

    # Calculate center pose (same as original)
    centerpose = [
        (np.max(pc_all_w[:, 0]) + np.min(pc_all_w[:, 0])) / 2.0,
        (np.max(pc_all_w[:, 1]) + np.min(pc_all_w[:, 1])) / 2.0,
        (np.max(pc_all_w[:, 2]) + np.min(pc_all_w[:, 2])) / 2.0,
    ]
    print("centerpose: ", centerpose)
    
    # Center the point cloud (same as original)
    pc_all_w_centered = pc_all_w - centerpose

    # Calculate bounds and scale (same as original)
    bound_ori = [
        np.max(pc_all_w_centered[:, 0]),
        np.max(pc_all_w_centered[:, 1]),
        np.max(pc_all_w_centered[:, 2]),
    ]
    scale = bound / np.max(bound_ori)
    print("scale: ", scale)
    
    return scale, centerpose


def get_path_pose_from_scout_json(root_path, sequence_id):
    """
    Load paths and poses from Scout transform JSON
    Replaces get_path_pose_from_json with Scout-specific loading
    """
    json_path = os.path.join(root_path, f"transforms_{sequence_id}_train.json")
    
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Transform file not found: {json_path}")
        
    with open(json_path, "r") as f:
        transform = json.load(f)
        
    num_frames = transform["num_frames"]
    frames = transform["frames"]
    poses_lidar = []
    paths_lidar = []
    
    print(f"Loading Scout data from {json_path}")
    
    for f in tqdm.tqdm(frames, desc="Loading Scout data"):
        pose_lidar = np.array(f["lidar2world"], dtype=np.float32)  # [4, 4]
        f_lidar_path = os.path.join(root_path, f["lidar_file_path"])
        poses_lidar.append(pose_lidar)
        paths_lidar.append(f_lidar_path)
        
    return paths_lidar, poses_lidar, num_frames


def main():
    parser = get_arg_parser()
    args = parser.parse_args()

    # Scout RS-16 data path (equivalent to original KITTI path structure)
    root_path = f"data/{args.dataset}"
    sequence_id = args.sequence_id

    print(f"Calculating config for Scout RS-16 dataset")
    print(f"Root path: {root_path}")
    print(f"Sequence ID: {sequence_id}")

    # Load Scout data (replaces KITTI-360 loading)
    lidar_rangeview_paths, lidar2worlds, num_frames = get_path_pose_from_scout_json(
        root_path, sequence_id=sequence_id
    )
    
    # RS-16 FOV parameters (replaces KITTI's [2.0, 26.9])
    fov_lidar = [15.0, 30.0]  # fov_up, fov_total for RS-16
    print(f"Using RS-16 FOV parameters: {fov_lidar}")

    # Calculate bounds and scale (same algorithm as original)
    scale, centerpose = cal_centerpose_bound_scale_scout(
        lidar_rangeview_paths, lidar2worlds, fov_lidar
    )

    # Save config file (same format as original)
    config_path = f"configs/{args.dataset}_{args.sequence_id}.txt"
    os.makedirs("configs", exist_ok=True)
    
    with open(config_path, "w") as f:
        f.write("dataloader = {}\n".format(args.dataset))
        f.write("path = {}\n".format(root_path))
        f.write("sequence_id = {}\n".format(sequence_id))
        f.write("num_frames = {}\n".format(num_frames))
        f.write("fov_lidar = {}\n".format(fov_lidar))
        f.write("scale = {}\n".format(scale))
        f.write("offset = {}\n".format(centerpose))

    print(f"\nConfig file saved: {config_path}")
    print("Contents:")
    print(f"  dataloader = {args.dataset}")
    print(f"  path = {root_path}")
    print(f"  sequence_id = {sequence_id}")
    print(f"  num_frames = {num_frames}")
    print(f"  fov_lidar = {fov_lidar}")
    print(f"  scale = {scale}")
    print(f"  offset = {centerpose}")

if __name__ == "__main__":
    main()