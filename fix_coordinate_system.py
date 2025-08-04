#!/usr/bin/env python3
"""
Fix LiDAR4D Range View Coordinate System Issue

Problem: 4D NDF outputs world coordinates, but LiDAR4D expects sensor-relative coordinates
Solution: Transform world coordinates back to sensor-relative using inverse pose transformation
"""

import os
import sys
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path for utils import
sys.path.append('/home/lch/workspace/LiDAR4D')
from data.preprocess.scout_generate_rangeview_fixed import read_pcd_with_intensity, LiDAR_2_Pano_Scout_RS16

def load_poses_kitti_format(pose_file: str) -> list:
    """Load KISS-ICP poses in KITTI format and convert to 4x4 matrices"""
    poses_4x4 = []
    
    with open(pose_file, 'r') as f:
        for line in f:
            values = [float(x) for x in line.strip().split()]
            if len(values) == 12:
                # Convert 12-value KITTI format to 4x4 matrix
                pose_3x4 = np.array(values).reshape(3, 4)
                pose_4x4 = np.eye(4)
                pose_4x4[:3, :] = pose_3x4
                poses_4x4.append(pose_4x4)
    
    print(f"Loaded {len(poses_4x4)} poses from {pose_file}")
    return poses_4x4

def transform_world_to_sensor(points_world: np.ndarray, pose_matrix: np.ndarray) -> np.ndarray:
    """
    Transform points from world coordinates to sensor-relative coordinates
    
    Args:
        points_world: [N, 4] array with XYZI in world coordinates
        pose_matrix: [4, 4] pose matrix (world-to-sensor transformation)
    
    Returns:
        points_sensor: [N, 4] array with XYZI in sensor coordinates
    """
    # Extract XYZ and intensity
    xyz_world = points_world[:, :3]
    intensity = points_world[:, 3:4]
    
    # Convert to homogeneous coordinates
    xyz_world_homo = np.hstack([xyz_world, np.ones((len(xyz_world), 1))])
    
    # Apply inverse pose to get sensor-relative coordinates
    pose_inv = np.linalg.inv(pose_matrix)
    xyz_sensor_homo = (pose_inv @ xyz_world_homo.T).T
    xyz_sensor = xyz_sensor_homo[:, :3]
    
    # Recombine with intensity
    points_sensor = np.hstack([xyz_sensor, intensity])
    
    return points_sensor

def regenerate_range_views():
    """Regenerate all range views with proper coordinate transformation"""
    
    # Paths
    pose_file = "/home/lch/workspace/LiDAR4D/scout_2023-02-20-15-36-18_poses_kitti.txt"
    pcd_dir = Path("/home/lch/workspace/LiDAR4D/static_pcds_with_intensity")
    output_dir = Path("/home/lch/workspace/LiDAR4D/data/scout_rs16/train")
    
    # Load poses
    print("Loading poses...")
    poses_4x4 = load_poses_kitti_format(pose_file)
    
    # Get all PCD files
    pcd_files = sorted(list(pcd_dir.glob("static_frame_*.pcd")))
    print(f"Found {len(pcd_files)} PCD files")
    
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each frame
    successful_frames = 0
    empty_frames = 0
    error_frames = 0
    
    print("Processing frames with coordinate transformation...")
    
    for pcd_path in tqdm(pcd_files):
        try:
            # Extract frame number from filename
            frame_name = pcd_path.stem  # static_frame_XXXXXX
            frame_idx = int(frame_name.split('_')[-1])  # Extract XXXXXX
            
            # Check if pose exists
            if frame_idx >= len(poses_4x4):
                print(f"Warning: No pose for frame {frame_idx}, skipping")
                error_frames += 1
                continue
            
            # Read PCD file (world coordinates)
            points_world = read_pcd_with_intensity(str(pcd_path))
            
            if len(points_world) == 0:
                print(f"Warning: Empty PCD file {pcd_path}")
                empty_frames += 1
                # Still create empty range view
                empty_range_view = np.zeros((16, 1800, 3))
                output_path = output_dir / f"static_frame_{frame_idx:06d}.npy"
                np.save(output_path, empty_range_view)
                continue
            
            # Get corresponding pose
            pose_matrix = poses_4x4[frame_idx]
            
            # Transform from world coordinates to sensor coordinates
            points_sensor = transform_world_to_sensor(points_world, pose_matrix)
            
            # Generate range view (now with sensor-relative coordinates)
            range_view = LiDAR_2_Pano_Scout_RS16(
                points_sensor, 
                lidar_H=16, 
                lidar_W=1800, 
                intrinsics=(15.0, 30.0)
            )
            
            # Verify we got valid data
            if np.count_nonzero(range_view) > 0:
                successful_frames += 1
            else:
                print(f"Warning: Frame {frame_idx} still produces empty range view after transformation")
                empty_frames += 1
            
            # Save range view
            output_path = output_dir / f"static_frame_{frame_idx:06d}.npy"
            np.save(output_path, range_view)
            
        except Exception as e:
            print(f"Error processing {pcd_path}: {e}")
            error_frames += 1
            continue
    
    # Summary
    print(f"\n=== Range View Regeneration Complete ===")
    print(f"Successful frames: {successful_frames}")
    print(f"Empty frames: {empty_frames}")
    print(f"Error frames: {error_frames}")
    print(f"Total processed: {successful_frames + empty_frames + error_frames}")
    print(f"Success rate: {successful_frames / len(pcd_files) * 100:.1f}%")

def test_coordinate_transformation():
    """Test the coordinate transformation on a problematic frame"""
    
    print("=== Testing Coordinate Transformation ===")
    
    # Load poses
    pose_file = "/home/lch/workspace/LiDAR4D/scout_2023-02-20-15-36-18_poses_kitti.txt"
    poses_4x4 = load_poses_kitti_format(pose_file)
    
    # Test on problematic frame
    frame_idx = 1887
    pcd_path = f"/home/lch/workspace/LiDAR4D/static_pcds_with_intensity/static_frame_{frame_idx:06d}.pcd"
    
    print(f"\nTesting frame {frame_idx}...")
    
    # Read PCD (world coordinates)
    points_world = read_pcd_with_intensity(pcd_path)
    print(f"World coordinates:")
    print(f"  Points: {len(points_world)}")
    print(f"  X range: [{points_world[:,0].min():.1f}, {points_world[:,0].max():.1f}]")
    print(f"  Y range: [{points_world[:,1].min():.1f}, {points_world[:,1].max():.1f}]")
    print(f"  Z range: [{points_world[:,2].min():.1f}, {points_world[:,2].max():.1f}]")
    
    # Transform to sensor coordinates
    pose_matrix = poses_4x4[frame_idx]
    points_sensor = transform_world_to_sensor(points_world, pose_matrix)
    
    print(f"\nSensor coordinates (after transformation):")
    print(f"  Points: {len(points_sensor)}")
    print(f"  X range: [{points_sensor[:,0].min():.1f}, {points_sensor[:,0].max():.1f}]")
    print(f"  Y range: [{points_sensor[:,1].min():.1f}, {points_sensor[:,1].max():.1f}]")
    print(f"  Z range: [{points_sensor[:,2].min():.1f}, {points_sensor[:,2].max():.1f}]")
    
    # Generate range view
    range_view = LiDAR_2_Pano_Scout_RS16(points_sensor, lidar_H=16, lidar_W=1800, intrinsics=(15.0, 30.0))
    
    print(f"\nRange view result:")
    print(f"  Shape: {range_view.shape}")
    print(f"  Non-zero values: {np.count_nonzero(range_view)}")
    print(f"  Depth channel non-zero: {np.count_nonzero(range_view[:,:,2])}")
    
    if np.count_nonzero(range_view[:,:,2]) > 0:
        depth_values = range_view[:,:,2][range_view[:,:,2] > 0]
        print(f"  Depth range: [{depth_values.min():.1f}, {depth_values.max():.1f}]")
        print(f"  ✅ SUCCESS: Range view generated successfully!")
    else:
        print(f"  ❌ FAILED: Still empty range view")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test_coordinate_transformation()
    else:
        regenerate_range_views()