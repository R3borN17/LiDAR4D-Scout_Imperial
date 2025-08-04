#!/usr/bin/env python3
"""
Intensity Matcher for 4D NDF Static Point Clouds
Matches original RS-16 intensity values to dynamic-removed point clouds
"""

import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
import sys
from pathlib import Path
import argparse

def load_original_pcd_with_intensity(pcd_path):
    """
    Load original PCD file and extract XYZ + intensity
    Handles RS-16 structured format: x y z _ intensity _
    """
    try:
        # Use Open3D for initial loading
        pcd = o3d.io.read_point_cloud(str(pcd_path))
        points = np.asarray(pcd.points)
        
        # For original RS-16 files, we need to read the binary data manually
        # to get the intensity values (Open3D doesn't read custom fields)
        
        with open(pcd_path, 'rb') as f:
            lines = f.read().decode('utf-8', errors='ignore').split('\n')
            
            # Find key parameters
            width, height = 1800, 16  # Default RS-16
            points_count = 28800      # Default RS-16
            data_start = 0
            
            for i, line in enumerate(lines):
                if line.startswith('WIDTH'):
                    width = int(line.split()[1])
                elif line.startswith('HEIGHT'):
                    height = int(line.split()[1])
                elif line.startswith('POINTS'):
                    points_count = int(line.split()[1])
                elif line.startswith('DATA binary'):
                    data_start = i + 1
                    break
            
            # Calculate data offset in bytes
            data_offset = sum(len(line.encode('utf-8')) + 1 for line in lines[:data_start])
            
        # Read binary data manually
        with open(pcd_path, 'rb') as f:
            f.seek(data_offset)
            
            # RS-16 format: x(4) y(4) z(4) _(1*4) intensity(4) _(1*12) = 32 bytes per point
            point_size = 32
            intensities = []
            xyz_points = []
            
            for i in range(points_count):
                data = f.read(point_size)
                if len(data) < point_size:
                    break
                    
                # Unpack: x, y, z (float32), skip 4 bytes, intensity (float32), skip 12 bytes
                x = np.frombuffer(data[0:4], dtype=np.float32)[0]
                y = np.frombuffer(data[4:8], dtype=np.float32)[0]
                z = np.frombuffer(data[8:12], dtype=np.float32)[0]
                # Skip 4 bytes (data[12:16])
                intensity = np.frombuffer(data[16:20], dtype=np.float32)[0]
                # Skip 12 bytes (data[20:32])
                
                xyz_points.append([x, y, z])
                intensities.append(intensity)
            
            return np.array(xyz_points), np.array(intensities)
            
    except Exception as e:
        print(f"Error loading {pcd_path}: {e}")
        return None, None

def load_static_pcd(pcd_path):
    """Load 4D NDF static PCD (XYZ only)"""
    try:
        pcd = o3d.io.read_point_cloud(str(pcd_path))
        return np.asarray(pcd.points)
    except Exception as e:
        print(f"Error loading static PCD {pcd_path}: {e}")
        return None

def match_intensities(original_xyz, original_intensities, static_xyz, tolerance=0.01):
    """
    Match static points to original points and copy intensity values
    
    Args:
        original_xyz: (N, 3) original point coordinates
        original_intensities: (N,) intensity values for original points
        static_xyz: (M, 3) static (dynamic-removed) point coordinates
        tolerance: maximum distance for point matching (meters)
    
    Returns:
        matched_intensities: (M,) intensity values for static points
        match_success_rate: percentage of successful matches
    """
    
    print(f"Matching {len(static_xyz):,} static points to {len(original_xyz):,} original points...")
    
    # Use KDTree for efficient nearest neighbor search
    tree = NearestNeighbors(n_neighbors=1, algorithm='kd_tree')
    tree.fit(original_xyz)
    
    # Find nearest original point for each static point
    distances, indices = tree.kneighbors(static_xyz)
    distances = distances.flatten()
    indices = indices.flatten()
    
    # Filter matches within tolerance
    valid_matches = distances <= tolerance
    match_count = np.sum(valid_matches)
    match_rate = match_count / len(static_xyz) * 100
    
    print(f"Matches within {tolerance}m tolerance: {match_count:,}/{len(static_xyz):,} ({match_rate:.1f}%)")
    print(f"Average match distance: {np.mean(distances[valid_matches]):.4f}m")
    print(f"Max match distance: {np.max(distances[valid_matches]):.4f}m")
    
    # Create intensity array for static points
    matched_intensities = np.zeros(len(static_xyz))
    matched_intensities[valid_matches] = original_intensities[indices[valid_matches]]
    
    # Set default intensity for unmatched points
    unmatched_mask = ~valid_matches
    if np.any(unmatched_mask):
        default_intensity = np.mean(original_intensities)
        matched_intensities[unmatched_mask] = default_intensity
        print(f"Unmatched points assigned default intensity: {default_intensity:.2f}")
    
    return matched_intensities, match_rate

def save_pcd_with_intensity(xyz_points, intensities, output_path):
    """Save point cloud with intensity as PCD file"""
    
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz_points)
    
    # Convert intensity to colors for visualization
    colors = plt.cm.viridis(intensities / np.max(intensities))[:, :3]
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Save as PCD
    o3d.io.write_point_cloud(str(output_path), pcd)
    
    # Also save as text file with intensity
    text_path = output_path.with_suffix('.txt')
    data = np.column_stack([xyz_points, intensities])
    np.savetxt(text_path, data, fmt='%.6f %.6f %.6f %.3f', 
               header='x y z intensity', comments='')
    
    print(f"Saved PCD with intensity: {output_path}")
    print(f"Saved text with intensity: {text_path}")

def process_frame(frame_id, original_dir, static_dir, output_dir, tolerance=0.01):
    """Process a single frame to add intensity"""
    
    # File paths
    original_file = Path(original_dir) / f"{frame_id:06d}.pcd"
    static_file = Path(static_dir) / f"static_frame_{frame_id:06d}.pcd"
    output_file = Path(output_dir) / f"static_frame_{frame_id:06d}_with_intensity.pcd"
    
    # Check files exist
    if not original_file.exists():
        print(f"❌ Original file not found: {original_file}")
        return False
    
    if not static_file.exists():
        print(f"❌ Static file not found: {static_file}")
        return False
    
    print(f"\n🔄 Processing frame {frame_id:06d}...")
    
    # Load data
    original_xyz, original_intensities = load_original_pcd_with_intensity(original_file)
    if original_xyz is None:
        print(f"❌ Failed to load original PCD")
        return False
    
    static_xyz = load_static_pcd(static_file)
    if static_xyz is None:
        print(f"❌ Failed to load static PCD")
        return False
    
    print(f"   Original points: {len(original_xyz):,}")
    print(f"   Static points:   {len(static_xyz):,}")
    print(f"   Point retention: {len(static_xyz)/len(original_xyz):.1%}")
    
    # Match intensities
    matched_intensities, match_rate = match_intensities(
        original_xyz, original_intensities, static_xyz, tolerance
    )
    
    # Save result
    output_file.parent.mkdir(exist_ok=True)
    save_pcd_with_intensity(static_xyz, matched_intensities, output_file)
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Add intensity values to 4D NDF static point clouds')
    parser.add_argument('--original_dir', default='/home/lch/catkin_ws/pcd_sequential',
                       help='Directory with original PCD files')
    parser.add_argument('--static_dir', default='/home/lch/workspace/static_pcds',
                       help='Directory with 4D NDF static PCD files')
    parser.add_argument('--output_dir', default='/home/lch/workspace/LiDAR4D/static_pcds_with_intensity',
                       help='Output directory for PCD files with intensity')
    parser.add_argument('--tolerance', type=float, default=0.01,
                       help='Maximum distance for point matching (meters)')
    parser.add_argument('--frame_start', type=int, default=0,
                       help='First frame to process')
    parser.add_argument('--frame_end', type=int, default=10,
                       help='Last frame to process (exclusive)')
    parser.add_argument('--test_only', action='store_true',
                       help='Process only first frame for testing')
    
    args = parser.parse_args()
    
    if args.test_only:
        args.frame_end = args.frame_start + 1
    
    print("=== 4D NDF INTENSITY MATCHER ===")
    print(f"Original directory: {args.original_dir}")
    print(f"Static directory:   {args.static_dir}")
    print(f"Output directory:   {args.output_dir}")
    print(f"Tolerance:          {args.tolerance}m")
    print(f"Frame range:        {args.frame_start}-{args.frame_end-1}")
    
    # Process frames
    success_count = 0
    for frame_id in range(args.frame_start, args.frame_end):
        if process_frame(frame_id, args.original_dir, args.static_dir, 
                        args.output_dir, args.tolerance):
            success_count += 1
    
    print(f"\n✅ Successfully processed {success_count}/{args.frame_end - args.frame_start} frames")

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    main()