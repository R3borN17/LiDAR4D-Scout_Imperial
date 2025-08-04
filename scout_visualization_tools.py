#!/usr/bin/env python3
"""
Visualization tools for Scout Imperial College LiDAR4D simulation results
Creates images and point clouds from the numpy outputs
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import cv2
import argparse

def visualize_depth_map(depth_array, save_path=None, title="LiDAR4D Depth"):
    """Visualize depth map with proper scaling"""
    plt.figure(figsize=(12, 4))
    
    # Handle invalid/infinite values
    valid_depth = depth_array[np.isfinite(depth_array) & (depth_array > 0)]
    if len(valid_depth) == 0:
        print("Warning: No valid depth values found")
        return
    
    # Use percentile scaling for better visualization
    vmin = np.percentile(valid_depth, 5)
    vmax = np.percentile(valid_depth, 95)
    
    plt.imshow(depth_array, cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto')
    plt.colorbar(label='Depth (m)')
    plt.title(f"{title} | Range: {vmin:.1f}-{vmax:.1f}m")
    plt.xlabel('Horizontal Angle (bins)')
    plt.ylabel('Vertical Beam (0-15)')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved depth visualization: {save_path}")
    
    plt.show()

def visualize_intensity_map(intensity_array, save_path=None, title="LiDAR4D Intensity"):
    """Visualize intensity map"""
    plt.figure(figsize=(12, 4))
    
    plt.imshow(intensity_array, cmap='hot', vmin=0, vmax=1, aspect='auto')
    plt.colorbar(label='Intensity')
    plt.title(title)
    plt.xlabel('Horizontal Angle (bins)')
    plt.ylabel('Vertical Beam (0-15)')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved intensity visualization: {save_path}")
    
    plt.show()

def visualize_raydrop_map(raydrop_array, save_path=None, title="LiDAR4D Ray Drop"):
    """Visualize ray drop probability"""
    plt.figure(figsize=(12, 4))
    
    plt.imshow(raydrop_array, cmap='Reds', vmin=0, vmax=1, aspect='auto')
    plt.colorbar(label='Ray Drop Probability')
    plt.title(title)
    plt.xlabel('Horizontal Angle (bins)')
    plt.ylabel('Vertical Beam (0-15)')
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved raydrop visualization: {save_path}")
    
    plt.show()

def create_comparison_plot(depth, intensity, raydrop, save_path=None, frame_idx=0):
    """Create side-by-side comparison of all three outputs"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Depth
    valid_depth = depth[np.isfinite(depth) & (depth > 0)]
    if len(valid_depth) > 0:
        vmin, vmax = np.percentile(valid_depth, [5, 95])
        im1 = axes[0].imshow(depth, cmap='viridis', vmin=vmin, vmax=vmax, aspect='auto')
        axes[0].set_title(f'Depth | Frame {frame_idx}')
        plt.colorbar(im1, ax=axes[0], label='Depth (m)')
    
    # Intensity  
    im2 = axes[1].imshow(intensity, cmap='hot', vmin=0, vmax=1, aspect='auto')
    axes[1].set_title(f'Intensity | Frame {frame_idx}')
    plt.colorbar(im2, ax=axes[1], label='Intensity')
    
    # Raydrop
    im3 = axes[2].imshow(raydrop, cmap='Reds', vmin=0, vmax=1, aspect='auto')
    axes[2].set_title(f'Ray Drop | Frame {frame_idx}')
    plt.colorbar(im3, ax=axes[2], label='Ray Drop Prob')
    
    for ax in axes:
        ax.set_xlabel('Horizontal Angle (bins)')
        ax.set_ylabel('Vertical Beam (0-15)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison: {save_path}")
    
    plt.show()

def range_image_to_pointcloud(depth, intensity, H=16, W=900, fov_up=15.0, fov_down=-15.0):
    """Convert range image back to 3D point cloud"""
    # Create angle grids
    fov_range = fov_up - fov_down
    
    # Horizontal angles (azimuth)
    azimuth = np.linspace(-np.pi, np.pi, W)  # -180 to +180 degrees
    
    # Vertical angles (elevation) 
    elevation = np.linspace(np.radians(fov_up), np.radians(fov_down), H)  # +15 to -15 degrees
    
    # Create meshgrid
    azi_grid, ele_grid = np.meshgrid(azimuth, elevation)
    
    # Convert to Cartesian coordinates
    # Only use points with valid depth
    valid_mask = (depth > 0) & np.isfinite(depth)
    
    valid_depth = depth[valid_mask]
    valid_azi = azi_grid[valid_mask] 
    valid_ele = ele_grid[valid_mask]
    valid_intensity = intensity[valid_mask]
    
    # Spherical to Cartesian
    x = valid_depth * np.cos(valid_ele) * np.cos(valid_azi)
    y = valid_depth * np.cos(valid_ele) * np.sin(valid_azi)  
    z = valid_depth * np.sin(valid_ele)
    
    # Stack into point cloud
    points = np.column_stack([x, y, z])
    intensities = valid_intensity
    
    return points, intensities

def save_pointcloud_ply(points, intensities, save_path):
    """Save point cloud as PLY file"""
    with open(save_path, 'w') as f:
        # PLY header
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n") 
        f.write("property float z\n")
        f.write("property float intensity\n")
        f.write("end_header\n")
        
        # Write points
        for i in range(len(points)):
            f.write(f"{points[i,0]:.6f} {points[i,1]:.6f} {points[i,2]:.6f} {intensities[i]:.6f}\n")
    
    print(f"Saved point cloud: {save_path} ({len(points)} points)")

def analyze_simulation_results(workspace_dir):
    """Analyze all simulation results in a workspace"""
    workspace = Path(workspace_dir)
    
    if not workspace.exists():
        print(f"Workspace not found: {workspace_dir}")
        return
    
    # Find all frame directories
    frame_dirs = sorted([d for d in workspace.iterdir() if d.is_dir() and d.name.startswith('frame_')])
    
    print(f"Found {len(frame_dirs)} frames in {workspace_dir}")
    
    # Process each frame
    for i, frame_dir in enumerate(frame_dirs):
        print(f"\nProcessing {frame_dir.name}...")
        
        # Load arrays
        depth_file = frame_dir / "depth.npy"
        intensity_file = frame_dir / "intensity.npy"
        raydrop_file = frame_dir / "raydrop.npy"
        
        if not all(f.exists() for f in [depth_file, intensity_file, raydrop_file]):
            print(f"Missing files in {frame_dir}")
            continue
        
        depth = np.load(depth_file)
        intensity = np.load(intensity_file)
        raydrop = np.load(raydrop_file)
        
        print(f"  Depth: {depth.shape}, range {np.nanmin(depth):.2f}-{np.nanmax(depth):.2f}m")
        print(f"  Intensity: {intensity.shape}, range {np.nanmin(intensity):.3f}-{np.nanmax(intensity):.3f}")
        print(f"  Raydrop: {raydrop.shape}, range {np.nanmin(raydrop):.3f}-{np.nanmax(raydrop):.3f}")
        
        # Create visualizations
        viz_dir = frame_dir / "visualizations"
        viz_dir.mkdir(exist_ok=True)
        
        # Comparison plot
        create_comparison_plot(
            depth, intensity, raydrop,
            save_path=viz_dir / "comparison.png",
            frame_idx=i
        )
        
        # Convert to point cloud
        points, point_intensities = range_image_to_pointcloud(depth, intensity)
        print(f"  Point cloud: {len(points)} valid points")
        
        # Save point cloud
        if len(points) > 0:
            save_pointcloud_ply(
                points, point_intensities,
                frame_dir / "pointcloud.ply"
            )
        
        # Only process first few frames for now
        if i >= 2:
            print("Processed first 3 frames. Use --all flag to process all frames.")
            break

def main():
    parser = argparse.ArgumentParser(description="Visualize Scout LiDAR4D simulation results")
    parser.add_argument("workspace", help="Path to simulation workspace directory")
    parser.add_argument("--all", action="store_true", help="Process all frames (not just first 3)")
    parser.add_argument("--frame", type=int, help="Process specific frame number")
    
    args = parser.parse_args()
    
    if args.frame is not None:
        # Process single frame
        frame_dir = Path(args.workspace) / f"frame_{args.frame:06d}"
        if not frame_dir.exists():
            print(f"Frame directory not found: {frame_dir}")
            return
        
        print(f"Processing single frame: {args.frame}")
        # Load and visualize single frame
        depth = np.load(frame_dir / "depth.npy")
        intensity = np.load(frame_dir / "intensity.npy") 
        raydrop = np.load(frame_dir / "raydrop.npy")
        
        create_comparison_plot(depth, intensity, raydrop, frame_idx=args.frame)
        
        # Convert to point cloud
        points, point_intensities = range_image_to_pointcloud(depth, intensity)
        print(f"Point cloud: {len(points)} valid points")
        
        if len(points) > 0:
            save_pointcloud_ply(points, point_intensities, frame_dir / "pointcloud.ply")
    
    else:
        # Process all frames in workspace
        analyze_simulation_results(args.workspace)

if __name__ == "__main__":
    main()