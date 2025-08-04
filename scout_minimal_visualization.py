#!/usr/bin/env python3
"""
Minimal LiDAR4D visualization for Scout Imperial dataset
Runs on laptop GPU with reduced memory usage
"""

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import configargparse

# Import the model
from model.lidar4d import LiDAR4D


def load_scout_data(json_path, num_frames=5):
    """Load Scout transforms and select a few frames"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Get first few frames
    frames = data['frames'][:num_frames]
    
    poses = []
    times = []
    
    for frame in frames:
        # Transform matrix
        transform = np.array(frame['lidar2world'])
        poses.append(transform)
        
        # Normalized time
        times.append(frame['time'])
    
    poses = np.stack(poses, axis=0)
    times = np.array(times)
    
    print(f"Loaded {len(frames)} frames")
    print(f"Time range: {times[0]:.3f} to {times[-1]:.3f}")
    
    return poses, times


def generate_lidar_rays(H=16, W=1800, fov_up=15.0, fov_down=15.0):
    """Generate LiDAR ray directions for RS-16"""
    # Create meshgrid for ray directions
    i = torch.linspace(0, W-1, W)
    j = torch.linspace(0, H-1, H)
    i, j = torch.meshgrid(i, j, indexing='ij')
    i = i.t().reshape(-1)
    j = j.t().reshape(-1)
    
    # Convert to spherical coordinates
    fov = fov_up + fov_down
    beta = -(i - W/2) / W * 2 * np.pi  # Horizontal angle
    alpha = (fov_up - j/H * fov) / 180 * np.pi  # Vertical angle
    
    # Ray directions in sensor frame
    directions = torch.stack([
        torch.cos(alpha) * torch.cos(beta),
        torch.cos(alpha) * torch.sin(beta),
        torch.sin(alpha)
    ], dim=-1)
    
    return directions


def visualize_single_frame(model, pose, time, device, H=16, W=900, num_steps=256):
    """Render a single frame with reduced resolution for memory efficiency"""
    # Process in smaller chunks to avoid OOM
    chunk_size = W // 4  # Process 1/4 of rays at a time
    all_depths = []
    all_intensities = []
    
    for start_idx in range(0, W, chunk_size):
        end_idx = min(start_idx + chunk_size, W)
        chunk_W = end_idx - start_idx
        
        # Generate rays for this chunk
        directions = generate_lidar_rays(H, W)[:, start_idx*H:end_idx*H].to(device)
        
        # Transform to world coordinates
        pose_torch = torch.from_numpy(pose).float().to(device)
        rays_d = directions @ pose_torch[:3, :3].T
        rays_o = pose_torch[:3, 3].unsqueeze(0).expand_as(rays_d)
        
        # Add time dimension
        times = torch.full((rays_d.shape[0], 1), time, device=device)
        
        # Render with reduced steps
        model.eval()
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
                outputs = model.render(
                    rays_o.unsqueeze(0),
                    rays_d.unsqueeze(0),
                    times.unsqueeze(0),
                    num_steps=num_steps,
                    stage=0
                )
        
        # Collect results
        depth_chunk = outputs['depth_lidar'].squeeze(0).reshape(H, chunk_W)
        intensity_chunk = outputs['intensity_lidar'].squeeze(0).reshape(H, chunk_W)
        
        all_depths.append(depth_chunk.cpu())
        all_intensities.append(intensity_chunk.cpu())
        
        # Clear GPU memory
        torch.cuda.empty_cache()
    
    # Combine chunks
    depth = torch.cat(all_depths, dim=1).numpy()
    intensity = torch.cat(all_intensities, dim=1).numpy()
    
    return depth, intensity


def main():
    # Configuration
    checkpoint_path = "/home/lch/Downloads/lidar4d_ep0010.pth"
    json_path = "/home/lch/workspace/LiDAR4D/data/scout_rs16/transforms_scout_imperial_train.json"
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load Scout data (just first 3 frames)
    poses, times = load_scout_data(json_path, num_frames=3)
    
    # Create model with exact parameters from training
    model = LiDAR4D(
        min_resolution=32,
        base_resolution=64,
        max_resolution=4096,
        time_resolution=64,
        n_levels_plane=4,
        n_features_per_level_plane=8,
        n_levels_hash=20,
        n_features_per_level_hash=4,
        log2_hashmap_size=22,
        num_layers_flow=3,
        hidden_dim_flow=64,
        num_layers_sigma=2,
        hidden_dim_sigma=64,
        geo_feat_dim=15,
        num_layers_lidar=3,
        hidden_dim_lidar=64,
        out_lidar_dim=2,
        num_frames=4064,
        bound=50.0,
        near_lidar=0.004,
        far_lidar=1.485,
        density_scale=1.0,
        active_sensor=False,
    ).to(device)
    
    print("Model created, loading checkpoint...")
    
    # Load checkpoint with CPU first to avoid OOM
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Load model weights
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    
    print("Checkpoint loaded!")
    
    # Clear cache
    torch.cuda.empty_cache()
    
    # Visualize first frame with reduced resolution
    print("\nRendering frame 0...")
    frame_idx = 0
    
    # Use lower resolution for laptop: 16x900 instead of 16x1800
    depth, intensity = visualize_single_frame(
        model, 
        poses[frame_idx], 
        times[frame_idx], 
        device,
        H=16,
        W=900,  # Half resolution
        num_steps=256  # Reduced steps
    )
    
    # Visualize results
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8))
    
    # Depth map
    im1 = ax1.imshow(depth, cmap='viridis', aspect='auto')
    ax1.set_title(f'Depth Map - Frame {frame_idx} (Time: {times[frame_idx]:.3f})')
    ax1.set_xlabel('Azimuth')
    ax1.set_ylabel('Elevation')
    plt.colorbar(im1, ax=ax1, label='Depth (m)')
    
    # Intensity map
    im2 = ax2.imshow(intensity, cmap='gray', aspect='auto')
    ax2.set_title(f'Intensity Map - Frame {frame_idx}')
    ax2.set_xlabel('Azimuth')
    ax2.set_ylabel('Elevation')
    plt.colorbar(im2, ax=ax2, label='Intensity')
    
    plt.tight_layout()
    plt.savefig('scout_lidar4d_frame0_laptop.png', dpi=150)
    print(f"Saved visualization to scout_lidar4d_frame0_laptop.png")
    plt.show()
    
    # Convert to point cloud
    print("\nConverting to point cloud...")
    
    # Get valid points (where depth > 0)
    valid_mask = depth > 0
    valid_depth = depth[valid_mask]
    valid_intensity = intensity[valid_mask]
    
    # Get ray directions for valid points
    directions = generate_lidar_rays(16, 900).numpy()
    directions = directions.reshape(16, 900, 3)
    valid_directions = directions[valid_mask]
    
    # Convert to 3D points
    points_3d = valid_directions * valid_depth[:, np.newaxis]
    
    # Transform to world coordinates
    rotation = poses[frame_idx][:3, :3]
    translation = poses[frame_idx][:3, 3]
    points_world = points_3d @ rotation.T + translation
    
    print(f"Generated {len(points_world)} 3D points")
    print(f"Point cloud bounds:")
    print(f"  X: [{points_world[:, 0].min():.2f}, {points_world[:, 0].max():.2f}]")
    print(f"  Y: [{points_world[:, 1].min():.2f}, {points_world[:, 1].max():.2f}]")
    print(f"  Z: [{points_world[:, 2].min():.2f}, {points_world[:, 2].max():.2f}]")
    
    # Save point cloud
    save_path = 'scout_lidar4d_frame0_points.txt'
    np.savetxt(save_path, np.hstack([points_world, valid_intensity[:, np.newaxis]]), 
               fmt='%.6f %.6f %.6f %.3f', 
               header='x y z intensity')
    print(f"Saved point cloud to {save_path}")
    
    # Memory usage
    print(f"\nGPU memory used: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()