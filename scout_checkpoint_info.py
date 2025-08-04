#!/usr/bin/env python3
"""
Simple script to inspect LiDAR4D checkpoint and show basic visualization
Works on laptop with minimal GPU memory
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def main():
    checkpoint_path = "/home/lch/Downloads/lidar4d_ep0010.pth"
    
    print("Loading checkpoint...")
    # Load on CPU first
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    print("\nCheckpoint contents:")
    for key in checkpoint.keys():
        if isinstance(checkpoint[key], torch.Tensor):
            print(f"  {key}: {checkpoint[key].shape}")
        elif isinstance(checkpoint[key], dict):
            print(f"  {key}: dict with {len(checkpoint[key])} items")
        else:
            print(f"  {key}: {type(checkpoint[key])}")
    
    # Check model state dict
    if 'model' in checkpoint:
        model_state = checkpoint['model']
    else:
        model_state = checkpoint
    
    print("\nModel architecture from checkpoint:")
    total_params = 0
    
    # Group by component
    components = {
        'hash_encoder': [],
        'plane_encoder': [], 
        'flow_net': [],
        'sigma_net': [],
        'lidar_net': [],
        'other': []
    }
    
    for name, param in model_state.items():
        size = param.numel()
        total_params += size
        
        if 'hash_encoder' in name:
            components['hash_encoder'].append((name, param.shape, size))
        elif 'plane_encoder' in name:
            components['plane_encoder'].append((name, param.shape, size))
        elif 'flow_net' in name:
            components['flow_net'].append((name, param.shape, size))
        elif 'sigma_net' in name:
            components['sigma_net'].append((name, param.shape, size))
        elif 'lidar_net' in name:
            components['lidar_net'].append((name, param.shape, size))
        else:
            components['other'].append((name, param.shape, size))
    
    # Print component summaries
    for comp_name, params in components.items():
        if params:
            comp_total = sum(p[2] for p in params)
            print(f"\n{comp_name.upper()} ({comp_total:,} params, {comp_total/1e6:.1f}M):")
            for name, shape, size in sorted(params)[:5]:  # Show first 5
                print(f"  {name}: {shape}")
            if len(params) > 5:
                print(f"  ... and {len(params)-5} more layers")
    
    print(f"\nTotal parameters: {total_params:,} ({total_params/1e6:.1f}M)")
    
    # Load and visualize a single frame from training data
    print("\nLoading a sample training frame...")
    sample_npy = Path("/home/lch/workspace/LiDAR4D/data/scout_rs16/train/static_frame_000000.npy")
    
    if sample_npy.exists():
        data = np.load(sample_npy)
        print(f"Sample frame shape: {data.shape}")
        print(f"Data range: [{data.min():.3f}, {data.max():.3f}]")
        
        # Visualize the range image
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 10))
        
        # Extract channels
        raydrop = data[:, :, 0]
        intensity = data[:, :, 1]
        depth = data[:, :, 2]
        
        # Plot raydrop
        im1 = ax1.imshow(raydrop, cmap='viridis', aspect='auto')
        ax1.set_title('Ray Drop Probability')
        ax1.set_ylabel('Elevation (16 beams)')
        plt.colorbar(im1, ax=ax1)
        
        # Plot intensity
        im2 = ax2.imshow(intensity, cmap='gray', aspect='auto')
        ax2.set_title('Intensity')
        ax2.set_ylabel('Elevation (16 beams)')
        plt.colorbar(im2, ax=ax2)
        
        # Plot depth
        im3 = ax3.imshow(depth, cmap='plasma', aspect='auto')
        ax3.set_title('Depth (m)')
        ax3.set_ylabel('Elevation (16 beams)')
        ax3.set_xlabel('Azimuth (1800 points)')
        plt.colorbar(im3, ax=ax3)
        
        plt.tight_layout()
        plt.savefig('scout_training_frame_sample.png', dpi=150)
        print("Saved visualization to scout_training_frame_sample.png")
        plt.show()
        
        # Convert to point cloud
        print("\nConverting sample to point cloud...")
        H, W = 16, 1800
        
        # Generate ray directions
        i, j = np.meshgrid(np.arange(W), np.arange(H))
        i = i.flatten()
        j = j.flatten()
        
        # RS-16 FOV parameters
        fov_up = 15.0
        fov_down = 15.0
        fov = fov_up + fov_down
        
        # Convert to spherical coordinates
        beta = -(i - W/2) / W * 2 * np.pi
        alpha = (fov_up - j/H * fov) / 180 * np.pi
        
        # Ray directions
        directions = np.stack([
            np.cos(alpha) * np.cos(beta),
            np.cos(alpha) * np.sin(beta),
            np.sin(alpha)
        ], axis=-1)
        
        # Get valid points
        depth_flat = depth.flatten()
        intensity_flat = intensity.flatten()
        valid_mask = depth_flat > 0
        
        # 3D points
        points_3d = directions[valid_mask] * depth_flat[valid_mask, np.newaxis]
        
        print(f"Generated {len(points_3d)} 3D points")
        print(f"Point cloud bounds:")
        print(f"  X: [{points_3d[:, 0].min():.2f}, {points_3d[:, 0].max():.2f}]")
        print(f"  Y: [{points_3d[:, 1].min():.2f}, {points_3d[:, 1].max():.2f}]")
        print(f"  Z: [{points_3d[:, 2].min():.2f}, {points_3d[:, 2].max():.2f}]")
        
        # Save sample point cloud
        np.savetxt('scout_training_sample_points.txt',
                   np.hstack([points_3d, intensity_flat[valid_mask, np.newaxis]]),
                   fmt='%.6f %.6f %.6f %.3f',
                   header='x y z intensity')
        print("Saved point cloud to scout_training_sample_points.txt")


if __name__ == "__main__":
    main()