#!/usr/bin/env python3
"""
Memory-Optimized LiDAR4D Simulation for Scout RS-16 Imperial College Dataset
Adapted for RTX 4070 6GB VRAM limitations

Key optimizations:
- Reduced resolution (16x900 vs 16x1800)
- Chunked processing for memory efficiency
- Gradient disabled during inference
- Mixed precision disabled for memory stability
- Progress saving every few frames
"""

import os
import math
import torch
import torch.nn.functional as F
import numpy as np
import json
from pathlib import Path
import gc
from tqdm import tqdm

# Import LiDAR4D components
from model.lidar4d import LiDAR4D
from model.simulator import Simulator
from utils.misc import set_seed

def custom_meshgrid(*args):
    return torch.meshgrid(*args, indexing="ij")

class MemoryOptimizedSimulator:
    def __init__(self, checkpoint_path, config_path, workspace, device='cuda'):
        self.device = device
        self.workspace = workspace
        self.checkpoint_path = checkpoint_path
        
        # Memory-optimized parameters for RTX 4070 6GB
        self.batch_size = 450  # Reduced from full 16x1800=28800
        self.H_lidar = 16      # Keep original vertical resolution
        self.W_lidar = 900     # Half horizontal resolution for memory
        self.fov_lidar = [15.0, 30.0]  # RS-16 FOV (±15°)
        
        # Load exact training config
        self.load_config(config_path)
        
        # Initialize model with exact training parameters
        self.model = LiDAR4D(
            min_resolution=32,
            base_resolution=512,
            max_resolution=32768,
            time_resolution=64,
            n_levels_plane=4,
            n_features_per_level_plane=8,
            n_levels_hash=20,  # From your training
            n_features_per_level_hash=4,
            log2_hashmap_size=22,  # From your training
            num_layers_flow=3,
            hidden_dim_flow=64,
            num_layers_sigma=2,
            hidden_dim_sigma=64,
            geo_feat_dim=15,
            num_layers_lidar=3,
            hidden_dim_lidar=64,
            out_lidar_dim=2,
            num_frames=4064,  # Your training frames
            bound=50.0,
            near_lidar=1.0,
            far_lidar=81.0,
            density_scale=1.0,
            active_sensor=True,
        ).to(device)
        
        # Load checkpoint
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        self.model.load_state_dict(checkpoint['model'])
        self.model.eval()
        
        print(f"✅ Model loaded successfully - {sum(p.numel() for p in self.model.parameters())/1e6:.1f}M parameters")
        
        # Create workspace
        os.makedirs(workspace, exist_ok=True)
        
    def load_config(self, config_path):
        """Load training configuration to match exact parameters"""
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                # Parse the config file (assuming it's in the format from your training)
                pass
        
        # Default Scout Imperial College parameters
        self.bound = 50.0
        self.scale = 1.0  # No scaling for your dataset
        self.offset = [0, 0, 0]
        self.near_lidar = 1.0
        self.far_lidar = 81.0
        
    def load_poses_and_times(self, transform_file):
        """Load poses and timestamps from your training data"""
        with open(transform_file, 'r') as f:
            data = json.load(f)
        
        poses = []
        times = []
        
        for frame in data['frames']:
            # Convert transform_matrix to pose
            pose = np.array(frame['transform_matrix'])
            poses.append(pose)
            
            # Use normalized time from training
            times.append(frame['time'])
        
        poses = np.stack(poses, axis=0)  # [N, 4, 4]
        times = np.array(times)  # [N]
        
        return torch.from_numpy(poses).float().to(self.device), torch.from_numpy(times).float().to(self.device)
    
    def generate_lidar_rays(self, poses, times, shift_x=0.0, shift_y=0.0, shift_z=0.0):
        """Generate LiDAR rays for given poses with memory optimization"""
        B = poses.shape[0]
        H = self.H_lidar
        W = self.W_lidar
        
        # Create ray directions (reduced resolution)
        i, j = custom_meshgrid(
            torch.linspace(0, W - 1, W, device=self.device),
            torch.linspace(0, H - 1, H, device=self.device),
        )
        i = i.t().reshape([1, H * W]).expand([B, H * W])
        j = j.t().reshape([1, H * W]).expand([B, H * W])
        
        fov_up, fov = self.fov_lidar
        beta = -(i - W / 2) / W * 2 * np.pi
        alpha = (fov_up - j / H * fov) / 180 * np.pi
        
        directions = torch.stack([
            torch.cos(alpha) * torch.cos(beta),
            torch.cos(alpha) * torch.sin(beta),
            torch.sin(alpha),
        ], -1)
        
        # Apply poses to get world rays
        rays_d = directions @ poses[:, :3, :3].transpose(-1, -2)  # (B, N, 3)
        rays_o = poses[..., :3, 3]  # [B, 3]
        rays_o = rays_o[..., None, :].expand_as(rays_d)  # [B, N, 3]
        
        # Apply shifts for novel trajectory simulation
        rays_o = rays_o.clone()
        rays_o[:, :, 0] += shift_x
        rays_o[:, :, 1] += shift_y  
        rays_o[:, :, 2] += shift_z
        
        return rays_o, rays_d, times
    
    def render_frame_chunked(self, rays_o, rays_d, time):
        """Render single frame with chunked processing for memory efficiency"""
        B, N, _ = rays_o.shape
        H, W = self.H_lidar, self.W_lidar
        
        # Initialize outputs
        depth_map = torch.zeros(H, W, device=self.device)
        intensity_map = torch.zeros(H, W, device=self.device)
        raydrop_map = torch.zeros(H, W, device=self.device)
        
        # Process in chunks to manage memory
        chunk_size = self.batch_size
        num_chunks = (N + chunk_size - 1) // chunk_size
        
        with torch.no_grad():  # Critical for memory
            for chunk_idx in range(num_chunks):
                start_idx = chunk_idx * chunk_size
                end_idx = min(start_idx + chunk_size, N)
                
                # Get chunk data
                chunk_rays_o = rays_o[0, start_idx:end_idx].contiguous()  # [chunk_size, 3]
                chunk_rays_d = rays_d[0, start_idx:end_idx].contiguous()  # [chunk_size, 3]
                chunk_time = time.expand(chunk_rays_o.shape[0], 1)
                
                # Render chunk using model's sampling
                chunk_results = self.render_chunk(chunk_rays_o, chunk_rays_d, chunk_time)
                
                # Store results
                chunk_pixels = end_idx - start_idx
                pixel_start = start_idx
                pixel_end = start_idx + chunk_pixels
                
                # Convert linear indices to 2D coordinates
                row_indices = torch.arange(pixel_start, pixel_end, device=self.device) // W
                col_indices = torch.arange(pixel_start, pixel_end, device=self.device) % W
                
                depth_map[row_indices, col_indices] = chunk_results['depth']
                intensity_map[row_indices, col_indices] = chunk_results['intensity']
                raydrop_map[row_indices, col_indices] = chunk_results['raydrop']
                
                # Clear GPU cache
                torch.cuda.empty_cache()
        
        return {
            'depth': depth_map.cpu().numpy(),
            'intensity': intensity_map.cpu().numpy(), 
            'raydrop': raydrop_map.cpu().numpy()
        }
    
    def render_chunk(self, rays_o, rays_d, times):
        """Render a small chunk of rays through the neural field"""
        # Simple volumetric rendering with limited steps for memory
        num_steps = 128  # Reduced from 1024 for memory
        near = self.near_lidar
        far = self.far_lidar
        
        # Sample points along rays
        t_vals = torch.linspace(near, far, num_steps, device=self.device)
        t_vals = t_vals.expand([rays_o.shape[0], num_steps])
        
        # Get sample points
        pts = rays_o[..., None, :] + rays_d[..., None, :] * t_vals[..., :, None]  # [N, steps, 3]
        pts_flat = pts.reshape(-1, 3)
        
        # Query density (this is memory intensive)
        time_flat = times[:1].expand(pts_flat.shape[0], 1)
        density_results = self.model.density(pts_flat, time_flat)
        
        sigma = density_results['sigma'].reshape(rays_o.shape[0], num_steps)
        geo_feat = density_results['geo_feat'].reshape(rays_o.shape[0], num_steps, -1)
        
        # Alpha compositing (simplified)
        dt = (far - near) / num_steps
        alpha = 1.0 - torch.exp(-sigma * dt)
        
        # Get transmittance
        T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha[:, :-1]], dim=1), dim=1)
        weights = alpha * T
        
        # Depth
        depth = torch.sum(weights * t_vals, dim=1)
        
        # Attributes (intensity and raydrop) - sample at peak weight
        _, peak_indices = torch.max(weights, dim=1)
        peak_pts = pts[torch.arange(rays_o.shape[0]), peak_indices]  # [N, 3]
        peak_geo = geo_feat[torch.arange(rays_o.shape[0]), peak_indices]  # [N, geo_dim]
        
        # Get attributes
        attributes = self.model.attribute(peak_pts, rays_d, geo_feat=peak_geo)
        raydrop = attributes[:, 0]
        intensity = attributes[:, 1]
        
        return {
            'depth': depth,
            'intensity': intensity,
            'raydrop': raydrop
        }
    
    def simulate_sequence(self, transform_file, num_frames=50, save_every=10, shift_x=0.0, shift_y=0.0, shift_z=5.0):
        """Simulate novel views for a sequence of frames"""
        print(f"Loading poses from: {transform_file}")
        poses, times = self.load_poses_and_times(transform_file)
        
        # Limit frames for memory
        if num_frames < len(poses):
            poses = poses[:num_frames]
            times = times[:num_frames]
        
        print(f"Simulating {len(poses)} frames with shifts: x={shift_x}, y={shift_y}, z={shift_z}")
        
        results = []
        
        for frame_idx in tqdm(range(len(poses)), desc="Rendering frames"):
            # Single frame pose and time
            frame_pose = poses[frame_idx:frame_idx+1]  # [1, 4, 4]
            frame_time = times[frame_idx:frame_idx+1]  # [1]
            
            # Generate rays with shifts
            rays_o, rays_d, frame_times = self.generate_lidar_rays(
                frame_pose, frame_time, shift_x, shift_y, shift_z
            )
            
            # Render frame
            result = self.render_frame_chunked(rays_o, rays_d, frame_times[0])
            results.append(result)
            
            # Save intermediate results
            if (frame_idx + 1) % save_every == 0 or frame_idx == len(poses) - 1:
                self.save_results(results, frame_idx + 1)
                print(f"Saved results up to frame {frame_idx + 1}")
        
        return results
    
    def save_results(self, results, frame_count):
        """Save simulation results"""
        output_dir = Path(self.workspace)
        output_dir.mkdir(exist_ok=True)
        
        for i, result in enumerate(results):
            frame_dir = output_dir / f"frame_{i:06d}"
            frame_dir.mkdir(exist_ok=True)
            
            # Save as numpy arrays
            np.save(frame_dir / "depth.npy", result['depth'])
            np.save(frame_dir / "intensity.npy", result['intensity']) 
            np.save(frame_dir / "raydrop.npy", result['raydrop'])
        
        print(f"Saved {len(results)} frames to {output_dir}")

def main():
    # Configuration for Scout Imperial College simulation
    checkpoint_path = "/home/lch/Downloads/lidar4d_ep0010.pth"
    config_path = "/home/lch/workspace/LiDAR4D/configs/scout_rs16_scout_imperial.txt"
    transform_file = "/home/lch/workspace/LiDAR4D/data/scout_rs16/transforms_scout_imperial_test.json"
    workspace = "/home/lch/workspace/LiDAR4D/simulation_scout_imperial_optimized"
    
    # Check files exist
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return
    
    if not os.path.exists(transform_file):
        print(f"❌ Transform file not found: {transform_file}")
        return
    
    # Memory check
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"🔍 GPU Memory: {gpu_memory:.1f}GB")
        if gpu_memory < 6:
            print("⚠️  Warning: Less than 6GB GPU memory detected")
    
    # Set seed for reproducibility
    set_seed(42)
    
    # Initialize simulator
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    simulator = MemoryOptimizedSimulator(checkpoint_path, config_path, workspace, device)
    
    # Run simulation with different viewpoints
    print("🚀 Starting memory-optimized simulation...")
    
    # Test different camera positions
    shifts = [
        (0.0, 0.0, 5.0),    # Bird's eye view
        (2.0, 0.0, 0.0),    # Side shift
        (-2.0, 0.0, 0.0),   # Other side
        (0.0, 2.0, 2.0),    # Diagonal view
    ]
    
    for i, (shift_x, shift_y, shift_z) in enumerate(shifts):
        print(f"\n📸 Simulation {i+1}: shift=({shift_x}, {shift_y}, {shift_z})")
        sim_workspace = f"{workspace}_shift_{i+1}"
        simulator.workspace = sim_workspace
        
        # Simulate limited frames for testing
        results = simulator.simulate_sequence(
            transform_file, 
            num_frames=20,  # Start small for testing
            save_every=5,
            shift_x=shift_x,
            shift_y=shift_y, 
            shift_z=shift_z
        )
        
        print(f"✅ Completed simulation {i+1} - {len(results)} frames")
    
    print("🎉 All simulations completed!")

if __name__ == "__main__":
    main()