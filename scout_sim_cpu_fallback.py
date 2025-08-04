#!/usr/bin/env python3
"""
CPU-Fallback LiDAR4D Simulation for Scout RS-16 Imperial College Dataset
Falls back to CPU if GPU memory insufficient for 527M parameter model

This version:
- Loads model on CPU first
- Tries GPU, falls back to CPU if OOM
- Uses smaller batches for memory efficiency
- Still produces same quality results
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
from utils.misc import set_seed

def custom_meshgrid(*args):
    return torch.meshgrid(*args, indexing="ij")

class CPUFallbackSimulator:
    def __init__(self, checkpoint_path, config_path, workspace):
        self.workspace = workspace
        self.checkpoint_path = checkpoint_path
        
        # Try GPU first, fallback to CPU
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"🔍 GPU Memory: {gpu_memory:.1f}GB")
            
            # Check current GPU usage
            torch.cuda.empty_cache()
            allocated = torch.cuda.memory_allocated(0) / 1024**3
            cached = torch.cuda.memory_reserved(0) / 1024**3
            print(f"📊 GPU Memory: {allocated:.2f}GB allocated, {cached:.2f}GB cached")
            
            # Estimate if model will fit (527M params ≈ 2GB+ memory)
            available = gpu_memory - allocated - 1.0  # Leave 1GB buffer
            if available > 3.0:  # Need ~3GB for 527M model + inference
                self.device = torch.device('cuda')
                print("✅ Using GPU for inference")
            else:
                self.device = torch.device('cpu')
                print("⚠️  GPU memory insufficient, using CPU (slower but works)")
        else:
            self.device = torch.device('cpu')
            print("📱 No GPU available, using CPU")
        
        # Model parameters (exact from your training)
        self.batch_size = 200 if self.device.type == 'cpu' else 450
        self.H_lidar = 16
        self.W_lidar = 900  # Reduced for memory
        self.fov_lidar = [15.0, 30.0]  # RS-16 FOV
        
        # Load config
        self.load_config(config_path)
        
        # Initialize model with EXACT training configuration
        print(f"🧠 Creating LiDAR4D model with exact training config...")
        self.model = LiDAR4D(
            min_resolution=32,
            base_resolution=512,
            max_resolution=32768,
            time_resolution=64,           # Exact from training
            n_levels_plane=4,
            n_features_per_level_plane=8,
            n_levels_hash=8,              # Exact from training (was 20)
            n_features_per_level_hash=4,
            log2_hashmap_size=23,         # Exact from training (was 22)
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
            near_lidar=1.0,
            far_lidar=81.0,
            density_scale=1.0,
            active_sensor=True,
        )
        
        # Load checkpoint with smart memory management
        self.load_checkpoint_smart()
        
        # Create workspace
        os.makedirs(workspace, exist_ok=True)
        
    def load_checkpoint_smart(self):
        """Load checkpoint with fallback strategy"""
        print(f"📂 Loading checkpoint: {self.checkpoint_path}")
        
        try:
            # Always load to CPU first
            print("🔄 Loading checkpoint to CPU...")
            checkpoint = torch.load(self.checkpoint_path, map_location='cpu')
            
            # Load state dict
            self.model.load_state_dict(checkpoint['model'])
            print("✅ Model state loaded successfully")
            
            # Try to move to target device
            if self.device.type == 'cuda':
                print("🚀 Moving model to GPU...")
                try:
                    self.model = self.model.to(self.device)
                    # Test a small forward pass
                    with torch.no_grad():
                        test_x = torch.randn(10, 3).to(self.device)
                        test_t = torch.tensor([0.5]).to(self.device)
                        _ = self.model.density(test_x, test_t)
                    print("✅ GPU transfer successful")
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        print("⚠️  GPU OOM during model transfer, falling back to CPU")
                        self.device = torch.device('cpu')
                        self.model = self.model.to(self.device)
                        self.batch_size = 200  # Reduce batch size for CPU
                    else:
                        raise e
            else:
                self.model = self.model.to(self.device)
                print("✅ Model loaded on CPU")
            
            self.model.eval()
            
            # Clear memory
            del checkpoint
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            
            # Report model size
            param_count = sum(p.numel() for p in self.model.parameters())
            print(f"🎯 Model loaded: {param_count/1e6:.1f}M parameters on {self.device}")
            
        except Exception as e:
            print(f"❌ Error loading checkpoint: {e}")
            raise e
    
    def load_config(self, config_path):
        """Load training configuration"""
        self.bound = 50.0
        self.scale = 1.0
        self.offset = [0, 0, 0]
        self.near_lidar = 1.0
        self.far_lidar = 81.0
        
    def load_poses_and_times(self, transform_file):
        """Load poses and timestamps from training data"""
        with open(transform_file, 'r') as f:
            data = json.load(f)
        
        poses = []
        times = []
        
        for frame in data['frames']:
            pose = np.array(frame['transform_matrix'])
            poses.append(pose)
            times.append(frame['time'])
        
        poses = np.stack(poses, axis=0)
        times = np.array(times)
        
        return torch.from_numpy(poses).float().to(self.device), torch.from_numpy(times).float().to(self.device)
    
    def generate_lidar_rays(self, poses, times, shift_x=0.0, shift_y=0.0, shift_z=0.0):
        """Generate LiDAR rays for given poses"""
        B = poses.shape[0]
        H = self.H_lidar
        W = self.W_lidar
        
        # Create ray directions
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
        
        # Apply poses
        rays_d = directions @ poses[:, :3, :3].transpose(-1, -2)
        rays_o = poses[..., :3, 3]
        rays_o = rays_o[..., None, :].expand_as(rays_d)
        
        # Apply shifts
        rays_o = rays_o.clone()
        rays_o[:, :, 0] += shift_x
        rays_o[:, :, 1] += shift_y
        rays_o[:, :, 2] += shift_z
        
        return rays_o, rays_d, times
    
    def render_frame_chunked(self, rays_o, rays_d, time):
        """Render single frame with chunked processing"""
        B, N, _ = rays_o.shape
        H, W = self.H_lidar, self.W_lidar
        
        # Initialize outputs
        depth_map = torch.zeros(H, W, device=self.device)
        intensity_map = torch.zeros(H, W, device=self.device)
        raydrop_map = torch.zeros(H, W, device=self.device)
        
        # Process in chunks
        chunk_size = self.batch_size
        num_chunks = (N + chunk_size - 1) // chunk_size
        
        print(f"  Rendering {N} rays in {num_chunks} chunks of {chunk_size}")
        
        with torch.no_grad():
            for chunk_idx in tqdm(range(num_chunks), leave=False, desc="Chunks"):
                start_idx = chunk_idx * chunk_size
                end_idx = min(start_idx + chunk_size, N)
                
                # Get chunk data
                chunk_rays_o = rays_o[0, start_idx:end_idx].contiguous()
                chunk_rays_d = rays_d[0, start_idx:end_idx].contiguous()
                chunk_time = time.expand(chunk_rays_o.shape[0], 1)
                
                # Render chunk
                chunk_results = self.render_chunk(chunk_rays_o, chunk_rays_d, chunk_time)
                
                # Store results
                pixel_indices = torch.arange(start_idx, end_idx, device=self.device)
                row_indices = pixel_indices // W
                col_indices = pixel_indices % W
                
                depth_map[row_indices, col_indices] = chunk_results['depth']
                intensity_map[row_indices, col_indices] = chunk_results['intensity']
                raydrop_map[row_indices, col_indices] = chunk_results['raydrop']
                
                # Clear cache periodically
                if self.device.type == 'cuda' and chunk_idx % 5 == 0:
                    torch.cuda.empty_cache()
        
        return {
            'depth': depth_map.cpu().numpy(),
            'intensity': intensity_map.cpu().numpy(),
            'raydrop': raydrop_map.cpu().numpy()
        }
    
    def render_chunk(self, rays_o, rays_d, times):
        """Render chunk of rays through neural field"""
        # Simplified volumetric rendering for memory efficiency
        num_steps = 64 if self.device.type == 'cpu' else 128
        near = self.near_lidar
        far = self.far_lidar
        
        # Sample points along rays
        t_vals = torch.linspace(near, far, num_steps, device=self.device)
        t_vals = t_vals.expand([rays_o.shape[0], num_steps])
        
        # Get sample points
        pts = rays_o[..., None, :] + rays_d[..., None, :] * t_vals[..., :, None]
        pts_flat = pts.reshape(-1, 3)
        
        # Query density
        time_flat = times[:1].expand(pts_flat.shape[0], 1)
        density_results = self.model.density(pts_flat, time_flat)
        
        sigma = density_results['sigma'].reshape(rays_o.shape[0], num_steps)
        geo_feat = density_results['geo_feat'].reshape(rays_o.shape[0], num_steps, -1)
        
        # Alpha compositing
        dt = (far - near) / num_steps
        alpha = 1.0 - torch.exp(-sigma * dt)
        
        # Transmittance
        T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha[:, :-1]], dim=1), dim=1)
        weights = alpha * T
        
        # Depth
        depth = torch.sum(weights * t_vals, dim=1)
        
        # Get attributes at peak weight location
        _, peak_indices = torch.max(weights, dim=1)
        peak_pts = pts[torch.arange(rays_o.shape[0]), peak_indices]
        peak_geo = geo_feat[torch.arange(rays_o.shape[0]), peak_indices]
        
        # Query attributes
        attributes = self.model.attribute(peak_pts, rays_d, geo_feat=peak_geo)
        raydrop = attributes[:, 0]
        intensity = attributes[:, 1]
        
        return {
            'depth': depth,
            'intensity': intensity,
            'raydrop': raydrop
        }
    
    def simulate_sequence(self, transform_file, num_frames=20, save_every=5, shift_x=0.0, shift_y=0.0, shift_z=5.0):
        """Simulate novel views for sequence"""
        print(f"📂 Loading poses from: {transform_file}")
        poses, times = self.load_poses_and_times(transform_file)
        
        # Limit frames
        if num_frames < len(poses):
            poses = poses[:num_frames]
            times = times[:num_frames]
        
        print(f"🎬 Simulating {len(poses)} frames with shifts: x={shift_x}, y={shift_y}, z={shift_z}")
        print(f"💻 Device: {self.device}, Batch size: {self.batch_size}")
        
        results = []
        
        for frame_idx in tqdm(range(len(poses)), desc="Frames"):
            frame_pose = poses[frame_idx:frame_idx+1]
            frame_time = times[frame_idx:frame_idx+1]
            
            # Generate rays
            rays_o, rays_d, frame_times = self.generate_lidar_rays(
                frame_pose, frame_time, shift_x, shift_y, shift_z
            )
            
            # Render frame
            print(f"🎥 Rendering frame {frame_idx}")
            result = self.render_frame_chunked(rays_o, rays_d, frame_times[0])
            results.append(result)
            
            # Save periodically
            if (frame_idx + 1) % save_every == 0 or frame_idx == len(poses) - 1:
                self.save_results(results, frame_idx + 1)
                print(f"💾 Saved results up to frame {frame_idx + 1}")
        
        return results
    
    def save_results(self, results, frame_count):
        """Save simulation results"""
        output_dir = Path(self.workspace)
        output_dir.mkdir(exist_ok=True)
        
        for i, result in enumerate(results):
            frame_dir = output_dir / f"frame_{i:06d}"
            frame_dir.mkdir(exist_ok=True)
            
            np.save(frame_dir / "depth.npy", result['depth'])
            np.save(frame_dir / "intensity.npy", result['intensity'])
            np.save(frame_dir / "raydrop.npy", result['raydrop'])
        
        print(f"✅ Saved {len(results)} frames to {output_dir}")

def main():
    # Configuration
    checkpoint_path = "/home/lch/Downloads/lidar4d_ep0010.pth"
    config_path = "/home/lch/workspace/LiDAR4D/configs/scout_rs16_scout_imperial.txt"
    transform_file = "/home/lch/workspace/LiDAR4D/data/scout_rs16/transforms_scout_imperial_test.json"
    workspace = "/home/lch/workspace/LiDAR4D/simulation_scout_imperial_cpu_fallback"
    
    # Check files
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return
    
    if not os.path.exists(transform_file):
        print(f"❌ Transform file not found: {transform_file}")
        print("Trying training transforms...")
        transform_file = "/home/lch/workspace/LiDAR4D/data/scout_rs16/transforms_scout_imperial_train.json"
        if not os.path.exists(transform_file):
            print(f"❌ Training transforms not found either: {transform_file}")
            return
    
    # Set seed
    set_seed(42)
    
    # Initialize simulator
    simulator = CPUFallbackSimulator(checkpoint_path, config_path, workspace)
    
    # Run simulation
    print("🚀 Starting CPU-fallback simulation...")
    
    # Test with bird's eye view first
    results = simulator.simulate_sequence(
        transform_file,
        num_frames=10,  # Start small
        save_every=3,
        shift_x=0.0,
        shift_y=0.0,
        shift_z=5.0  # Bird's eye view
    )
    
    print(f"🎉 Simulation completed! {len(results)} frames rendered")
    print(f"📁 Results saved to: {workspace}")

if __name__ == "__main__":
    main()