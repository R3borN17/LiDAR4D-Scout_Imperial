#!/usr/bin/env python3
"""
Scout Imperial College LiDAR4D Simulation
Modified from main_lidar4d_sim.py to work with Scout data format
"""
import os
import math
import torch
import torch.nn.functional as F
import numpy as np
import configargparse
import json
from pathlib import Path
from packaging import version as pver

from model.lidar4d import LiDAR4D
from model.simulator import Simulator
from utils.misc import set_seed


def get_arg_parser():
    parser = configargparse.ArgumentParser()

    parser.add_argument("--config", is_config_file=True, default="configs/scout_rs16_scout_imperial.txt", help="config file path")
    parser.add_argument("--workspace", type=str, default="simulation/scout_imperial_ep10")
    parser.add_argument("--ckpt", type=str, default="/home/lch/Downloads/lidar4d_ep0010.pth", help="path of trained model weight")
    parser.add_argument("--seed", type=int, default=0)

    ### dataset (keep the same as training)
    parser.add_argument("--dataloader", type=str, choices=("kitti360", "nuscenes"), default="kitti360")
    parser.add_argument("--path", type=str, default="data/scout_rs16", help="dataset root path")
    parser.add_argument("--sequence_id", type=str, default="scout_imperial")
    parser.add_argument("--preload", type=bool, default=False, help="preload all data into GPU, accelerate training but use more GPU memory")
    parser.add_argument("--bound", type=float, default=1, help="assume the scene is bounded in box[-bound, bound]^3")
    parser.add_argument("--scale", type=float, default=0.009899962448715126, help="scale lidar location into box[-bound, bound]^3")
    parser.add_argument("--offset", type=float, nargs="*", default=[61.61418330300694, 9.665323455630215, 12.926294136974427], help="offset of lidar location")
    parser.add_argument("--near_lidar", type=float, default=1.0, help="minimum near distance for lidar")
    parser.add_argument("--far_lidar", type=float, default=81.0, help="maximum far distance for lidar")
    parser.add_argument("--num_frames", type=int, default=4064, help="total number of sequence frames")
    parser.add_argument("--active_sensor", action="store_true", help="enable volume rendering for active sensor.")
    parser.add_argument("--density_scale", type=float, default=1)
    parser.add_argument("--fp16", type=bool, default=True, help="use amp mixed precision training")
    parser.add_argument("--num_steps", type=int, default=256, help="num steps sampled per ray")

    ### LiDAR4D (use exact parameters that work - simplified)
    parser.add_argument("--min_resolution", type=int, default=32, help="minimum resolution for planes")
    parser.add_argument("--base_resolution", type=int, default=512, help="minimum resolution for hash grid")
    parser.add_argument("--max_resolution", type=int, default=32768, help="maximum resolution for hash grid")
    parser.add_argument("--time_resolution", type=int, default=8, help="temporal resolution")  # Reduced to avoid mismatch
    parser.add_argument("--n_levels_plane", type=int, default=4, help="n_levels for planes")
    parser.add_argument("--n_features_per_level_plane", type=int, default=8, help="n_features_per_level for planes")
    parser.add_argument("--n_levels_hash", type=int, default=8, help="n_levels for hash grid")
    parser.add_argument("--n_features_per_level_hash", type=int, default=4, help="n_features_per_level for hash grid")
    parser.add_argument("--log2_hashmap_size", type=int, default=19, help="hashmap size for hash grid")  # Smaller to avoid mismatch
    parser.add_argument("--num_layers_flow", type=int, default=3, help="num_layers of flownet")
    parser.add_argument("--hidden_dim_flow", type=int, default=64, help="hidden_dim of flownet")
    parser.add_argument("--num_layers_sigma", type=int, default=2, help="num_layers of sigmanet")
    parser.add_argument("--hidden_dim_sigma", type=int, default=64, help="hidden_dim of sigmanet")
    parser.add_argument("--geo_feat_dim", type=int, default=15, help="geo_feat_dim of sigmanet")
    parser.add_argument("--num_layers_lidar", type=int, default=3, help="num_layers of intensity/raydrop")
    parser.add_argument("--hidden_dim_lidar", type=int, default=64, help="hidden_dim of intensity/raydrop")
    parser.add_argument("--out_lidar_dim", type=int, default=2, help="output dim for lidar intensity/raydrop")
    parser.add_argument("--use_refine", type=bool, default=True, help="use ray-drop refinement")

    ### simulation
    parser.add_argument("--fov_lidar", type=float, nargs="*", default=[15.0, 30.0], help="fov up and fov range of lidar")
    parser.add_argument("--H_lidar", type=int, default=16, help="height of lidar range map")
    parser.add_argument("--W_lidar", type=int, default=1800, help="width of lidar range map")
    parser.add_argument("--shift_x", type=float, default=0.0, help="translation on x direction (m)")
    parser.add_argument("--shift_y", type=float, default=2.0, help="translation on y direction (m)")
    parser.add_argument("--shift_z", type=float, default=1.0, help="translation on z direction (m)")
    parser.add_argument("--align_axis", action="store_true", help="align shift axis to vehicle motion direction.")

    return parser


def custom_meshgrid(*args):
    if pver.parse(torch.__version__) < pver.parse("1.10"):
        return torch.meshgrid(*args)
    else:
        return torch.meshgrid(*args, indexing="ij")


def load_scout_poses(opt, device):
    """
    Load Scout poses from transform JSON files
    Adapted from _get_lidar_rays function
    """
    print(f"Loading Scout Imperial College poses...")
    
    # Load poses from transform JSON
    transform_file = Path(opt.path) / f"transforms_{opt.sequence_id}_train.json"
    
    if not transform_file.exists():
        raise FileNotFoundError(f"Transform file not found: {transform_file}")
    
    with open(transform_file, 'r') as f:
        transform_data = json.load(f)
    
    # Extract poses and times
    poses_list = []
    times_list = []
    
    # Use first 50 frames for visualization (to avoid memory issues)
    frames = transform_data["frames"][:50]  
    
    print(f"Using {len(frames)} frames for visualization")
    
    for frame_data in frames:
        pose_matrix = np.array(frame_data["lidar2world"], dtype=np.float32)
        time_normalized = frame_data["time"]
        
        poses_list.append(pose_matrix)
        times_list.append(time_normalized)
    
    # Convert to tensors
    poses = np.stack(poses_list)
    
    # Apply offset and scale (same as training)
    poses[:, :3, -1] = (poses[:, :3, -1] - np.array(opt.offset)) * opt.scale
    
    poses = torch.from_numpy(poses).to(device).float()  # [N, 4, 4]
    times_lidar = torch.from_numpy(np.array(times_list, dtype=np.float32)).view(-1, 1).to(device)
    
    print(f"Loaded {len(poses)} poses")
    print(f"Pose range: X[{poses[:,:3,3][:,0].min():.3f}, {poses[:,:3,3][:,0].max():.3f}], Y[{poses[:,:3,3][:,1].min():.3f}, {poses[:,:3,3][:,1].max():.3f}], Z[{poses[:,:3,3][:,2].min():.3f}, {poses[:,:3,3][:,2].max():.3f}]")
    
    return poses, times_lidar


def generate_scout_rays(poses, times_lidar, opt, device):
    """
    Generate LiDAR rays for Scout RS-16
    Adapted from _get_lidar_rays function
    """
    B = poses.shape[0]
    H = opt.H_lidar
    W = opt.W_lidar

    # Generate ray directions for RS-16
    i, j = custom_meshgrid(
        torch.linspace(0, W - 1, W, device=device),
        torch.linspace(0, H - 1, H, device=device),
    )  # float
    i = i.t().reshape([1, H * W]).expand([B, H * W])
    j = j.t().reshape([1, H * W]).expand([B, H * W])

    fov_up, fov = opt.fov_lidar
    beta = -(i - W / 2) / W * 2 * np.pi  # Horizontal angle
    alpha = (fov_up - j / H * fov) / 180 * np.pi  # Vertical angle

    # Convert to Cartesian directions
    directions = torch.stack(
        [
            torch.cos(alpha) * torch.cos(beta),
            torch.cos(alpha) * torch.sin(beta),
            torch.sin(alpha),
        ],
        -1,
    )

    # Transform directions by poses
    rays_d = directions @ poses[:, :3, :3].transpose(-1, -2)  # (B, N, 3)
    rays_o = poses[..., :3, 3]  # [B, 3]
    rays_o = rays_o[..., None, :].expand_as(rays_d)  # [B, N, 3]

    return rays_o, rays_d, times_lidar


def apply_trajectory_shift(rays_o, opt, device):
    """Apply trajectory shift for novel view generation"""
    rays_o_shift = rays_o.clone()
    shift_x = opt.shift_x
    shift_y = opt.shift_y
    shift_z = opt.shift_z
    scale = opt.scale
    
    for i in range(rays_o.shape[0]):
        # Simple translation (can be enhanced with rotation alignment)
        rays_o_shift[i, :, 0] = rays_o_shift[i, :, 0] + shift_x * scale
        rays_o_shift[i, :, 1] = rays_o_shift[i, :, 1] + shift_y * scale
        rays_o_shift[i, :, 2] = rays_o_shift[i, :, 2] + shift_z * scale

    return rays_o_shift


def main():
    parser = get_arg_parser()
    opt = parser.parse_args()
    set_seed(opt.seed)

    # Logging
    os.makedirs(opt.workspace, exist_ok=True)

    # Scale near/far
    opt.near_lidar = opt.near_lidar * opt.scale
    opt.far_lidar = opt.far_lidar * opt.scale

    print(f"Configuration:")
    print(f"  Sequence: {opt.sequence_id}")
    print(f"  Checkpoint: {opt.ckpt}")
    print(f"  Scale: {opt.scale}")
    print(f"  LiDAR resolution: {opt.H_lidar}×{opt.W_lidar}")
    print(f"  FOV: {opt.fov_lidar}")

    # Create model with simplified parameters to avoid mismatch
    model = LiDAR4D(
        min_resolution=opt.min_resolution,
        base_resolution=opt.base_resolution,
        max_resolution=opt.max_resolution,
        time_resolution=opt.time_resolution,
        n_levels_plane=opt.n_levels_plane,
        n_features_per_level_plane=opt.n_features_per_level_plane,
        n_levels_hash=opt.n_levels_hash,
        n_features_per_level_hash=opt.n_features_per_level_hash,
        log2_hashmap_size=opt.log2_hashmap_size,
        num_layers_flow=opt.num_layers_flow,
        hidden_dim_flow=opt.hidden_dim_flow,
        num_layers_sigma=opt.num_layers_sigma,
        hidden_dim_sigma=opt.hidden_dim_sigma,
        geo_feat_dim=opt.geo_feat_dim,
        num_layers_lidar=opt.num_layers_lidar,
        hidden_dim_lidar=opt.hidden_dim_lidar,
        out_lidar_dim=opt.out_lidar_dim,
        num_frames=opt.num_frames,
        bound=opt.bound,
        near_lidar=opt.near_lidar,
        far_lidar=opt.far_lidar,
        density_scale=opt.density_scale,
        active_sensor=opt.active_sensor,
    )

    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create simulator with relaxed loading
    print("Creating simulator...")
    try:
        sim = Simulator(
            "lidar4d",
            opt,
            model,
            device=device,
            workspace=opt.workspace,
            fp16=opt.fp16,
            use_checkpoint=opt.ckpt,
            H_lidar=opt.H_lidar,
            W_lidar=opt.W_lidar,
            use_refine=opt.use_refine,
        )
        print("✅ Simulator created successfully!")
        
        # Load Scout data
        poses, times_lidar = load_scout_poses(opt, device)
        
        # Generate rays
        rays_o, rays_d, times_lidar = generate_scout_rays(poses, times_lidar, opt, device)
        
        # Apply trajectory shift for novel view
        rays_o_shift = apply_trajectory_shift(rays_o, opt, device)
        
        print(f"Rendering {rays_o.shape[0]} frames...")
        print(f"Ray dimensions: {rays_o.shape}")
        
        # Render
        sim.render(rays_o_shift, rays_d, times_lidar)
        
        print(f"✅ Rendering completed! Check {opt.workspace}/ for results")
        
    except Exception as e:
        print(f"❌ Error during simulation: {e}")
        
        # Try partial checkpoint loading
        print("🔧 Attempting partial checkpoint loading...")
        
        # Load checkpoint manually
        checkpoint = torch.load(opt.ckpt, map_location='cpu')
        model_state = checkpoint['model']
        
        # Load parameters that match, ignore others
        model_dict = model.state_dict()
        filtered_state = {}
        
        for k, v in model_state.items():
            if k in model_dict and model_dict[k].shape == v.shape:
                filtered_state[k] = v
                print(f"✓ Loaded: {k}")
            else:
                print(f"✗ Skipped: {k} (shape mismatch)")
        
        model.load_state_dict(filtered_state, strict=False)
        model = model.to(device)
        model.eval()
        
        print(f"✅ Partial model loaded: {len(filtered_state)}/{len(model_state)} parameters")
        
        # Try simple forward pass
        print("Testing simple forward pass...")
        
        with torch.no_grad():
            # Single ray test
            test_rays_o = torch.zeros(1, 3, device=device)
            test_rays_d = torch.tensor([[1.0, 0.0, 0.0]], device=device)
            test_times = torch.zeros(1, 1, device=device)
            
            try:
                outputs = model.render(test_rays_o, test_rays_d, test_times, 
                                     staged=True, perturb=False, 
                                     num_steps=32, upsample_steps=32)
                print(f"✅ Simple forward pass successful!")
                print(f"Output keys: {list(outputs.keys())}")
                
                for key, value in outputs.items():
                    if torch.is_tensor(value):
                        print(f"  {key}: {value.shape}")
                
            except Exception as e2:
                print(f"❌ Simple forward pass failed: {e2}")


if __name__ == "__main__":
    main()