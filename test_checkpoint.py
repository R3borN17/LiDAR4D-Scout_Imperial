#!/usr/bin/env python3
"""
Simple script to test loading and basic inference with LiDAR4D checkpoint
"""
import torch
import numpy as np
from model.lidar4d import LiDAR4D

def test_checkpoint():
    print("🔧 Testing LiDAR4D checkpoint loading...")
    
    # Check CUDA availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📱 Using device: {device}")
    
    # Model parameters (from your config)
    model = LiDAR4D(
        min_resolution=32,
        base_resolution=512,
        max_resolution=32768,
        time_resolution=8,
        n_levels_plane=4,
        n_features_per_level_plane=8,
        n_levels_hash=8,
        n_features_per_level_hash=4,
        log2_hashmap_size=19,
        num_layers_flow=3,
        hidden_dim_flow=64,
        num_layers_sigma=2,
        hidden_dim_sigma=64,
        geo_feat_dim=15,
        num_layers_lidar=3,
        hidden_dim_lidar=64,
        out_lidar_dim=2,
        num_frames=4064,
        bound=1,
        near_lidar=0.009899962448715126,
        far_lidar=0.8018969583459252,
        density_scale=1,
        active_sensor=False,
    ).to(device)
    
    print(f"🧠 Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Load checkpoint
    checkpoint_path = "/home/lch/Downloads/lidar4d_ep0010.pth"
    print(f"📂 Loading checkpoint: {checkpoint_path}")
    
    try:
        # Load to CPU first to avoid GPU memory issues
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        print(f"✅ Checkpoint loaded successfully!")
        
        # Check what's in the checkpoint
        if isinstance(checkpoint, dict):
            print(f"📋 Checkpoint keys: {list(checkpoint.keys())}")
            
            if 'model' in checkpoint:
                model_state = checkpoint['model']
                print(f"🎯 Model state dict has {len(model_state)} parameters")
                model.load_state_dict(model_state)
                print("✅ Model state loaded!")
                
            if 'epoch' in checkpoint:
                print(f"📈 Trained for {checkpoint['epoch']} epochs")
                
        else:
            # Direct state dict
            model.load_state_dict(checkpoint)
            print("✅ Model state loaded!")
            
        # Simple forward test with dummy data
        print("🧪 Testing forward pass...")
        model.eval()
        
        with torch.no_grad():
            # Create dummy rays (small batch to avoid memory issues)
            batch_size = 10
            rays_o = torch.randn(batch_size, 3).to(device) * 0.1  # Small positions
            rays_d = torch.randn(batch_size, 3).to(device)
            rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)  # Normalize directions
            times = torch.rand(batch_size, 1).to(device)  # Random times [0,1]
            
            print(f"📏 Input shapes: rays_o {rays_o.shape}, rays_d {rays_d.shape}, times {times.shape}")
            
            # Try forward pass
            try:
                outputs = model.render(rays_o, rays_d, times, staged=True, perturb=False, **{
                    'num_steps': 64,  # Reduce from default to save memory
                    'upsample_steps': 64,
                })
                print(f"✅ Forward pass successful!")
                print(f"📊 Output keys: {list(outputs.keys())}")
                for key, value in outputs.items():
                    if torch.is_tensor(value):
                        print(f"   {key}: {value.shape}")
                    else:
                        print(f"   {key}: {type(value)}")
                        
            except Exception as e:
                print(f"❌ Forward pass failed: {e}")
                return False
                
        print("🎉 Checkpoint test completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Failed to load checkpoint: {e}")
        return False

if __name__ == "__main__":
    test_checkpoint()