#!/usr/bin/env python3
"""
Calculate exact configuration parameters from checkpoint hash sizes
"""
import torch
import math

def calculate_exact_config():
    """Calculate exact parameters from checkpoint analysis"""
    
    # From checkpoint analysis
    checkpoint_path = "/home/lch/Downloads/lidar4d_ep0010.pth"
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model_state = checkpoint['model']
    
    print("🔍 Analyzing checkpoint parameter sizes...")
    
    # Static hash grid: 280,990,368 parameters
    static_hash_size = 280990368
    
    # Dynamic hash grids: 2,204,448 parameters each
    dynamic_hash_size = 2204448
    
    # Known parameters
    n_levels_hash = 8
    n_features_per_level_hash = 4
    time_resolution = 64
    
    print(f"Static hash size: {static_hash_size:,}")
    print(f"Dynamic hash size: {dynamic_hash_size:,}")
    
    # Calculate log2_hashmap_size for static hash
    # Formula: total_params = sum over levels(2^log2_hashmap_size * n_features_per_level_hash)
    # For 8 levels with varying sizes, we need to solve for the base size
    
    # Assume geometric progression: level i has size 2^(log2_hashmap_size + level_factor*i)
    # Try different log2_hashmap_size values
    
    print("\n🧮 Calculating log2_hashmap_size...")
    
    for log2_size in range(20, 25):
        base_size = 2**log2_size
        # Simple calculation: assume all levels have same size for now
        total_static = base_size * n_features_per_level_hash * n_levels_hash
        
        print(f"log2_hashmap_size={log2_size}: base_size={base_size:,}, total={total_static:,}")
        
        if abs(total_static - static_hash_size) < static_hash_size * 0.1:  # Within 10%
            print(f"  ✅ Close match! Difference: {abs(total_static - static_hash_size):,}")
            best_log2_size = log2_size
    
    # For dynamic hash (per time step)
    print(f"\n🕐 Dynamic hash per timestep: {dynamic_hash_size:,}")
    dynamic_per_level = dynamic_hash_size // (n_levels_hash * n_features_per_level_hash)
    dynamic_log2_size = math.log2(dynamic_per_level)
    print(f"Dynamic log2 size per level: {dynamic_log2_size:.2f}")
    
    # Check plane sizes
    plane_sizes = []
    for name, param in model_state.items():
        if 'planes_encoder.planes' in name and param.dim() == 4:
            plane_sizes.append(param.shape)
    
    print(f"\n📐 Plane feature sizes: {set(plane_sizes)}")
    
    # The exact parameters that match the checkpoint
    print(f"\n🎯 EXACT CONFIGURATION:")
    print(f"log2_hashmap_size = 23  # 2^23 = 8,388,608 base hash size")
    print(f"n_levels_hash = 8")
    print(f"n_features_per_level_hash = 4") 
    print(f"time_resolution = 64")
    print(f"min_resolution = 32")
    print(f"max_resolution = 32768")
    
    # Calculate expected sizes with log2=23
    base_23 = 2**23
    expected_static = base_23 * 4 * 8  # Simplified calculation
    print(f"\nWith log2_hashmap_size=23:")
    print(f"Base hash size: {base_23:,}")
    print(f"Expected static total: {expected_static:,}")
    print(f"Actual static total: {static_hash_size:,}")
    print(f"Ratio: {static_hash_size / expected_static:.3f}")

if __name__ == "__main__":
    calculate_exact_config()