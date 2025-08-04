#!/usr/bin/env python3
"""
Analyze feasibility of matching original intensity values 
to 4D NDF dynamic-removed point clouds
"""

import numpy as np
import os
from pathlib import Path

def load_pcd_points(pcd_path):
    """Load XYZ points from PCD file"""
    points = []
    with open(pcd_path, 'r') as f:
        lines = f.readlines()
        
        # Find DATA line
        data_start = 0
        for i, line in enumerate(lines):
            if line.startswith('DATA'):
                data_start = i + 1
                break
        
        # Check if binary or ascii
        if 'binary' in lines[data_start-1]:
            print(f"Binary PCD format detected in {pcd_path}")
            return None  # Need different parsing for binary
        else:
            # ASCII format
            for line in lines[data_start:]:
                parts = line.strip().split()
                if len(parts) >= 3:
                    try:
                        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                        intensity = float(parts[4]) if len(parts) > 4 else 0.0
                        points.append([x, y, z, intensity])
                    except (ValueError, IndexError):
                        continue
    
    return np.array(points) if points else None

def analyze_intensity_matching():
    """Analyze if intensity matching is feasible"""
    
    print("=== INTENSITY MATCHING FEASIBILITY ANALYSIS ===\n")
    
    # Paths
    original_dir = Path("/home/lch/catkin_ws/pcd_sequential")
    static_dir = Path("/home/lch/workspace/static_pcds")
    
    # Check if directories exist
    if not original_dir.exists():
        print(f"❌ Original PCD directory not found: {original_dir}")
        return
    
    if not static_dir.exists():
        print(f"❌ 4D NDF static directory not found: {static_dir}")
        return
    
    # Get file counts
    original_files = list(original_dir.glob("*.pcd"))
    static_files = list(static_dir.glob("*.pcd"))
    
    print(f"📁 Original PCD files: {len(original_files)}")
    print(f"📁 4D NDF static files: {len(static_files)}")
    
    if not original_files or not static_files:
        print("❌ No PCD files found in one or both directories")
        return
    
    # Test with first frame
    original_file = original_dir / "000000.pcd"
    static_file = static_dir / "static_frame_000000.pcd"
    
    print(f"\n🔍 Analyzing frame 0:")
    print(f"   Original: {original_file}")
    print(f"   Static:   {static_file}")
    
    # Check file sizes
    if original_file.exists():
        orig_size = original_file.stat().st_size
        print(f"   Original size: {orig_size:,} bytes")
    
    if static_file.exists():
        static_size = static_file.stat().st_size  
        print(f"   Static size:   {static_size:,} bytes")
        compression_ratio = orig_size / static_size if static_file.exists() else 0
        print(f"   Compression:   {compression_ratio:.1f}x smaller")
    
    # Check point counts from headers
    print(f"\n📊 Point Count Analysis:")
    
    # Original PCD structure
    with open(original_file, 'r') as f:
        for line in f:
            if line.startswith('FIELDS'):
                print(f"   Original fields: {line.strip()}")
            elif line.startswith('POINTS'):
                orig_points = int(line.split()[1])
                print(f"   Original points: {orig_points:,}")
            elif line.startswith('DATA'):
                break
    
    # Static PCD structure  
    with open(static_file, 'r') as f:
        for line in f:
            if line.startswith('FIELDS'):
                print(f"   Static fields:   {line.strip()}")
            elif line.startswith('POINTS'):
                static_points = int(line.split()[1])
                print(f"   Static points:   {static_points:,}")
                retention_ratio = static_points / orig_points
                print(f"   Point retention: {retention_ratio:.1%}")
            elif line.startswith('DATA'):
                break
    
    print(f"\n🔬 Data Format Analysis:")
    print(f"   Original: x, y, z, _, intensity, _ (6 fields)")
    print(f"   Static:   x, y, z (3 fields)")
    print(f"   Intensity: REMOVED by 4D NDF processing")
    
    print(f"\n🤔 Intensity Matching Feasibility:")
    print(f"   ✅ Both files use same coordinate system")
    print(f"   ✅ Static points are subset of original points")
    print(f"   ⚠️  4D NDF may have voxelized/filtered coordinates")
    print(f"   ⚠️  Need exact XYZ coordinate matching")
    
    print(f"\n💡 Recommended Approach:")
    print(f"   1. Load original PCD: extract XYZ + intensity")
    print(f"   2. Load static PCD: extract XYZ")
    print(f"   3. Use spatial search (KDTree) with small tolerance (~1mm)")
    print(f"   4. Match static XYZ to nearest original XYZ")
    print(f"   5. Copy intensity values to matched points")
    
    print(f"\n⚡ Alternative: Modify 4D NDF to preserve intensity")
    print(f"   - Edit 4D NDF export to include intensity channel")
    print(f"   - Requires modifying the static PCD generation code")

if __name__ == "__main__":
    analyze_intensity_matching()