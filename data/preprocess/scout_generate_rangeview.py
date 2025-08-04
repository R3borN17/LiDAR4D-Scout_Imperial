import os
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

from utils.convert import lidar_to_pano_with_intensities

def get_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default="scout_rs16",
        choices=["scout_rs16"],
        help="The dataset loader to use.",
    )
    parser.add_argument(
        "--sequence_id",
        type=str, 
        default="scout_imperial",
        help="choose sequence name",
    )
    return parser

def read_pcd_binary(filepath: str) -> np.ndarray:
    """Read binary PCD file and return points in KITTI format (N, 4) with real intensity"""
    with open(filepath, 'rb') as f:
        # Read header
        header_lines = []
        while True:
            line = f.readline().decode('utf-8').strip()
            header_lines.append(line)
            if line.startswith('DATA'):
                break
        
        # Parse header
        points = 0
        data_type = 'ascii'
        sizes = []
        fields = []
        
        for line in header_lines:
            if line.startswith('POINTS'):
                points = int(line.split()[1])
            elif line.startswith('DATA'):
                data_type = line.split()[1]
            elif line.startswith('SIZE'):
                sizes = [int(x) for x in line.split()[1:]]
            elif line.startswith('FIELDS'):
                fields = line.split()[1:]
        
        if data_type != 'binary':
            raise ValueError("This function only handles binary PCD files")
        
        # Calculate bytes per point (Scout RS-16 has: x y z _ intensity _)
        bytes_per_point = sum(sizes)  # 4+4+4+1+4+1 = 18 bytes per point
        buffer = f.read(points * bytes_per_point)
        
        # Parse points with real intensity from Scout RS-16 PCDs
        all_points = []
        for i in range(points):
            offset = i * bytes_per_point
            x = struct.unpack('f', buffer[offset:offset+4])[0]      # x (4 bytes)
            y = struct.unpack('f', buffer[offset+4:offset+8])[0]    # y (4 bytes)  
            z = struct.unpack('f', buffer[offset+8:offset+12])[0]   # z (4 bytes)
            # Skip 1 byte padding (_)
            intensity = struct.unpack('f', buffer[offset+13:offset+17])[0]  # intensity (4 bytes)
            # Skip final 1 byte padding (_)
            
            all_points.append([x, y, z, intensity])
        
        return np.array(all_points, dtype=np.float32)

def LiDAR_2_Pano_Scout_RS16(
    local_points_with_intensities, lidar_H=16, lidar_W=1800, intrinsics=(15.0, 30.0), max_depth=80.0
):
    """
    Scout RS-16 specific range view generation
    Same interface as original LiDAR_2_Pano_KITTI but with RS-16 parameters
    
    Args:
        local_points_with_intensities: (N, 4) points with placeholder intensity
        lidar_H: 16 (RS-16 vertical beams)  
        lidar_W: 1800 (RS-16 horizontal resolution)
        intrinsics: (fov_up, fov_total) = (15.0, 30.0) for RS-16
        max_depth: maximum depth in meters
        
    Returns:
        range_view: (H, W, 3) same format as original [channel1, intensity, depth]
    """
    pano, intensities = lidar_to_pano_with_intensities(
        local_points_with_intensities=local_points_with_intensities,
        lidar_H=lidar_H,
        lidar_W=lidar_W,
        lidar_K=intrinsics,
        max_depth=max_depth,
    )
    
    # Same format as original KITTI processing
    range_view = np.zeros((lidar_H, lidar_W, 3))
    range_view[:, :, 1] = intensities  # Channel 2: intensity
    range_view[:, :, 2] = pano         # Channel 3: depth/range
    return range_view

def generate_train_data(
    H,
    W, 
    intrinsics,
    pcd_paths,
    out_dir,
):
    """
    Generate training data - adapted for PCD input instead of .bin files
    Same interface as original generate_train_data
    """
    
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for pcd_path in tqdm(pcd_paths):
        # Read PCD file (instead of np.fromfile for .bin)
        point_cloud = read_pcd_binary(pcd_path)
        
        # Generate range view (same process as original)
        pano = LiDAR_2_Pano_Scout_RS16(point_cloud, H, W, intrinsics)
        
        # Save with same naming convention as original
        frame_name = os.path.basename(pcd_path)
        suffix = frame_name.split(".")[-1]
        frame_name = frame_name.replace(suffix, "npy")
        np.save(out_dir / frame_name, pano)

def create_scout_rangeview(pcd_dir, start_frame, end_frame, output_dir):
    """
    Scout RS-16 range view creation
    Replaces create_kitti_rangeview with Scout-specific parameters
    """
    
    # RS-16 specifications (equivalent to KITTI's H=66, W=1030)
    H = 16    # RS-16 vertical beams
    W = 1800  # RS-16 horizontal resolution  
    intrinsics = (15.0, 30.0)  # RS-16 fov_up, fov_total (vs KITTI's 2.0, 26.9)

    # Get PCD files in range
    pcd_files = sorted([f for f in os.listdir(pcd_dir) if f.endswith('.pcd')])
    
    if end_frame is None:
        end_frame = len(pcd_files) - 1
        
    frame_ids = list(range(start_frame, min(end_frame + 1, len(pcd_files))))
    
    # Build PCD paths (equivalent to original lidar_paths)
    pcd_paths = [os.path.join(pcd_dir, pcd_files[i]) for i in frame_ids if i < len(pcd_files)]

    print(f"Processing {len(pcd_paths)} PCD files from frames {start_frame} to {end_frame}")
    print(f"RS-16 range image size: {H}×{W}")
    print(f"Output directory: {output_dir}")

    generate_train_data(
        H=H,
        W=W,
        intrinsics=intrinsics,
        pcd_paths=pcd_paths,
        out_dir=output_dir,
    )

def main():
    parser = get_arg_parser()
    args = parser.parse_args()

    print(f"Generate Scout RS-16 rangeview for sequence: {args.sequence_id}")
    print(f"PCD directory: {args.pcd_dir}")
    print(f"Frame range: {args.start_frame} to {args.end_frame or 'end'}")
    
    # Determine output directory (same structure as original)
    data_root = Path(__file__).parent.parent
    scout_parent_dir = data_root / "scout_rs16" 
    out_dir = scout_parent_dir / "train"
    
    create_scout_rangeview(
        pcd_dir=args.pcd_dir,
        start_frame=args.start_frame, 
        end_frame=args.end_frame,
        output_dir=out_dir
    )
    
    print(f"Range view generation complete!")
    print(f"Generated files in: {out_dir}")

if __name__ == "__main__":
    main()