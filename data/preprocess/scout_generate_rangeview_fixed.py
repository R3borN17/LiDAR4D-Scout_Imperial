import os
import sys
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Add parent directory to path for utils import
sys.path.append(str(Path(__file__).parent.parent.parent))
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


def read_pcd_with_intensity(filepath: str) -> np.ndarray:
    """Read ASCII PCD file with intensity and return points in KITTI format (N, 4)"""
    try:
        # Read ASCII PCD file (format from our intensity addition script)
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        # Find data start
        data_start = 0
        for i, line in enumerate(lines):
            if line.startswith('DATA ascii'):
                data_start = i + 1
                break
        
        # Parse points
        points = []
        for line in lines[data_start:]:
            line = line.strip()
            if line:
                values = line.split()
                if len(values) >= 4:
                    x, y, z, intensity = map(float, values[:4])
                    points.append([x, y, z, intensity])
        
        return np.array(points, dtype=np.float32)
        
    except Exception as e:
        print(f"Error reading PCD file {filepath}: {str(e)}")
        return np.array([]).reshape(0, 4)


def LiDAR_2_Pano_Scout_RS16(
    local_points_with_intensities, lidar_H=16, lidar_W=1800, intrinsics=(15.0, 30.0), max_depth=80.0
):
    """Scout RS-16 equivalent of LiDAR_2_Pano_KITTI"""
    pano, intensities = lidar_to_pano_with_intensities(
        local_points_with_intensities=local_points_with_intensities,
        lidar_H=lidar_H,
        lidar_W=lidar_W,
        lidar_K=intrinsics,
        max_depth=max_depth,
    )
    range_view = np.zeros((lidar_H, lidar_W, 3))
    range_view[:, :, 1] = intensities
    range_view[:, :, 2] = pano
    return range_view


def generate_train_data(
    H,
    W,
    intrinsics,
    pcd_paths,
    out_dir,
    points_dim,
):
    """
    Generate training data - adapted for PCD input (following original structure)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for pcd_path in tqdm(pcd_paths):
        # Read PCD file instead of binary file
        point_cloud = read_pcd_with_intensity(pcd_path)
        
        if len(point_cloud) == 0:
            print(f"Warning: Empty point cloud in {pcd_path}")
            continue
            
        # Generate range view (same process as original)
        pano = LiDAR_2_Pano_Scout_RS16(point_cloud, H, W, intrinsics)
        
        # Save with same naming convention as original
        frame_name = pcd_path.split("/")[-1]
        suffix = frame_name.split(".")[-1]
        frame_name = frame_name.replace(suffix, "npy")
        np.save(out_dir / frame_name, pano)


def create_scout_rangeview(frame_start, frame_end):
    """Scout equivalent of create_kitti_rangeview"""
    data_root = Path(__file__).parent.parent
    scout_parent_dir = data_root / "scout_rs16"
    out_dir = scout_parent_dir / "train"
    
    # Scout RS-16 parameters (equivalent to KITTI's H=66, W=1030)
    H = 16
    W = 1800
    intrinsics = (15.0, 30.0)  # fov_up, fov (vs KITTI's 2.0, 26.9)

    frame_ids = list(range(frame_start, frame_end + 1))

    # Path to static PCDs with intensity (from our full preprocessing)
    pcd_dir = Path("/home/lch/workspace/LiDAR4D/static_pcds_with_intensity")
    
    if not pcd_dir.exists():
        print(f"Error: PCD directory not found: {pcd_dir}")
        print("Please run the intensity addition script first.")
        return
    
    # Build PCD paths (equivalent to original lidar_paths)
    pcd_files = sorted(list(pcd_dir.glob("static_frame_*.pcd")))
    
    if not pcd_files:
        print(f"No static_frame_*.pcd files found in {pcd_dir}")
        return
    
    # Use available frames within the requested range
    available_count = len(pcd_files)
    actual_end = min(frame_end, available_count - 1)
    actual_start = min(frame_start, actual_end)
    
    pcd_paths = [str(pcd_files[i]) for i in range(actual_start, actual_end + 1)]
    
    print(f"Processing {len(pcd_paths)} PCD files from {actual_start} to {actual_end}")
    print(f"Available files: {available_count}")

    generate_train_data(
        H=H,
        W=W,
        intrinsics=intrinsics,
        pcd_paths=pcd_paths,
        out_dir=out_dir,
        points_dim=4,
    )


def generate_scout_rangeviews(pcd_dir, output_dir, start_frame=0, end_frame=None):
    """
    Exportable function for generating Scout RS-16 range views
    (for use in test scripts)
    """
    pcd_dir = Path(pcd_dir)
    output_dir = Path(output_dir)
    
    if not pcd_dir.exists():
        print(f"Error: PCD directory not found: {pcd_dir}")
        return False
    
    # Scout RS-16 parameters
    H = 16
    W = 1800
    intrinsics = (15.0, 30.0)
    
    # Find PCD files
    pcd_files = sorted(list(pcd_dir.glob("static_frame_*.pcd")))
    
    if not pcd_files:
        print(f"No static_frame_*.pcd files found in {pcd_dir}")
        return False
    
    if end_frame is None:
        end_frame = len(pcd_files) - 1
    
    # Use available frames within the requested range
    available_count = len(pcd_files)
    actual_end = min(end_frame, available_count - 1)
    actual_start = min(start_frame, actual_end)
    
    pcd_paths = [str(pcd_files[i]) for i in range(actual_start, actual_end + 1)]
    
    print(f"Processing {len(pcd_paths)} PCD files from {actual_start} to {actual_end}")
    
    try:
        generate_train_data(
            H=H,
            W=W,
            intrinsics=intrinsics,
            pcd_paths=pcd_paths,
            out_dir=output_dir,
            points_dim=4,
        )
        return True
    except Exception as e:
        print(f"Error during range view generation: {str(e)}")
        return False


def main():
    parser = get_arg_parser()
    args = parser.parse_args()

    # Check dataset (following original pattern)
    if args.dataset == "scout_rs16":
        sequence_id = args.sequence_id
        
        if sequence_id == "scout_imperial":
            frame_start = 0
            frame_end = 4063  # Process all 4,064 frames (0-4063)
        else:
            raise ValueError(f"Invalid sequence id: {sequence_id}")
        
        print(f"Generate Scout RS-16 rangeview from {frame_start} to {frame_end} ...")
        create_scout_rangeview(frame_start, frame_end)


if __name__ == "__main__":
    main()