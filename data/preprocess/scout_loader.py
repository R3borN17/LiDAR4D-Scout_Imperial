#!/usr/bin/env python3
"""
Scout RS-16 Data Loader
Adapted from kitti360_loader.py for Scout RS-16 with KISS-ICP poses

Key adaptations:
- Pose source: KISS-ICP poses (instead of KITTI-360 calibration)
- Data format: Scout transform JSON files (instead of KITTI-360 structure)
- LiDAR: RS-16 specifications instead of Velodyne
"""

from pathlib import Path
import numpy as np
import json
import os

class ScoutRS16Loader:
    """
    Scout RS-16 data loader
    Maintains same interface as KITTI360Loader but loads Scout-specific data
    """
    
    def __init__(self, scout_root_dir) -> None:
        # Root directory for Scout data
        self.scout_root_dir = Path(scout_root_dir)
        if not self.scout_root_dir.is_dir():
            raise FileNotFoundError(f"Scout root directory {scout_root_dir} not found.")

        # Scout-specific directories (equivalent to KITTI's structure)
        self.train_dir = self.scout_root_dir / "train"           # Range view .npy files
        self.transforms_dir = self.scout_root_dir               # Transform JSON files
        
        print(f"Scout RS-16 Loader initialized")
        print(f"  Root: {self.scout_root_dir}")
        print(f"  Train dir: {self.train_dir}")
        print(f"  Transforms dir: {self.transforms_dir}")

    def _load_sequence_poses(self, sequence_id: str, split: str = "train") -> dict:
        """
        Load poses from Scout transform JSON file
        Replaces KITTI-360's calibration-based pose loading
        
        Args:
            sequence_id: Scout sequence identifier
            split: Data split (train/test/val)
            
        Returns:
            Dictionary mapping frame_id -> 4x4 pose matrix
        """
        transform_file = self.transforms_dir / f"transforms_{sequence_id}_{split}.json"
        
        if not transform_file.exists():
            raise FileNotFoundError(f"Transform file not found: {transform_file}")
            
        with open(transform_file, 'r') as f:
            transform_data = json.load(f)
            
        pose_dict = {}
        
        for frame_data in transform_data["frames"]:
            frame_id = frame_data["frame_id"]
            pose_matrix = np.array(frame_data["lidar2world"], dtype=np.float32)
            pose_dict[frame_id] = pose_matrix
            
        print(f"Loaded {len(pose_dict)} poses from {transform_file}")
        return pose_dict

    def load_lidars(self, sequence_id: str, frame_ids: list, split: str = "train") -> np.ndarray:
        """
        Load LiDAR poses for specified frames
        Same interface as KITTI360Loader.load_lidars
        
        Args:
            sequence_id: Scout sequence identifier (e.g., "scout_imperial")
            frame_ids: List of frame indices
            split: Data split to load from
            
        Returns:
            velo_to_worlds: Array of 4x4 pose matrices
        """
        print(f"Loading Scout RS-16 poses for sequence: {sequence_id}")
        print(f"  Frame range: {min(frame_ids)} to {max(frame_ids)}")
        print(f"  Total frames: {len(frame_ids)}")
        
        # Load poses from JSON file
        pose_dict = self._load_sequence_poses(sequence_id, split)
        
        # Extract poses for requested frames
        velo_to_worlds = []
        previous_pose = None
        
        for frame_id in frame_ids:
            if frame_id in pose_dict:
                pose = pose_dict[frame_id]
                velo_to_worlds.append(pose)
                previous_pose = pose
            else:
                # Use previous pose if current frame missing (same as original KITTI loader)
                if previous_pose is not None:
                    velo_to_worlds.append(previous_pose)
                    print(f"Warning: Frame {frame_id} missing, using previous pose")
                else:
                    # Use identity matrix as fallback
                    identity_pose = np.eye(4, dtype=np.float32)
                    velo_to_worlds.append(identity_pose)
                    print(f"Warning: Frame {frame_id} missing, using identity pose")
                    
        velo_to_worlds = np.stack(velo_to_worlds)
        
        print(f"Successfully loaded {len(velo_to_worlds)} poses")
        return velo_to_worlds
    
    def get_sequence_info(self, sequence_id: str, split: str = "train") -> dict:
        """
        Get sequence information from transform JSON
        
        Args:
            sequence_id: Scout sequence identifier
            split: Data split
            
        Returns:
            Dictionary with sequence metadata
        """
        transform_file = self.transforms_dir / f"transforms_{sequence_id}_{split}.json"
        
        with open(transform_file, 'r') as f:
            transform_data = json.load(f)
            
        return {
            'sequence_id': sequence_id,
            'num_frames': transform_data.get('num_frames', 0),
            'num_frames_split': transform_data.get('num_frames_split', 0),
            'lidar_width': transform_data.get('w_lidar', 1800),
            'lidar_height': transform_data.get('h_lidar', 16),
            'split': split
        }
    
    def list_available_sequences(self) -> list:
        """
        List all available Scout sequences
        
        Returns:
            List of sequence identifiers
        """
        sequences = set()
        
        # Find all transform JSON files
        for json_file in self.transforms_dir.glob("transforms_*_train.json"):
            # Extract sequence_id from filename
            filename = json_file.stem  # Remove .json
            parts = filename.split('_')
            if len(parts) >= 3:
                # transforms_scout_imperial_train -> scout_imperial
                sequence_id = '_'.join(parts[1:-1])
                sequences.add(sequence_id)
                
        return sorted(list(sequences))
    
    def verify_data_integrity(self, sequence_id: str, split: str = "train") -> dict:
        """
        Verify data integrity for a sequence
        
        Args:
            sequence_id: Scout sequence identifier
            split: Data split to verify
            
        Returns:
            Dictionary with verification results
        """
        info = self.get_sequence_info(sequence_id, split)
        
        # Check transform file
        transform_file = self.transforms_dir / f"transforms_{sequence_id}_{split}.json"
        transform_exists = transform_file.exists()
        
        # Check range view files
        missing_files = []
        existing_files = 0
        
        if transform_exists:
            with open(transform_file, 'r') as f:
                transform_data = json.load(f)
                
            for frame_data in transform_data["frames"]:
                range_file = self.scout_root_dir / frame_data["lidar_file_path"]
                if range_file.exists():
                    existing_files += 1
                else:
                    missing_files.append(str(range_file))
        
        return {
            'sequence_id': sequence_id,
            'split': split,
            'transform_file_exists': transform_exists,
            'total_frames': info['num_frames_split'],
            'existing_files': existing_files,
            'missing_files': len(missing_files),
            'missing_file_list': missing_files[:10],  # First 10 missing files
            'data_complete': len(missing_files) == 0
        }

# Compatibility function for existing LiDAR4D code
def create_scout_loader(scout_data_path: str) -> ScoutRS16Loader:
    """
    Create Scout loader - convenience function for existing code
    
    Args:
        scout_data_path: Path to Scout data directory
        
    Returns:
        ScoutRS16Loader instance
    """
    return ScoutRS16Loader(scout_data_path)