#!/usr/bin/env python3
"""
Fix for LiDAR4D refinement error on RS-16 low resolution data
This patches the refinement function to handle 16-beam LiDAR correctly
"""

def patch_refinement_for_rs16(file_path="/home/lch/workspace/LiDAR4D/model/runner.py"):
    """
    Fix the refinement error for RS-16 16-beam data
    """
    
    # Read original file
    with open(file_path, 'r') as f:
        content = f.read()
    
    # Original problematic code
    original_code = '''            box_size_y_max = int(0.1 * input.shape[2])
            box_size_x_max = int(0.1 * input.shape[3])
            for j in range(np.random.randint(box_num_max)):
                box_size_y = np.random.randint(1, box_size_y_max)
                box_size_x = np.random.randint(1, box_size_x_max)'''
    
    # Fixed code for RS-16
    fixed_code = '''            # Fix for RS-16 16-beam LiDAR (avoid randint(1,1) error)
            box_size_y_max = max(2, int(0.1 * input.shape[2]))  # Ensure minimum 2
            box_size_x_max = max(2, int(0.1 * input.shape[3]))  # Ensure minimum 2
            for j in range(np.random.randint(box_num_max)):
                box_size_y = np.random.randint(1, box_size_y_max)
                box_size_x = np.random.randint(1, box_size_x_max)'''
    
    # Apply fix
    if original_code in content:
        content = content.replace(original_code, fixed_code)
        
        # Write back the fixed file
        with open(file_path, 'w') as f:
            f.write(content)
        
        print("✅ Successfully fixed RS-16 refinement error!")
        print("The refinement will now work correctly with 16-beam LiDAR data")
        return True
    else:
        print("⚠️ Original code pattern not found - may already be fixed")
        return False

if __name__ == "__main__":
    patch_refinement_for_rs16()