import argparse
import glob
import os

import numpy as np
import torch
import open3d as o3d

CAR_CLASS = 64
GROUND_CLASS = 2
CLASS_76 = 76
PINK_CLASSES = {6, 77}

# Normalized RGB colors
CAR_COLOR = np.array([0.84, 0.15, 0.16])  # Red
GROUND_COLOR = np.array([0.17, 0.63, 0.17])  # Green
CLASS_76_COLOR = np.array([0.50, 0.0, 0.50])  # Purple
PINK_COLOR = np.array([1.0, 0.41, 0.71])  # Hot pink
OTHER_COLOR = np.array([0.15, 0.09, 0.91])  # Dark blue


def load_point_cloud(path):
    tensor = torch.load(path, map_location='cpu')
    if hasattr(tensor, 'numpy'):
        data = tensor.numpy()
    else:
        data = np.asarray(tensor)

    if data.ndim != 2 or data.shape[1] < 11:
        raise ValueError(f'Unexpected tensor shape {data.shape} in {path}')

    # Use raw Z coordinate (column 2) for proper 3D visualization.
    # (HAG/column 10 is only 0-100m, creates flat appearance)
    coords = np.column_stack((data[:, 0], data[:, 1], data[:, 2]))
    labels = data[:, 3].astype(int)
    return coords, labels


def create_colored_point_cloud(coords, labels):
    """Create Open3D point cloud with colors based on class labels."""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(coords)
    
    # Assign colors based on labels
    colors = np.zeros((coords.shape[0], 3))
    
    is_car = labels == CAR_CLASS
    is_ground = labels == GROUND_CLASS
    is_76 = labels == CLASS_76
    is_pink = np.isin(labels, list(PINK_CLASSES))
    is_special = is_car | is_ground | is_76 | is_pink
    
    # Other classes - dark blue
    colors[~is_special] = OTHER_COLOR
    
    # Ground - green
    colors[is_ground] = GROUND_COLOR
    
    # Class 76 (Façanes) - purple
    colors[is_76] = CLASS_76_COLOR
    
    # Classes 6, 77 (edifici) - pink
    colors[is_pink] = PINK_COLOR
    
    # Cars - red (largest)
    colors[is_car] = CAR_COLOR
    
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd, np.sum(is_car)


def main():
    parser = argparse.ArgumentParser(
        description='Export/visualize point clouds containing cars (class 64) to PLY files.'
    )
    parser.add_argument(
        '--in_path',
        type=str,
        default='/dades/LIDAR/towers_detection/TERLIDAR-VEHICLES',
        help='directory containing .pt files'
    )
    parser.add_argument(
        '--out_path',
        type=str,
        default='data_proc/exported_ply',
        help='directory to save PLY files'
    )
    parser.add_argument(
        '--n_export',
        type=int,
        default=20,
        help='max number of point clouds with cars to export'
    )
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.in_path, '*.pt')))
    if not files:
        raise FileNotFoundError(f'No .pt files found in {args.in_path}')

    os.makedirs(args.out_path, exist_ok=True)

    exported = 0
    for file_path in files:
        coords, labels = load_point_cloud(file_path)
        
        # Only export if contains class 64 (cars)
        if not np.any(labels == CAR_CLASS):
            continue

        pcd, n_cars = create_colored_point_cloud(coords, labels)
        file_stem = os.path.splitext(os.path.basename(file_path))[0]
        out_ply = os.path.join(args.out_path, f'{file_stem}.ply')
        
        print(f'[{exported + 1}] {file_stem}: {n_cars} cars / {coords.shape[0]} total points')
        
        # Save as PLY file
        o3d.io.write_point_cloud(out_ply, pcd)
        print(f'  → Saved: {out_ply}')
        
        exported += 1
        if exported >= args.n_export:
            break

    print(f'\nExported {exported} point clouds containing cars (class {CAR_CLASS}) to {args.out_path}')


if __name__ == '__main__':
    main()
