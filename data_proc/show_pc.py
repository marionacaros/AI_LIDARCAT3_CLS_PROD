import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

CAR_CLASS = 64
CAR_COLOR = '#d62728'
GROUND_CLASS = 2
CLASS_76 = 76
PINK_CLASSES = {6, 77}

OTHER_COLOR = '#2719e7'
GROUND_COLOR = '#2ca02c'
CLASS_76_COLOR = "#570957"
PINK_COLOR = '#ff69b4'


def load_point_cloud(path):
    tensor = torch.load(path, map_location='cpu')
    if hasattr(tensor, 'numpy'):
        data = tensor.numpy()
    else:
        data = np.asarray(tensor)

    if data.ndim != 2 or data.shape[1] < 11:
        raise ValueError(f'Unexpected tensor shape {data.shape} in {path}')

    # Use HAG (column 10) as vertical axis instead of raw Z.
    coords = np.column_stack((data[:, 0], data[:, 1], data[:, 10]))
    labels = data[:, 3].astype(int)
    return coords, labels


def save_point_cloud_plot(coords, labels, out_png_path='data_proc/imgs_pc', point_size=2.5):
    is_car = labels == CAR_CLASS
    is_ground = labels == GROUND_CLASS
    is_76 = labels == CLASS_76
    is_pink = np.isin(labels, list(PINK_CLASSES))
    is_special = is_car | is_ground | is_76 | is_pink
    n_cars = int(np.sum(is_car))

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Plot non-target classes first.
    ax.scatter(
        coords[~is_special, 0],
        coords[~is_special, 1],
        coords[~is_special, 2],
        c=OTHER_COLOR,
        s=point_size,
        marker='o',
        alpha=0.95,
        label='other classes',
    )

    if np.any(is_ground):
        ax.scatter(
            coords[is_ground, 0],
            coords[is_ground, 1],
            coords[is_ground, 2],
            c=GROUND_COLOR,
            s=point_size * 1.2,
            marker='o',
            alpha=1.0,
            label='ground (class 2)',
        )

    if np.any(is_76):
        ax.scatter(
            coords[is_76, 0],
            coords[is_76, 1],
            coords[is_76, 2],
            c=CLASS_76_COLOR,
            s=point_size * 1.2,
            marker='o',
            alpha=1.0,
            label='Façanes',
        )

    if np.any(is_pink):
        ax.scatter(
            coords[is_pink, 0],
            coords[is_pink, 1],
            coords[is_pink, 2],
            c=PINK_COLOR,
            s=point_size * 1.2,
            marker='o',
            alpha=1.0,
            label='edifici',
        )

    if n_cars > 0:
        ax.scatter(
            coords[is_car, 0],
            coords[is_car, 1],
            coords[is_car, 2],
            c=CAR_COLOR,
            s=point_size * 3,
            marker='o',
            alpha=1.0,
            label=f'cars (class {CAR_CLASS})',
        )

    
    ax.set_title(f'PC - cars: {n_cars}/{coords.shape[0]}', fontsize=10)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('HAG')
    ax.view_init(elev=22, azim=45)
    ax.legend(loc='upper right', fontsize=8, frameon=False)

    plt.tight_layout()
    plt.savefig(out_png_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Plot .pt point clouds that contain cars (class 64).')
    parser.add_argument('--in_path', type=str, default='/dades/LIDAR/towers_detection/TERLIDAR-VEHICLES', help='directory containing .pt files')
    parser.add_argument('--n_plots', type=int, default=30, help='max number of point clouds with cars to plot')
    parser.add_argument('--save_path', type=str, default='data_proc/imgs_pc', help='directory where plots are saved')
    parser.add_argument('--point_size', type=float, default=2.5, help='point size in the scatter plot')
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.in_path, '*.pt')))
    if not files:
        raise FileNotFoundError(f'No .pt files found in {args.in_path}')

    os.makedirs(args.save_path, exist_ok=True)

    saved = 0
    for file_path in files:
        coords, labels = load_point_cloud(file_path)
        if not np.any(labels == CAR_CLASS):
            continue

        file_stem = os.path.splitext(os.path.basename(file_path))[0]
        out_png = os.path.join(args.save_path, f'{file_stem}.png')
        save_point_cloud_plot(coords, labels, out_png, args.point_size)
        print(f'Saved: {out_png}')

        saved += 1
        if saved >= args.n_plots:
            break

    print(f'Saved {saved} point clouds containing cars (class {CAR_CLASS}).')


if __name__ == '__main__':
    main()
